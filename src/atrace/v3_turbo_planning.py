"""Turbo planning configuration, conservative device distance fields and bounded CP-5 seeds."""
from collections import deque
from contextlib import contextmanager
from copy import copy
import signal
import threading
import time
from types import MethodType

import numpy as np
import torch

from .geometry import rot_err
from .harness import NEAR, TRANSIT
from .motion import Planner, densify


SEED_BUDGET_S = 1.2


def deduplicate_goals(goals, *, exact=False):
    """Keep the first occurrence, preserving all distinct P2.2 target poses."""
    unique = []
    for index, rotation, position in goals:
        if exact:
            duplicate = any(np.array_equal(position, p) and np.array_equal(rotation, R) for _, R, p in unique)
        else:
            duplicate = any(np.linalg.norm(position - p) < .002 and np.linalg.norm(rot_err(rotation, R)) < .02
                            for _, R, p in unique)
        if not duplicate:
            unique.append((index, rotation, position))
    return unique


def _reuse_ik(check, rm, finger):
    """Reuse a supplied feasible joint solution; memoize identical per-request IK fallbacks."""
    from .body import JOINT_SLACK
    limits = rm.limits[:7]
    cache = {}

    def query(R, p, q_seed=None):
        key = (R.tobytes(), p.tobytes(), None if q_seed is None else q_seed.tobytes())
        if key not in cache:
            if q_seed is not None and np.minimum(q_seed-limits[:, 0], limits[:, 1]-q_seed).min() >= JOINT_SLACK:
                Rs, ps = rm.site_pose(rm.full_q(q_seed[None], finger))
                # Stricter than the native IK acceptance (2 mm / 0.02 rad).
                # TRACE still runs the end test and whole-arm path certificate.
                position_error = np.linalg.norm(ps[0] - p)
                rotation_error = np.linalg.norm(rot_err(R, Rs[0]))
                if position_error < .001 and rotation_error < .01:
                    cache[key] = (True, q_seed)
                elif position_error <= .04 and rotation_error < .01 and hasattr(rm, "ik"):
                    # Sliding a measured goal usually changes only its standoff. Try its
                    # existing posture as a single DLS seed before the full multistart.
                    solutions, valid, ep, er = rm.ik(R, p, q_seed[None], q_rest=q_seed,
                                                    iters=20, finger=finger)
                    refined = solutions[0]
                    slack = np.minimum(refined - limits[:, 0], limits[:, 1] - refined).min()
                    if valid[0] and ep[0] < .001 and er[0] < .01 and slack >= JOINT_SLACK:
                        cache[key] = (True, refined)
            if key not in cache:
                cache[key] = check(R, p, q_seed)
        return cache[key]

    return query


class DeviceESDF:
    """Gather the native exact EDT by voxel; Checker still refines close samples with its exact NearField."""

    def __init__(self, device, gpu_transform=True):
        self.device = torch.device(device)
        self.gpu_transform = gpu_transform
        self.recent = deque(maxlen=4)
        self.lock = threading.RLock()

    def field(self, scene, exclude, include_unknown):
        with self.lock:
            field = self._field(scene, exclude, include_unknown)
            ready = getattr(field, "_edt_ready", None)
            if ready is not None:
                stream = torch.cuda.current_stream(self.device)
                if stream != ready[0]:
                    stream.wait_event(ready[1])
                    field.record_stream(stream)
            return field

    def _field(self, scene, exclude, include_unknown):
        # SceneMap._touch clears both the native and device entries together, including
        # after the temporary target labelling used inside V3Motion._transit.
        key = ("turbo_device_esdf", self.device, tuple(sorted(exclude)), bool(include_unknown))
        if key not in scene._cache:
            occupied = scene.obstacles(exclude, include_unknown)
            # V3 temporarily changes target labels, then restores them. Even a
            # no-op carve bumps the map version. Reuse only bit-identical solids;
            # holding a bounded set avoids paying another exact EDT in that case.
            for res, mask, device_field in self.recent:
                if res == scene.res and np.array_equal(mask, occupied):
                    break
            else:
                if self.gpu_transform and self.device.type == "cuda":
                    from traceplan.gpu_edt import edt_tensor
                    mask = torch.as_tensor(occupied, device=self.device)
                    device_field = edt_tensor(mask, scene.res, empty=not occupied.any())
                    stream = torch.cuda.current_stream(self.device)
                    device_field._edt_ready = (stream, stream.record_event())
                else:
                    device_field = torch.as_tensor(scene.esdf_from(occupied), device=self.device)
                self.recent.appendleft((scene.res, occupied, device_field))
            scene._cache[key] = device_field
        return scene._cache[key]

    def lookup(self, scene, pts, exclude, include_unknown):
        field = self.field(scene, exclude, include_unknown)
        shape = pts.shape[:-1]
        points = pts.reshape(-1, 3)
        # Use the native double-precision floor on the CPU inputs. This preserves
        # the choice of voxel even for coordinates one ULP from a grid boundary.
        idx = scene.index(points)
        inside = scene.inside(idx)
        out = np.zeros(len(points), dtype=np.float32)
        if inside.any():
            ix, iy, iz = idx[inside].T
            stride_y, stride_z = scene.shape[1:]
            linear = (ix * stride_y + iy) * stride_z + iz
            ids = torch.as_tensor(linear, device=self.device)
            # The subtraction deliberately uses the same float32 rounding as the
            # native bound. Interpolation across a wall could raise that bound.
            out[inside] = field.reshape(-1).index_select(0, ids).cpu().numpy() - scene.res
        out[(~inside) & (points[:, 2] >= scene.hi[2])] = 1.
        return out.reshape(shape)


class _SeedExpired(Exception):
    """Abort an optional planner seed. TRACE still has to certify every route."""


def _check(deadline):
    if time.perf_counter() >= deadline:
        raise _SeedExpired


@contextmanager
def _seed_watchdog(deadline):
    """Bound a slow native IK/clearance call as well as the planner's Python loops."""
    # run_episode executes the policy on the main thread. Use its otherwise
    # unused real timer; the evaluator owns SIGUSR1 and remains independent.
    arm = threading.current_thread() is threading.main_thread() and not signal.getitimer(signal.ITIMER_REAL)[0]
    if arm:
        previous = signal.getsignal(signal.SIGALRM)

        def expired(signum, frame):
            raise _SeedExpired

        signal.signal(signal.SIGALRM, expired)
        signal.setitimer(signal.ITIMER_REAL, max(1e-6, deadline - time.perf_counter()))
    try:
        yield
    finally:
        if arm:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous)


class SeedPlanner(Planner):
    """One local planner for one seed attempt; relaxation never leaks into the episode planner."""

    def __init__(self, source, deadline, gpu_trace=False):
        checker = copy(source.ck)
        # Native near-field preparation updates multiple cache fields. A timeout
        # must never expose a half-built seed cache to certification or execution.
        if hasattr(checker, "near"):
            checker.near = copy(checker.near)
            # Large-query compilation belongs outside the seed's hard wall-clock deadline.
            if not gpu_trace:
                checker.near.use_cell_candidates = False
            checker.near._struct = checker.near._struct.copy()
        # An expired GPU attempt must also leave the episode's random stream intact.
        rng = copy(source.rng) if gpu_trace else source.rng
        super().__init__(checker, rng=rng, log=source.log)
        self.deadline = deadline
        self.gpu_trace = gpu_trace
        self.batch_size = 64 if gpu_trace else 4
        self.checked_path = None

    def path_ok(self, path, margins, exclude=(), finger=.04, max_step=.03):
        # RRT extend/connect, direct/lift routes and shortcut all pass here.
        # Limit each indivisible FK and exact-distance batch. Preserve the
        # original set of samples and both start/goal margin relaxations.
        _check(self.deadline)
        dense = densify(path, max_step)
        for start in range(0, len(dense), self.batch_size):
            _check(self.deadline)
            group = dense[start:start + self.batch_size]
            good, _, _ = self._check_dense(group, margins, exclude, finger)
            if self.gpu_trace:
                _check(self.deadline)
            if not good:
                return False, None, dense
        return True, None, dense

    def rrt_connect(self, *args, **kwargs):
        _check(self.deadline)
        kwargs["time_budget"] = self.deadline - time.perf_counter()
        return super().rrt_connect(*args, **kwargs)

    def shortcut(self, path, margins, exclude=(), finger=.04, iters=40):
        self.checked_path = np.asarray(path)
        for _ in range(iters):
            _check(self.deadline)
            if len(self.checked_path) < 3:
                break
            self.checked_path = super().shortcut(self.checked_path, margins, exclude, finger, iters=1)
        return self.checked_path

    def lift_route(self, *args, **kwargs):
        _check(self.deadline)
        return super().lift_route(*args, **kwargs, deadline=self.deadline)


def _bounded_add_seeds(tm, ends, finger, seed_goal, goal_near):
    """Apply one deadline to setup, all routes, RRT and post-processing combined."""
    started = time.perf_counter()
    h = tm.h
    parts = getattr(h, "turbo_parts", ())
    # A standalone legacy planner without either configuration uses the original turbo cap.
    legacy = not hasattr(h, "turbo_parts") and not hasattr(tm, "cfg")
    budget_s = (SEED_BUDGET_S if "seed_cap" in parts or legacy
                else float(getattr(tm, "cfg", {}).get("seed_budget_s", 2.0)))
    deadline = started + budget_s
    pairs = ([(ends[0], np.asarray(seed_goal, float))] if seed_goal is not None else
             [(e, np.asarray(e.q, float)) for e in ends if e.q is not None])
    if not pairs:
        return
    goals = [g for _, g in pairs]
    q0 = h.rb.q()[:7]
    # Reserve a small tail for turning any checked joint path into a TRACE seed.
    planner = SeedPlanner(h.planner, deadline - .025, gpu_trace="gpu_trace" in parts)
    path, how, prepared = None, "seed_deadline", None
    try:
        with _seed_watchdog(deadline):
            try:
                planner.set_relax(q0, finger=finger)
                planner.goal_relax = (goals, NEAR) if goal_near else None
                path, how = planner.plan(q0, goals, TRANSIT, finger=finger,
                                         lift_z=h._lift_heights(q0, goals, finger), time_budget=budget_s)
            except _SeedExpired:
                _check(deadline)
                path = planner.checked_path
            # The fallback direct joint-space seed still needs a fresh TRACE
            # certificate. Never publish a partially processed seed.
            proposed = np.array([q0, goals[0]]) if path is None else path
            Q = densify(proposed, .03)
            Rq, pq = h.rm.site_pose(h.rm.full_q(Q, finger))
            end = pairs[int(np.argmin([np.abs(Q[-1] - g).max() for g in goals]))][0]
            _check(deadline)
            prepared = (Q, pq, Rq)
    except _SeedExpired:
        path, how = None, "seed_deadline"
        prepared = None
    if prepared is not None:
        end.q_path, end.p_path, end.R_path = prepared
        if planner.gpu_trace and how != "seed_deadline":
            h.planner.rng.bit_generator.state = planner.rng.bit_generator.state
    elapsed = time.perf_counter() - started
    h.timing["plan"] = h.timing.get("plan", 0.) + elapsed
    h.log("trace_seed", how=how, ok=path is not None, seconds=round(elapsed, 4))


def setup_turbo_planning(harness, motion):
    """Configure one episode after V3Motion has installed its checker and transit adapter."""
    parts, tm = harness.turbo_parts, harness.tm
    p22 = "p22_instructions" in parts
    if "dedup_ends" in parts:
        if not p22:
            # The turbo shortcut can return a different joint solution from native multi-seed IK.
            tm.adapt_ik_check = _reuse_ik
        tm.svc_cfg["lazy_first_end"] = True
    if "gpu_trace" in parts:
        from .v3_turbo_kinematics import CollisionSamples
        from .v3_turbo_rollout import install_fused_rollout
        harness.rm._collision_samples = CollisionSamples(harness.rm.points)
        install_fused_rollout(harness.cm)
    if "seed_cap" in parts or "gpu_trace" in parts:
        tm.add_seeds = MethodType(_bounded_add_seeds, tm)
        # P2.2 ranks searched paths before the supplied seed for each candidate.
        tm.svc_cfg["certify_seed_first"] = not p22
    if "no_trace_io" in parts:
        tm.svc_cfg["dump_replay"] = bool(getattr(harness, "trace_dump_snapshots", False))
    if "gpu_trace" in parts:
        from .v3_turbo_gpu_near import GPUNearField
        tm.svc_cfg.update(gpu_trace=True, cache_exact_queries=True)
        device = torch.device(tm.svc_cfg["device"])
        if device.type == "cuda":
            harness.scene.device_esdf = DeviceESDF(device)
            harness.checker.near.gpu = GPUNearField(device)
    elif "gpu_esdf" in parts:
        harness.scene.device_esdf = DeviceESDF(tm.svc_cfg["device"], gpu_transform=False)
        harness.checker.near.query_workers = 4
        harness.checker.near.use_cell_candidates = True
        tm.svc_cfg["cache_exact_queries"] = True
    if "dedup_ends" in parts:
        from .v3_turbo_retry import setup_retry_cache
        setup_retry_cache(tm)
