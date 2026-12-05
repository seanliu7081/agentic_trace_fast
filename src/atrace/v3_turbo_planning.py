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


def deduplicate_goals(goals):
    """Preserve the model's first candidate index and its exact absolute pose."""
    unique = []
    for index, rotation, position in goals:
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

    def __init__(self, device):
        self.device = torch.device(device)
        self.recent = deque(maxlen=4)

    def field(self, scene, exclude, include_unknown):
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

    def __init__(self, source, deadline):
        checker = copy(source.ck)
        # Native near-field preparation updates multiple cache fields. A timeout
        # must never expose a half-built seed cache to certification or execution.
        if hasattr(checker, "near"):
            checker.near = copy(checker.near)
            # Large-query compilation belongs outside the seed's hard wall-clock deadline.
            checker.near.use_cell_candidates = False
            checker.near._struct = checker.near._struct.copy()
        super().__init__(checker, rng=source.rng, log=source.log)
        self.deadline = deadline
        self.checked_path = None

    def path_ok(self, path, margins, exclude=(), finger=.04, max_step=.03):
        # RRT extend/connect, direct/lift routes and shortcut all pass here.
        # Limit each indivisible FK and exact-distance batch. Preserve the
        # original set of samples and both start/goal margin relaxations.
        _check(self.deadline)
        dense = densify(path, max_step)
        for start in range(0, len(dense), 4):
            _check(self.deadline)
            group = dense[start:start+4]
            good, _, _ = self._check_dense(group, margins, exclude, finger)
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
    deadline = started + SEED_BUDGET_S
    h = tm.h
    pairs = ([(ends[0], np.asarray(seed_goal, float))] if seed_goal is not None else
             [(e, np.asarray(e.q, float)) for e in ends if e.q is not None])
    if not pairs:
        return
    goals = [g for _, g in pairs]
    q0 = h.rb.q()[:7]
    # Reserve a small tail for turning any checked joint path into a TRACE seed.
    planner = SeedPlanner(h.planner, deadline - .025)
    path, how, prepared = None, "seed_deadline", None
    try:
        with _seed_watchdog(deadline):
            try:
                planner.set_relax(q0, finger=finger)
                planner.goal_relax = (goals, NEAR) if goal_near else None
                path, how = planner.plan(q0, goals, TRANSIT, finger=finger,
                                         lift_z=h._lift_heights(q0, goals, finger), time_budget=SEED_BUDGET_S)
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
    elapsed = time.perf_counter() - started
    h.timing["plan"] = h.timing.get("plan", 0.) + elapsed
    h.log("trace_seed", how=how, ok=path is not None, seconds=round(elapsed, 4))


def setup_turbo_planning(harness, motion):
    """Configure one episode after V3Motion has installed its checker and transit adapter."""
    parts, tm = harness.turbo_parts, harness.tm
    if "dedup_ends" in parts:
        tm.adapt_ik_check = _reuse_ik
        tm.svc_cfg["lazy_first_end"] = True
    if "seed_cap" in parts:
        tm.add_seeds = MethodType(_bounded_add_seeds, tm)
        tm.svc_cfg["certify_seed_first"] = True
    if "no_trace_io" in parts:
        tm.svc_cfg["dump_replay"] = bool(getattr(harness, "trace_dump_snapshots", False))
    if "gpu_esdf" in parts:
        harness.scene.device_esdf = DeviceESDF(tm.svc_cfg["device"])
        harness.checker.near.query_workers = 4
        harness.checker.near.use_cell_candidates = True
        tm.svc_cfg["cache_exact_queries"] = True
    if "dedup_ends" in parts:
        from .v3_turbo_retry import setup_retry_cache
        setup_retry_cache(tm)
