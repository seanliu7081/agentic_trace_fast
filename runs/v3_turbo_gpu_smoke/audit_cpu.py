"""Recertify each GPU-accepted spline against the live map with isolated CPU geometry."""
import copy
import io
import json
import subprocess
import sys
import tarfile
import tempfile
from contextvars import ContextVar
from dataclasses import replace
from importlib import import_module
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import torch

from atrace.tracemotion import TraceMotion
from traceplan.service import _Plan


def load_reference(root):
    """Import a private copy of the committed CPU oracle, including its primitive implementations."""
    rev = subprocess.check_output(["git", "-C", str(root), "rev-parse", "7cff033^{commit}"], text=True).strip()
    archive = subprocess.check_output(["git", "-C", str(root), "archive", rev, "src/traceplan", "src/atrace"])
    (root / ".cache").mkdir(exist_ok=True)
    temp = tempfile.TemporaryDirectory(dir=root / ".cache")
    with tarfile.open(fileobj=io.BytesIO(archive)) as files:
        files.extractall(temp.name, filter="data")
    for pkg in ("atrace", "traceplan"):
        name = f"audit_ref_{pkg}"
        mod = sys.modules[name] = ModuleType(name)
        mod.__path__ = [str(Path(temp.name) / "src" / pkg)]
    cpu = SimpleNamespace(rev=rev, lifetime=temp)
    for pkg, module, symbol in (("atrace", "body", "make_arm_check"), ("atrace", "body", "ControllerModel"),
                                ("atrace", "v3_trace", "_BoxChecker"), ("atrace", "robot_model", "RobotModel"),
                                ("atrace", "perception", "SceneMap"), ("traceplan", "spline", "SE3Spline"),
                                ("traceplan", "certify", "certify"), ("traceplan", "diagnose", "end_window_term"),
                                ("traceplan", "objective", "Objective"), ("traceplan", "service", "_Plan")):
        setattr(cpu, symbol, getattr(import_module(f"audit_ref_{pkg}.{module}"), symbol))
    return cpu


def reference_world(cpu, h, snap):
    # The grids, cloud, labels, attached payload and boxes are the measurements for this request.
    # Only immutable inputs are shared. Rebuild scipy EDT, erosion, KD-trees, exact queries and FK.
    scene = copy.copy(h.scene)
    scene.__class__ = cpu.SceneMap
    scene.device_esdf = None
    scene._cache = {}
    robot = copy.copy(h.rm)
    robot.__class__ = cpu.RobotModel
    for override in ("fk", "jacobian", "points_world", "_collision_samples"):
        robot.__dict__.pop(override, None)
    ck = cpu._BoxChecker(robot, scene, h.objects)
    ck.attached, ck.free_near, ck.boxes = h.checker.attached, h.checker.free_near, h.checker.boxes
    held = () if h.held is None else (h.held,)
    labels = {e.id: e.label for e in snap.entities.values()}

    def exact(points, exclude=(), unknown=True):
        exclude = tuple(labels[e] for e in exclude if e in labels) + held
        return ck.point_clearance(np.asarray(points, float), exclude, unknown=unknown)

    h_cpu = copy.copy(h)
    h_cpu.rm, h_cpu.checker, h_cpu.scene = robot, ck, scene
    h_cpu.cm = copy.copy(h.cm)
    h_cpu.cm.__class__ = cpu.ControllerModel
    h_cpu.cm.rm = robot
    h_cpu.cm._fused_rollout = None
    return h_cpu, replace(snap, exact=exact)


def check(cpu, h, original_snap, finger, plan, cand, spline, theta, cert, stage):
    h_cpu, snap = reference_world(cpu, h, original_snap)
    req = plan.req
    plan_cpu = copy.copy(plan)
    plan_cpu.__class__ = cpu._Plan
    plan_cpu.snap = snap
    terms = list(req.terms)
    if cand.window is not None and cand.approach is not None:
        terms.append(cpu.end_window_term(cand.approach, cand.window, cand.entity))
    program, flags = plan_cpu.program(terms, cand.end())
    spline = cpu.SE3Spline(spline.R0, spline.p0, spline.Rg, spline.pg, spline.K, spline.pin_end, spline.phi_max,
                          device="cpu", dtype=torch.float64)
    obj = cpu.Objective(program, snap, req.bodies, spline, plan.start, cand.end(), "cpu",
                        plan.cfg["n_eval"], req.margins, flags=flags, dtype=torch.float64)
    assert plan.n_dense == 128
    arm = cpu.make_arm_check(h_cpu, req.margins, req.zone, finger)
    ok, result = cpu.certify(obj, theta.detach().to(device="cpu", dtype=torch.float64), req, cand, arm, n=128)
    row = dict(cpu_revision=cpu.rev, id=req.request_id, scene_version=snap.version, mode=req.mode,
               stage=stage, end=cand.index, n_dense=128, cpu_certified=bool(ok),
               arm=result.get("arm"), reason=result.get("reason"))
    if ok:
        row["max_abs_q_rad"] = float(np.max(np.abs(result["q"] - cert["q"])))
        row["max_abs_slack_m"] = float(np.max(np.abs(result["slack"] - cert["slack"])))
        row["cpu_retimed_steps"], row["gpu_retimed_steps"] = len(result["timed"].t), len(cert["timed"].t)
        assert [term["term"] for term in result["report"]] == [term["term"] for term in cert["report"]]
        if row["cpu_retimed_steps"] == row["gpu_retimed_steps"]:
            row["max_abs_retimed"] = {
                name: float(np.max(np.abs(getattr(result["timed"], name) - getattr(cert["timed"], name))))
                for name in ("t", "p", "R", "q", "tube", "speed")}
        row["max_abs_term_violation"] = max(abs(a["max_violation"] - b["max_violation"])
                                            for a, b in zip(result["report"], cert["report"]))
    return row


def install(root, output):
    cpu = load_reference(root)
    logfile = Path(output) / "cpu_certificates.jsonl"
    if logfile.exists():
        raise FileExistsError(logfile)
    active = ContextVar("live_trace_audit", default=None)
    plan, certified = TraceMotion.plan, _Plan.certified

    def capture(motion, req, snap, finger):
        token = active.set((motion.h, snap, finger))
        try:
            return plan(motion, req, snap, finger)
        finally:
            active.reset(token)

    def audit(plan, cand, spline, theta, cert, stage):
        # The service also prewarms a synthetic world. Only the policy's live plans are audited.
        live = active.get()
        if live is not None:
            row = check(cpu, *live, plan, cand, spline, theta, cert, stage)
            with logfile.open("a") as f:
                f.write(json.dumps(row, allow_nan=False) + "\n")
            if not row["cpu_certified"]:
                raise RuntimeError(f"Original CPU certification rejected {row['id']}: {row['reason']}")
        return certified(plan, cand, spline, theta, cert, stage)

    TraceMotion.plan, _Plan.certified = capture, audit


def verify_coverage(output):
    """Match CPU gate records to every accepted and every executed request in the replay."""
    read_rows = lambda name: [json.loads(row) for row in (output / name).read_text().splitlines()]
    events = read_rows("events.jsonl")
    audits = read_rows("cpu_certificates.jsonl")
    accepted = [e["id"] for e in events if e["event"] == "trace_result" and e["result"] == "certified"]
    executed = [e["request_id"] for e in events if e["event"] == "exec_timed"]
    assert accepted and accepted == [a["id"] for a in audits]
    assert set(executed) <= set(accepted)
    assert all(row["n_dense"] == 128 and row["cpu_certified"] and row["arm"]["ok"] for row in audits)
    assert all(row["cpu_retimed_steps"] == row["gpu_retimed_steps"] for row in audits)
    report = {
        "build": json.loads((output / "summary.json").read_text())["build"],
        "cpu_revision": audits[0]["cpu_revision"],
        "accepted": accepted, "executed": executed,
        "max_abs_q_rad": max(a["max_abs_q_rad"] for a in audits),
        "max_abs_slack_m": max(a["max_abs_slack_m"] for a in audits),
        "max_abs_term_violation": max(a["max_abs_term_violation"] for a in audits),
        "max_abs_retimed": {name: max(a["max_abs_retimed"][name] for a in audits)
                            for name in audits[0]["max_abs_retimed"]},
    }
    (output / "cpu_audit.json").write_text(json.dumps(report, indent=2) + "\n")
