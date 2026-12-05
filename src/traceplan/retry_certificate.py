"""Exact reuse of failed dense straight-line certificates within a paired retry."""
import pickle
import time

from .scene import PlanExactCache


def check_straight_cached(plan, obj, theta, candidate, shared):
    # The harness pairs the requests by identity of its unmodified live snapshot. A plan-local
    # exact-query cache wraps that snapshot in a temporary view, so compare the underlying owner.
    source = obj.snap.exact.source if isinstance(obj.snap.exact, PlanExactCache) else obj.snap
    if shared.setdefault("source", source) is not source:
        return plan.certify(obj, theta, candidate)

    sp = obj.spline
    # All inputs to dense_report, including the fused program and its exact thresholds. Store bytes
    # themselves as keys. Identical Cartesian paths with different joint references can share only
    # a geometric rejection: those references first take effect in the subsequent ArmClear.
    inputs = (source.version, plan.n_dense, obj.terms, obj.program.holding, obj.program.allow_contact,
              obj.bodies, obj.start, obj.end, obj.flags, obj.margins, sp.R0, sp.p0, sp.Rg, sp.pg,
              sp.K, sp.pin_end, sp.phi_max, theta.detach().cpu().double().numpy())
    key = pickle.dumps(inputs, protocol=5)
    stored = shared.get(key)
    if plan.req.mode != "straight" and stored is not None:
        certificate, original_ms = stored
        plan.stats["retry_dense_hits"] = plan.stats.get("retry_dense_hits", 0) + 1
        plan.stats["retry_dense_original_ms"] = plan.stats.get("retry_dense_original_ms", 0.0) + original_ms
        return False, pickle.loads(certificate)

    start = time.perf_counter()
    ok, cert = plan.certify(obj, theta, candidate)
    elapsed_ms = (time.perf_counter() - start) * 1e3
    if plan.req.mode == "straight" and not ok and cert.get("reason", "").startswith("terms:"):
        data = pickle.dumps(cert, protocol=5)
        # The owner takes one dict entry. Up to 32 certificates, <= 8 MiB of keys and reports.
        if len(shared) <= 32 and len(key) + len(data) <= 256 * 1024:
            shared[key] = (data, elapsed_ms)
    return ok, cert
