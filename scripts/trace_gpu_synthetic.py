"""Fixed-seed before/after TRACE timings on the six standard synthetic scenes."""
import argparse
import json
import time
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from traceplan.service import TraceService
from traceplan.synthetic import make_request, standard_scenes, trivial_arm_check


def corridor_times():
    from traceplan.fast_search import warmup
    from traceplan.search import CFG, astar_paths
    warmup()
    rows = []
    for sid, sc in standard_scenes().items():
        for fast in (False, True):
            args = (sc["snap"], sc["start"]["p"], sc["ends"][0].p, 0.04, 3, dict(CFG, gpu_trace=fast))
            astar_paths(*args)  # populate the snapshot's coarse occupancy and compile
            samples = []
            for _ in range(9):
                start = time.perf_counter()
                astar_paths(*args)
                samples.append((time.perf_counter() - start) * 1000)
            rows.append({"scene": sid, "gpu_trace": fast, "median_ms": np.median(samples),
                         "min_ms": min(samples), "max_ms": max(samples)})
    return rows


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--gpu-trace", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--corridors-only", action="store_true")
    args = parser.parse_args()
    if args.corridors_only:
        args.out.write_text(json.dumps(corridor_times(), indent=2) + "\n")
        return
    t0 = time.perf_counter()
    svc = TraceService(dict(device="cuda:0", gpu_trace=args.gpu_trace, cache_exact_queries=True,
                            certify_seed_first=True, lazy_first_end=True))
    torch.cuda.synchronize()
    result = {"gpu_trace": args.gpu_trace, "init_s": time.perf_counter() - t0, "runs": []}
    for phase in ("cold", "warm"):
        # Fresh snapshots each time, as in a new episode. Only process caches stay warm.
        for sid, sc in standard_scenes().items():
            req = make_request(sc, seed=0, budget_ms=60_000)
            t = time.perf_counter()
            resp = svc.plan(req, sc["snap"], trivial_arm_check)
            torch.cuda.synchronize()
            row = {"phase": phase, "scene": sid, "plan_s": time.perf_counter() - t, "result": resp.result,
                   "stage": resp.stats["stage"], **{k: v for k, v in resp.stats.items()
                   if k in ("solve_ms", "certify_ms", "evals", "graph_replays", "graph_captures", "graph_fallbacks")}}
            print(row, flush=True)
            result["runs"].append(row)
            args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
