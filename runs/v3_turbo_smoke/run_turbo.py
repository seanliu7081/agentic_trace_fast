"""Run a matched six-episode cohort with one process per physical GPU, using the frozen observer."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
BASE = ROOT.parent / "agentic_trace"
BENCH = ROOT.parent / "Libero10-Collision"
OBSERVER = BASE / "runs/v3_trace_p2_2_libero10_full_20261201T162500Z/observed_episode.py"
CASES = (("t00", 4), ("t01", 1), ("t04", 4), ("t05", 0), ("t06", 1), ("t09", 1))


def launch(case_index, directory, tier, placement="v3_turbo"):
    task, episode = CASES[case_index]
    rel = Path(task) / f"ep{episode:03}"
    reference = RUN.parent / "v3_fast_smoke/p22" / rel
    args = json.loads((reference / "args.json").read_text())
    assert json.loads((reference / "collision.json").read_text())["metric_version"] == "scene-contact-v3"
    out = directory / rel
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError(out)
    argv = [str(ROOT / ".venv/bin/python"), "-B", "-u", str(OBSERVER), str(ROOT / "scripts/run_episode.py"),
            "--task", task, "--episode", str(episode), "--gpu", str(case_index), "--out", str(out),
            "--placement", placement, "--motion", "trace", "--service-tier", tier, "--instruction", args["instruction"],
            "--model", "gpt-6.2-astra", "--effort", "high", "--max-wall", "600", "--cap-control-s", "600",
            "--max-calls", "50", "--cap-calls", "50", "--video", "--no-render"]
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OMP_NUM_THREADS="4", OPENCV_FOR_THREADS_NUM="2", CUDA_DEVICE_ORDER="PCI_BUS_ID",
               NUMBA_CACHE_DIR=str(RUN / ".numba_cache"))
    if placement == "v3_turbo_gpu":
        env.update(NUMBA_CACHE_DIR=str(ROOT / ".cache/numba"), TRITON_CACHE_DIR=str(ROOT / ".cache/triton"))
    with out.with_suffix(".log").open("x") as log:
        return subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT, env=env)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--tier", choices=("default", "fast"), default="default")
    parser.add_argument("--placement", choices=("v3_turbo", "v3_turbo_gpu"), default="v3_turbo")
    parser.add_argument("--directory", type=Path)
    parser.add_argument("--cases", nargs="+", type=int, choices=range(6), default=list(range(6)))
    args = parser.parse_args()
    directory = args.directory or (RUN.parent / "v3_turbo_gpu_smoke/live" if args.placement == "v3_turbo_gpu" else RUN / args.tier)
    bench_commit = subprocess.check_output(["git", "-C", BENCH, "rev-parse", "HEAD"], text=True).strip()
    assert bench_commit == "fe6a56bb37727e19def44122b5dae9691858725a"
    assert hashlib.sha256(OBSERVER.read_bytes()).hexdigest() == "affebb923eb122edf53cee5f88b804739c87b4ea9eb1992987810195664a6ef7"
    print("benchmark", bench_commit, "observer_sha256", hashlib.sha256(OBSERVER.read_bytes()).hexdigest(), flush=True)
    workers = []
    for i in args.cases:
        proc = launch(i, directory, args.tier, args.placement)
        workers.append(proc)
        print(CASES[i], "physical GPU", i, "PID", proc.pid, flush=True)
        time.sleep(1.5)
    codes = [proc.wait() for proc in workers]
    print("exit codes", codes, flush=True)
    return any(codes)


if __name__ == "__main__":
    raise SystemExit(main())
