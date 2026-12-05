"""Run matched P2.2 and v3_fast episodes on the installed benchmark."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

RUN = Path(__file__).resolve().parent
FAST = RUN.parents[1]
OLD = FAST.parent / "agentic_trace"
FROZEN = OLD / "builds/2262a4b5a668b040"
ARCHIVE = OLD / "runs/v3_trace_p2_2_libero10_full_20261201T162500Z"
OBSERVER = ARCHIVE / "observed_episode.py"
CASES = (("t00", 4), ("t01", 1), ("t04", 4), ("t05", 0), ("t06", 1), ("t09", 1))


def run(mode, device, case_index):
    if mode not in ("p22", "test", "fast_final"):
        raise ValueError(f"unknown evaluation mode: {mode}")
    task, ep = CASES[case_index]
    rel = Path(task) / f"ep{ep:03}"
    archive_args = json.loads((ARCHIVE / "test" / rel / "args.json").read_text())
    root, placement = (FROZEN, "v3_trace") if mode == "p22" else (FAST, "v3_fast")
    out = RUN / mode / rel
    out.parent.mkdir(parents=True, exist_ok=True)
    argv = [str(root / ".venv/bin/python"), "-B", "-u", str(OBSERVER),
            str(root / "scripts/run_episode.py"), "--task", task, "--episode", str(ep),
            "--gpu", str(device), "--placement", placement, "--motion", "trace",
            "--out", str(out), "--instruction", archive_args["instruction"],
            "--model", "gpt-6.2-astra", "--effort", "high",
            "--max-calls", "50", "--cap-calls", "50", "--max-wall", "600",
            "--cap-control-s", "600", "--video", "--no-render"]
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1", OMP_NUM_THREADS="4", OPENCV_FOR_THREADS_NUM="2")
    with out.with_suffix(".log").open("a") as log:
        return subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=FAST)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("jobs", nargs="+", help="p22, fast_final or test (development smoke), then GPU and case index separated by commas")
    jobs = parser.parse_args().jobs
    procs = []
    for spec in jobs:
        mode, gpu, case = spec.split(",")
        procs.append(run(mode, int(gpu), int(case)))
        print(spec, procs[-1].pid, flush=True)
        time.sleep(1.5)
    codes = [proc.wait() for proc in procs]
    print("exit codes", codes, flush=True)
    raise SystemExit(any(codes))
