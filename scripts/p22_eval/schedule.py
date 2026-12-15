"""Freeze the active Libero10-Collision protocol for a new v3_p22_gpu cohort."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from run_episode import BENCH, benchmark_protocol

sys.path.insert(0, str(BENCH))
BASE = ROOT.parent / "agentic_trace"
NATIVE = ROOT.parent / "astra_harness_v3_r1/src/gpt_field"
OBSERVER = BASE / "runs/v3_trace_p2_2_libero10_full_20261201T162500Z/observed_episode.py"
OBSERVER_SHA = "affebb923eb122edf53cee5f88b804739c87b4ea9eb1992987810195664a6ef7"
P22_SHA = "89682fe75529b3cb4e88a1c1c9d9b4f44b7721e1cb1d967389f3a00ba2e9efb8"
PARTS = sorted("p22_instructions,dsl,anchors,dedup_ends,no_trace_io,gpu_esdf,gpu_trace".split(","))
FLAGS = ["--placement", "v3_p22_gpu", "--motion", "trace", "--service-tier", "default", "--model",
         "gpt-6.2-astra", "--effort", "high", "--max-wall", "600", "--cap-control-s", "600",
         "--max-calls", "50", "--cap-calls", "50", "--video", "--no-render"]
GPUS = (0, 1, 2, 3)
THREAD_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
              "VECLIB_MAXIMUM_THREADS", "OPENCV_FOR_THREADS_NUM", "RAYON_NUM_THREADS",
              "TRITON_CACHE_DIR", "NUMBA_CACHE_DIR", "XDG_CACHE_HOME", "LIBERO_CONFIG_PATH",
              "HF_HOME", "PYTHONPATH", "TOKENIZERS_PARALLELISM", "CUDA_DEVICE_ORDER", "TMPDIR")
STOCK_ENV = dict(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="4",
                 OPENCV_FOR_THREADS_NUM="2", CUDA_DEVICE_ORDER="PCI_BUS_ID",
                 NUMBA_CACHE_DIR=str(ROOT / ".cache/numba"), TRITON_CACHE_DIR=str(ROOT / ".cache/triton"),
                 TMPDIR=str(ROOT / ".cache/p22_tmp"))
FILES = ("schedule.py", "aggregate.py")

def require(condition, message):
    if not condition:
        raise ValueError(message)

def read(path):
    return json.loads(path.read_text())

def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    os.replace(temp, path)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()

def utc():
    return datetime.now(timezone.utc).isoformat()

def cases():
    return [(f"t{task:02d}", ep) for ep in range(10) for task in range(10)]

def episode_dir(run, task, ep):
    return run / "test" / task / f"ep{ep:03d}"

def receipt_path(run, task, ep):
    return run / "receipts" / f"{task}_ep{ep:03d}.json"

def runtime():
    digest = hashlib.sha256()
    for directory in ("atrace", "traceplan"):
        for path in sorted((ROOT / "src" / directory).glob("*.py")):
            digest.update(path.read_bytes())
    digest.update((ROOT / "scripts/run_episode.py").read_bytes())
    return digest.hexdigest()

def native_digest():
    digest = hashlib.sha256()
    for path in sorted(NATIVE.rglob("*.py")):
        digest.update(path.relative_to(NATIVE).as_posix().encode() + b"\0")
        digest.update(bytes.fromhex(sha(path)))
    return digest.hexdigest()

def instructions_sha():
    code = ("import hashlib; from atrace.v3_protocol import INSTRUCTIONS; "
            "print(hashlib.sha256(INSTRUCTIONS.encode()).hexdigest())")
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "PYTHONDONTWRITEBYTECODE": "1"}
    output = subprocess.check_output([str(ROOT / ".venv/bin/python"), "-c", code], env=env, text=True)
    return output.strip().splitlines()[-1]

def current_protocol():
    active = benchmark_protocol()
    require(active["benchmark_commit"] == git(BENCH, "rev-parse", "HEAD") and
            active["monitor_sha256"] == sha(BENCH / "libero10_collision/collision.py"),
            "loaded monitor differs from the benchmark checkout")
    metric = read(BENCH / "benchmark.json")["metric"]
    require(active["metric_version"] == metric["version"] and
            all(metric.get(k) == v for k, v in active["protocol"].items()),
            "monitor defaults disagree with benchmark.json")
    return active

def freeze_state(commit):
    require(ROOT.name == "agentic_trace_fast", "wrong fast repository")
    for repo in (ROOT, BENCH):
        require(not git(repo, "status", "--porcelain"), f"dirty repository: {repo}")
    # Only the hash-checked observer comes from BASE. It may also hold untracked local weights.
    require(not git(BASE, "status", "--porcelain", "--untracked-files=no"), "modified base sources")
    require(git(ROOT, "rev-parse", "HEAD") == commit, "HEAD differs from the freeze commit")
    require(sha(OBSERVER) == OBSERVER_SHA, "observer differs from the frozen P2.2 observer")

def verify(run, cohort, require_head=True):
    if require_head:
        freeze_state(cohort["commit"])
    else:
        require(not git(BENCH, "status", "--porcelain"), "dirty benchmark source for aggregation")
    require(all(cohort.get(k) == v for k, v in current_protocol().items()),
            "cohort and active benchmark protocols differ")
    require(sha(run / "cohort.json") == (run / "cohort.sha256").read_text().strip(), "cohort hash mismatch")
    require(cohort["observer_sha256"] == OBSERVER_SHA
            and sha(run / "observed_episode.py") == OBSERVER_SHA, "frozen provenance mismatch")
    require(cohort["instructions_sha256"] == P22_SHA, "incorrect original P2.2 prompt fingerprint")
    require(cohort["cases"] == [[t, e] for t, e in cases()] and cohort["flags"] == FLAGS and
            cohort["parts"] == PARTS and cohort["gpus"] == list(GPUS), "cohort settings mismatch")
    for name in FILES:
        require(sha(run / name) == cohort["orchestrator_sha256"][name], f"changed orchestrator: {name}")
    if require_head:
        require(runtime() == cohort["runtime_sha256"] and
                native_digest() == cohort["native_source_sha256"], "runtime or native prompt provider drift")

def prepare(run, commit):
    require(run.parent == ROOT / "runs" and re.fullmatch(r"v3_p22_gpu_libero10_full_\d{8}T\d{6}Z", run.name),
            "use runs/v3_p22_gpu_libero10_full_<UTC timestamp> for the cohort")
    freeze_state(commit)
    benchmark = current_protocol()
    source_hash = runtime()
    require(instructions_sha() == P22_SHA, "P2.2 instructions changed")
    run.mkdir(exist_ok=False)
    for name in FILES:
        shutil.copyfile(Path(__file__).with_name(name), run / name)
    shutil.copyfile(OBSERVER, run / "observed_episode.py")
    cohort = dict(placement="v3_p22_gpu", **benchmark, commit=commit,
                  base_commit=git(BASE, "rev-parse", "HEAD"),
                  observer_sha256=OBSERVER_SHA, observer_source=str(OBSERVER),
                  build=source_hash[:16], runtime_sha256=source_hash, native_source_sha256=native_digest(),
                  native_source=str(NATIVE), instructions_sha256=P22_SHA,
                  orchestrator_sha256={n: sha(run / n) for n in FILES}, created_utc=utc(),
                  flags=FLAGS, parts=PARTS, gpus=list(GPUS), cases=cases(),
                  thread_and_cache_environment={**{k: os.environ[k] for k in THREAD_ENV if k in os.environ},
                                                **STOCK_ENV},
                  command_template=[".venv/bin/python", "-B", "RUN/observed_episode.py",
                                    "scripts/run_episode.py", "--task", "{task}", "--episode", "{episode}",
                                    "--gpu", "{gpu}", "--out", "RUN/test/{task}/ep{episode:03d}", *FLAGS],
                  runner="scripts/run_episode.py", observer="observed_episode.py",
                  success="first check_success during controls or settle, without any monitored forbidden collision",
                  time="includes environment and harness initialization, policy, model calls and settling; "
                       "excludes segmenter initialization, GPU warmup and post-episode encoding")
    write(run / "cohort.json", cohort)
    (run / "cohort.sha256").write_text(sha(run / "cohort.json") + "\n")
    verify(run, read(run / "cohort.json"))
    for name in (*FILES, "cohort.json", "cohort.sha256", "observed_episode.py"):
        (run / name).chmod(0o444)
    print(run, flush=True)

def gpu_state(gpu):
    root = ET.fromstring(subprocess.check_output(["nvidia-smi", "-q", "-x", "-i", str(gpu)]))
    device = root.find("gpu")
    return {"uuid": device.findtext("uuid"), "pids": [p.text for p in device.findall("processes/process_info/pid")],
            "memory_used_mib": int(device.findtext("fb_memory_usage/used").split()[0]),
            "utilization_pct": int(device.findtext("utilization/gpu_util").split()[0])}

@contextmanager
def lock(path, nonblocking=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX | (fcntl.LOCK_NB if nonblocking else 0))
        yield f

def validate_protocol(cohort, summary, col):
    keys = ("benchmark_commit", "monitor_sha256", "metric_version")
    require(col.get("score_basis") == "measured" and
            all(summary.get(k) == col.get(k) == cohort[k] for k in keys) and
            summary.get("protocol") == cohort["protocol"] and
            all(col.get(k) == v for k, v in cohort["protocol"].items()),
            "expected measured results from the cohort's frozen collision monitor")

def validate_episode(run, cohort, task, ep):
    d = episode_dir(run, task, ep)
    args, s, col = (read(d / n) for n in ("args.json", "summary.json", "collision.json"))
    validate_protocol(cohort, s, col)
    checks = {"placement": "v3_p22_gpu", "service_tier": "default", "model": "gpt-6.2-astra",
              "effort": "high", "motion": "trace", "task": task, "episode": ep, "suite": None,
              "max_wall": 600, "cap_control_s": 600, "cap_calls": 50, "max_calls": 50,
              "video": True, "no_render": True, "hint": None, "instruction": None}
    require(all(args.get(k) == v for k, v in checks.items()), f"episode settings mismatch: {d}")
    require(s["task"] == task and s["episode"] == ep and s["build"] == cohort["build"] and
            s["turbo_parts"] == PARTS and s["placement"] == "v3_p22_gpu" and
            s["model"]["calls"] == col["model_queries"] and s["success"] == col["raw_goal_success"]
            and s["scene_collision_free"] == col["scene_collision_free"],
            f"episode provenance/metrics mismatch: {d}")
    for name in ("rec/meta.json", "rec/joint_margins.json", "rec/joint_margins.npz", "rec/free_body_motion.npz",
                 "planning_warmup.json", "rec/robot_points.npz", "video.mp4"):
        require((d / name).is_file() and (d / name).stat().st_size > 0, f"missing {d / name}")
    # --video always submits one initial frame, including zero-motion capped episodes.
    frames = subprocess.check_output(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=nb_frames",
         "-of", "csv=p=0", str(d / "video.mp4")], text=True).strip()
    require(int(frames) >= 1, f"video has no frames: {d}")
    return s, col

def argv(run, gpu, task, ep):
    return [str(ROOT / ".venv/bin/python"), "-B", str(run / "observed_episode.py"),
            str(ROOT / "scripts/run_episode.py"), "--task", task, "--episode", str(ep), "--gpu", str(gpu),
            "--out", str(episode_dir(run, task, ep)), *FLAGS]

def worker(run, cohort, gpu, jobs, guard, stopped):
    while not stopped.is_set():
        with guard:
            if not jobs:
                return
        try:
            with lock(ROOT / f".local/p22_gpu_{gpu}.lock") as gpu_lock:
                state = gpu_state(gpu)
                if not state["pids"] and state["memory_used_mib"] < 128 and state["utilization_pct"] == 0:
                    with guard:
                        if not jobs or stopped.is_set():
                            return
                        task, ep = jobs.popleft()
                    try:
                        with lock(run / "locks" / f"{task}_ep{ep:03d}.lock") as case_lock:
                            if not receipt_path(run, task, ep).exists():
                                execute(run, cohort, gpu, task, ep, state, gpu_lock, case_lock)
                            continue
                    except BlockingIOError:
                        with guard:
                            jobs.append((task, ep))
        except BlockingIOError:
            pass
        except BaseException:
            stopped.set()
            raise
        stopped.wait(5)

def execute(run, cohort, gpu, task, ep, state, gpu_lock, case_lock):
    verify(run, cohort)
    d = episode_dir(run, task, ep)
    d.parent.mkdir(parents=True, exist_ok=True)
    key = f"{task}_ep{ep:03d}"
    starts = run / "launches" / key
    starts.mkdir(parents=True, exist_ok=True)
    old = sorted(starts.glob("attempt_*.json"))
    if old:
        last = read(old[-1])
        exit_file = starts / f"exit_{last['attempt']:03d}.json"
        if exit_file.exists() and read(exit_file)["returncode"] == 0:
            finish_receipt(run, cohort, read(exit_file))
            return
    if old or d.exists():
        # Resume only a demonstrable startup failure. Protect incomplete policy runs from silent selection.
        require(bool(old) and not (d / "events.jsonl").exists() and not (d / "summary.json").exists()
                and not list((d / "model").glob("*.request.json")), f"incomplete active-policy episode: {key}")
        if d.exists():
            d.rename(starts / f"incomplete_{len(old):03d}")
    num = len(old) + 1
    command = argv(run, gpu, task, ep)
    record = dict(task=task, episode=ep, gpu=gpu, gpu_uuid=state["uuid"], idle_check=state,
                  started_utc=utc(), commit=cohort["commit"], runtime_sha256=cohort["runtime_sha256"],
                  cohort_sha256=sha(run / "cohort.json"), argv=command, attempt=num)
    meta = starts / f"attempt_{num:03d}.json"
    write(meta, record)
    env = {key: value for key, value in os.environ.items() if key not in THREAD_ENV}
    env.update(cohort["thread_and_cache_environment"])
    env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1")
    for key_name in ("NUMBA_CACHE_DIR", "TRITON_CACHE_DIR", "TMPDIR"):
        Path(env[key_name]).mkdir(parents=True, exist_ok=True)
    # The receipt writer and episode inherit both locks. A restarted scheduler can finish the cohort even
    # if its predecessor was interrupted mid-episode, without launching the same case or GPU twice.
    child_code = ("import sys; from pathlib import Path; from schedule import complete_launch; "
                  "complete_launch(Path(sys.argv[1]), tuple(map(int, sys.argv[2:])))")
    fds = (gpu_lock.fileno(), case_lock.fileno())
    print(f"{record['started_utc']} GPU {gpu}: {key}", flush=True)
    subprocess.run([sys.executable, "-B", "-c", child_code, str(meta), *map(str, fds)],
                   cwd=run, env=env, pass_fds=fds, check=True)

def complete_launch(meta, lock_fds):
    record = read(meta)
    run = meta.parents[2]
    cohort = read(run / "cohort.json")
    verify(run, cohort)
    task, ep, gpu, num = (record[k] for k in ("task", "episode", "gpu", "attempt"))
    require(record["argv"] == argv(run, gpu, task, ep) and record["cohort_sha256"] == sha(run / "cohort.json"),
            "launch metadata mismatch")
    key = f"{task}_ep{ep:03d}"
    with meta.with_suffix(".log").open("xb") as log:
        proc = subprocess.run(record["argv"], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                              pass_fds=lock_fds)
    record.update(returncode=proc.returncode, finished_utc=utc())
    write(meta.parent / f"exit_{num:03d}.json", record)
    if proc.returncode:
        raise RuntimeError(f"{key} exited {proc.returncode}; see {meta.with_suffix('.log')}")
    finish_receipt(run, cohort, record)
    print(f"{record['finished_utc']} GPU {gpu}: {key} complete", flush=True)

def finish_receipt(run, cohort, record):
    task, ep = record["task"], record["episode"]
    d = episode_dir(run, task, ep)
    validate_episode(run, cohort, task, ep)
    record.update(collision_sha256=sha(d / "collision.json"), summary_sha256=sha(d / "summary.json"))
    write(receipt_path(run, task, ep), record)

def schedule(run):
    with lock(run / "scheduler.lock"):
        cohort = read(run / "cohort.json")
        verify(run, cohort)
        jobs = deque()
        for task, ep in cases():
            receipt = receipt_path(run, task, ep)
            if receipt.exists():
                r = read(receipt)
                d = episode_dir(run, task, ep)
                require(r["cohort_sha256"] == sha(run / "cohort.json") and r["returncode"] == 0
                        and sha(d / "collision.json") == r["collision_sha256"]
                        and sha(d / "summary.json") == r["summary_sha256"], f"invalid receipt {receipt}")
            else:
                jobs.append((task, ep))
        guard, stopped = threading.Lock(), threading.Event()
        with ThreadPoolExecutor(max_workers=len(GPUS)) as pool:
            futures = [pool.submit(worker, run, cohort, gpu, jobs, guard, stopped) for gpu in GPUS]
            for future in futures:
                future.result()
        verify(run, cohort)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--commit", required=True, help="full frozen source commit SHA")
    p.add_argument("--run", type=Path, required=True)
    p = sub.add_parser("run")
    p.add_argument("--run", type=Path, required=True)
    opts = parser.parse_args()
    target = opts.run.resolve()
    if opts.action == "prepare":
        prepare(target, opts.commit)
    else:
        require(Path(__file__).resolve().parent == target, "invoke the prepared run's own schedule.py")
        schedule(target)
