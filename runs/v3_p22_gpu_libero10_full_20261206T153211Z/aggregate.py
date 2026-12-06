"""Score one completed frozen v3_p22_gpu cohort using the benchmark's own aggregation."""
import argparse
from collections import defaultdict
import csv
from datetime import datetime
import io
import os
from pathlib import Path
import sys

import schedule as sched

sys.path.insert(0, str(sched.BENCH))
from libero10_collision import summarize_suite

BASELINES = {
    "P2.2": (0.74, 233.0, 11.97),
    "v3_turbo_gpu_r2": (0.66, 149.7, 9.89),
}
COUNTS = ("model_calls", "request_files", "response_files", "complete_usage", "missing_usage",
          "known_retry_attempts", "input_tokens", "output_tokens", "reasoning_tokens", "visible_tokens")


def require(condition, message):
    sched.require(condition, message)


def token_counts(folder, summary):
    calls = summary["model"]["calls"]
    requests = sorted((folder / "model").glob("*.request.json"))
    responses = sorted((folder / "model").glob("*.response.json"))
    stats = dict.fromkeys(COUNTS, 0)
    stats.update(model_calls=calls, request_files=len(requests), response_files=len(responses))
    request_names = {p.name.removesuffix(".request.json") for p in requests}
    require(len(requests) <= calls, f"extra logical requests in {folder}")
    for path in responses:
        payload = sched.read(path)
        usage, rec = payload.get("usage") or {}, payload["record"]
        tag = path.name.removesuffix(".response.json")
        require(tag in request_names and int(tag.split("_", 1)[0]) == rec["n"], f"unmatched {path}")
        if rec.get("status") == "ok":
            stats["known_retry_attempts"] += rec.get("attempts", 1) - 1
        else:
            stats["known_retry_attempts"] += max(0, len(rec.get("errors", [])) - 1)
        values = (usage.get("input_tokens"), usage.get("output_tokens"),
                  (usage.get("output_tokens_details") or {}).get("reasoning_tokens"))
        if any(v is None for v in values):
            continue
        inputs, outputs, reasoning = values
        require(all(type(v) is int and v >= 0 for v in values) and reasoning <= outputs,
                f"invalid usage {path}")
        require(rec.get("input_tokens") == inputs and rec.get("output_tokens") == outputs and
                rec.get("reasoning_tokens") == reasoning, f"token receipt disagrees with record: {path}")
        stats["complete_usage"] += 1
        stats["input_tokens"] += inputs
        stats["output_tokens"] += outputs
        stats["reasoning_tokens"] += reasoning
        stats["visible_tokens"] += outputs - reasoning
    stats["missing_usage"] = calls - stats["complete_usage"]
    if not stats["missing_usage"]:
        for key in ("output_tokens", "reasoning_tokens"):
            require(summary["model"][key] == stats[key], f"{key} summary mismatch: {folder}")
    return stats


def verify_receipt(run, cohort, cohort_sha, task, ep, folder):
    receipt = sched.read(sched.receipt_path(run, task, ep))
    gpu = receipt["gpu"]
    idle = receipt["idle_check"]
    require(gpu in sched.GPUS and sched.read(folder / "args.json")["gpu"] == gpu and
            idle["uuid"] == receipt["gpu_uuid"] and not idle["pids"] and
            idle["memory_used_mib"] < 128 and idle["utilization_pct"] == 0, f"GPU mismatch: {folder}")
    require(receipt["commit"] == cohort["commit"] and receipt["runtime_sha256"] == cohort["runtime_sha256"] and
            receipt["cohort_sha256"] == cohort_sha and receipt["returncode"] == 0 and
            (receipt["task"], receipt["episode"]) == (task, ep) and
            receipt["argv"] == sched.argv(run, gpu, task, ep), f"invalid launch receipt: {folder}")
    for name in ("summary", "collision"):
        require(receipt[f"{name}_sha256"] == sched.sha(folder / f"{name}.json"), f"changed {name}: {folder}")
    return receipt


def totals(rows):
    result = {key: sum(r[key] for r in rows) for key in COUNTS}
    n = result["complete_usage"]
    result["recorded_total_tokens"] = result["input_tokens"] + result["output_tokens"]
    result["visible_tokens_per_complete_response"] = result["visible_tokens"] / n if n else None
    return result


def mean(group, key):
    return group[key]["mean"] if group[key] else None


def fmt(value, places):
    return "—" if value is None else f"{value:.{places}f}"


def report(cohort, canonical, usage):
    suite = canonical["suite"]
    rate = suite["success_wo_collision_rate"]
    sec, queries = (mean(suite, key) for key in ("execution_time_s", "model_queries"))
    lines = ["# v3_p22_gpu · LIBERO10-Collision", "",
             f"The frozen cohort achieved **{suite['success_wo_collision_count']}/100** successes without a scene collision. "
             f"Those episodes averaged **{fmt(sec, 1)} s** of execution and **{fmt(queries, 2)} model queries**.",
             "", "## Comparison", "",
             "| Placement | Success without collision | Mean execution (s) | Mean model queries |",
             "|---|---:|---:|---:|",
             f"| v3_p22_gpu | {rate:.0%} | {fmt(sec, 1)} | {fmt(queries, 2)} |"]
    for name, (base_rate, base_s, base_q) in BASELINES.items():
        lines.append(f"| {name} | {base_rate:.0%} | {base_s:.1f} | {base_q:.2f} |")
    lines += ["", "The P2.2 and v3_turbo_gpu_r2 values are the supplied reference results. "
              "Each row averages time and queries over its own collision-free successes.",
              "", "## Tasks", "",
              "| Task | Clean successes / episodes | Success rate | Mean execution (s) | Mean queries |",
              "|---|---:|---:|---:|---:|"]
    for task, group in canonical["per_task"].items():
        lines.append(f"| {task.upper()} | {group['success_wo_collision_count']} / {group['episode_count']} "
                     f"| {group['success_wo_collision_rate']:.0%} | {fmt(mean(group, 'execution_time_s'), 1)} "
                     f"| {fmt(mean(group, 'model_queries'), 2)} |")
    lines += ["", "## Model accounting", "",
              "| Population | Logical queries | Complete / missing usage | Known retries | Input | Output | Reasoning | Visible | Visible / complete response |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for key, a in usage.items():
        population = "All 100 episodes" if key == "all_episodes" else "Collision-free successes"
        lines.append(f"| {population} | {a['model_calls']:,} | {a['complete_usage']:,} / {a['missing_usage']:,} "
                     f"| {a['known_retry_attempts']:,} | {a['input_tokens']:,} | {a['output_tokens']:,} "
                     f"| {a['reasoning_tokens']:,} | {a['visible_tokens']:,} "
                     f"| {fmt(a['visible_tokens_per_complete_response'], 1)} |")
    lines += ["", "Logical queries use the runner's per-episode call count. Token sums cover responses with complete "
              "provider usage. Visible output equals output minus reasoning. Known retries come from saved response "
              "records. Token use by failed attempts and calls missing complete usage remains unknown.",
              "", "## Frozen evaluation", "",
              f"Source commit `{cohort['commit']}`, runtime SHA-256 `{cohort['runtime_sha256']}`, "
              f"observer SHA-256 `{cohort['observer_sha256']}`, benchmark commit `{cohort['benchmark_commit']}`.",
              "", "The scene-contact-v3 monitor covers the entire episode. The runner records goal success at the "
              "first successful LIBERO check during execution or settling. The canonical aggregator conditions "
              "execution time and queries on success without collision. Timing starts before environment and "
              "harness initialization and includes model calls, execution and settling through termination. "
              "Segmenter loading and GPU warmup precede the timer. Video encoding follows it.",
              "", "[Canonical metrics](results.json) · [Per-episode records](episodes.csv) · [Frozen cohort](cohort.json)", ""]
    return "\n".join(lines)


def write_text(path, body):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(body)
    os.replace(temp, path)


def aggregate(run):
    cohort = sched.read(run / "cohort.json")
    sched.verify(run, cohort, require_head=False)
    cohort_sha = sched.sha(run / "cohort.json")
    expected = sched.cases()
    folders = {sched.episode_dir(run, task, ep) for task, ep in expected}
    receipts = {sched.receipt_path(run, task, ep) for task, ep in expected}
    require({p.parent for p in (run / "test").rglob("collision.json")} == folders, "collision record coverage differs")
    require(set((run / "receipts").glob("*.json")) == receipts, "receipt coverage differs")
    rows, collisions = [], []
    intervals, gpu_uuids = defaultdict(list), {}
    for task, ep in sorted(expected):
        folder = sched.episode_dir(run, task, ep)
        record = verify_receipt(run, cohort, cohort_sha, task, ep, folder)
        summary, col = sched.validate_episode(run, cohort, task, ep)
        gpu, uid = record["gpu"], record["gpu_uuid"]
        require(gpu_uuids.setdefault(gpu, uid) == uid, f"inconsistent GPU identity: {folder}")
        start, end = [datetime.fromisoformat(record[k]) for k in ("started_utc", "finished_utc")]
        require(start.tzinfo is not None and end.tzinfo is not None and start <= end, f"bad timestamps: {folder}")
        intervals[uid].append((start, end))
        require(col.get("task", task) == task and col.get("episode", ep) == ep, f"mislabelled collision record: {folder}")
        collisions.append(dict(col, task=task))
        rows.append(dict(task=task, episode=ep, gpu=gpu, gpu_uuid=uid, status=summary["status"],
                         raw_goal_success=col["raw_goal_success"], scene_collision_free=col["scene_collision_free"],
                         success_wo_collision=col["success_wo_collision"], scene_collision_count=col["scene_collision_count"],
                         execution_time_s=col["execution_time_s"], model_queries=col["model_queries"],
                         **token_counts(folder, summary)))
    for uid, times in intervals.items():
        times.sort()
        require(all(a[1] <= b[0] for a, b in zip(times, times[1:])), f"overlapping episodes on {uid}")
    canonical = summarize_suite(collisions)
    require(canonical["metric_version"] == cohort["metric_version"] and canonical["suite"]["episode_count"] == 100,
            "invalid canonical coverage or metric")
    usage = {"all_episodes": totals(rows),
             "collision_free_successes": totals([row for row in rows if row["success_wo_collision"]])}
    body = io.StringIO()
    writer = csv.DictWriter(body, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    markdown = report(cohort, canonical, usage)
    sched.write(run / "results.json", dict(canonical, token_accounting=usage))
    write_text(run / "episodes.csv", body.getvalue())
    write_text(run / "REPORT.md", markdown)
    return canonical


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    opts = parser.parse_args()
    directory = opts.run.resolve()
    require(directory == Path(__file__).resolve().parent, "invoke the frozen cohort's aggregate.py")
    aggregate(directory)
