"""Reproduce the four Stock comparisons from simulator logs and Responses usage receipts."""
import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np


ROOT = Path(__file__).resolve().parent
P22 = Path("/workspace/agentic_trace/runs/v3_trace_p2_2_compliant_contact_20261201T140930Z/dev3_final")
TASKS = {
    "put_the_bowl_on_the_plate": ("碗放盘", "libero_goal", 73.5),
    "open_the_top_drawer_and_put_the_bowl_inside": ("开顶屉并放碗", "libero_goal", 244.1),
    "KITCHEN_SCENE7_open_the_microwave": ("开微波炉", "libero_90", 84.0),
    "KITCHEN_SCENE1_open_the_bottom_drawer_of_the_cabinet": ("开底屉", "libero_90", 600.0),
}


def read(path):
    return json.loads(path.read_text())


def stats(values):
    if not values:
        return {"n": 0, "sum": 0, "mean": None, "p50": None, "p95": None, "max": None}
    return {"n": len(values), "sum": sum(values), "mean": mean(values),
            "p50": float(np.percentile(values, 50)), "p95": float(np.percentile(values, 95)), "max": max(values)}


def receipts(folder):
    rows = []
    for path in sorted(folder.glob("*.request.json")):
        response = path.with_name(path.name.replace(".request.json", ".response.json"))
        payload = read(response) if response.exists() else {}
        u = payload.get("usage") or {}
        rec = payload.get("record", {})
        out = u.get("output_tokens")
        reason = (u.get("output_tokens_details") or {}).get("reasoning_tokens")
        rows.append(dict(request=path.name, response=response.exists(), status=rec.get("status"),
                         input=u.get("input_tokens"), output=out, reasoning=reason, total=u.get("total_tokens"),
                         visible=out-reason if out is not None and reason is not None else None,
                         cached=(u.get("input_tokens_details") or {}).get("cached_tokens"),
                         errors=rec.get("errors", []), attempts=rec.get("attempts")))
    return rows


def episode(root, task, baseline):
    path = root / task
    args, summary = read(path/"args.json"), read(path/"summary.json")
    assert args["suite"] == TASKS[task][1] and args["init"] == 0 and args["task"] == task
    events = [json.loads(line) for line in (path/"events.jsonl").read_text().splitlines()]
    requests = [e["id"] for e in events if e["event"] == "trace_request"]
    results = [{"id": e["id"], "wall_ms": e["wall_ms"], "solve_ms": e["solve_ms"], "result": e["result"]}
               for e in events if e["event"] == "trace_result"]
    missing = [rid for rid in requests if rid not in {e["id"] for e in results}]
    seeds = [{"how": e["how"], "ok": e["ok"], "seconds": e["seconds"]}
             for e in events if e["event"] == "trace_seed"]
    repairs, repeats, previous = [], [], None
    for e in events:
        if e["event"] == "v3_contract":
            previous = None
        elif e["event"] == "v3_protocol_repair":
            reason = e["feedback"]["reason"]
            repairs.append(reason)
            if reason == previous:
                repeats.append(reason)
            previous = reason
    calls = receipts(path/"model")
    assert len(calls) == summary["model"]["calls"], (path, len(calls), summary["model"]["calls"])
    contact = read(path/"contacts.json")
    artifacts = {f: (path/f).is_file() and (path/f).stat().st_size > 0
                 for f in ("summary.json", "contacts.json", "events.jsonl", "video.mp4", "rec/telemetry.jsonl")}
    if not baseline:
        if (path/"planning_warmup.json").exists():
            warmup = read(path/"planning_warmup.json")["seconds"]
        else:
            warmup = None
        artifacts["planning_warmup.json"] = warmup is not None
        exit_code = read(root/"exit_codes.json")[task]
    else:
        warmup, exit_code = None, None
    log = root / (task + ".log")
    traceback_count = log.read_text(errors="replace").count("Traceback (most recent call last)") if log.exists() else None
    return dict(path=str(path), build=summary["build"], model=summary["model"]["name"], status=summary["status"],
                turbo_parts=summary.get("turbo_parts"), gpu_warmup_s=warmup, exit_code=exit_code,
                native=summary["success"], first_goal_step=summary["first_libero_done_step"],
                policy_finished=summary["policy_finished"], settle_steps=summary["settle_steps"],
                settled=summary["post_retreat_settled_goal"], wall_s=summary["wall_s_policy"],
                wall_total_s=summary["wall_s_total"], plan_s=summary["timing"].get("plan", 0),
                calls=calls, model_ok=summary["model"]["ok"], model_latency_s=summary["model"]["latency_s"],
                solver=results, unmatched_trace_requests=missing, seeds=seeds,
                blocked=summary["status"] == "blocked", protocol_repairs=repairs,
                repeated_protocol_errors=repeats, artifacts=artifacts, traceback_count=traceback_count,
                stock_contacts=contact)


def aggregate(rows):
    records = [r for row in rows for r in row["calls"]]
    token_stats = {k: stats([r[k] for r in records if r[k] is not None])
                   for k in ("input", "output", "reasoning", "visible", "total", "cached")}
    wall = [r["wall_ms"] for row in rows for r in row["solver"]]
    seeds = [r["seconds"] for row in rows for r in row["seeds"]]
    return dict(calls=len(records), tokens=token_stats,
                complete_receipts=sum(all(r[k] is not None for k in ("input", "output", "reasoning", "total")) for r in records),
                missing_responses=sum(not r["response"] for r in records),
                logged_errors=sum(len(r["errors"]) for r in records),
                solver_wall_ms=stats(wall), solver_over_1s=sum(v > 1000 for v in wall),
                solver_at_least_1s=sum(v >= 1000 for v in wall),
                seeds_s=stats(seeds), seeds_over_1s=sum(v > 1 for v in seeds),
                plan_s=sum(row["plan_s"] for row in rows),
                unmatched_trace_requests=sum(len(row["unmatched_trace_requests"]) for row in rows),
                stable=sum(row["settled"] for row in rows), native=sum(row["native"] for row in rows))


def num(value, precision=1):
    return "—" if value is None else f"{value:.{precision}f}"


def write_report(root, data):
    base, cur = data["P2.2"], data["v3_p22_gpu"]
    b, c = base["totals"], cur["totals"]
    before, after = b["tokens"]["visible"]["mean"], c["tokens"]["visible"]["mean"]
    reduction = 1-after/before if after is not None else None
    current_episodes = cur["episodes"]
    both_targets = all(current_episodes[k]["settled"] and current_episodes[k]["wall_s"] < spec[2]
                       for k, spec in list(TASKS.items())[:2])
    complete = all(r["exit_code"] == 0 and r["traceback_count"] == 0 and all(r["artifacts"].values())
                   for r in current_episodes.values())
    stable_protocol = not any(r["repeated_protocol_errors"] for r in current_episodes.values())
    wall_stats = c["solver_wall_ms"]
    qnames = {"p50": "中位数", "mean": "均值", "p95": "P95", "max": "最大值"}
    under = [name for key, name in qnames.items() if wall_stats[key] is not None and wall_stats[key] < 1000]
    subsecond_summary = ("低于 1 s 的统计量为" + "、".join(under)) if under else (
        "各统计量均达到或超过 1 s" if wall_stats["n"] else "没有已完成的 TRACE 请求")
    def verdict(ok):
        return "达到" if ok else "未达到"

    build = next(iter(current_episodes.values()))["build"]
    lines = [f"# v3_p22_gpu Stock 开发门槛 · `{build}`", "",
             "四个任务分别使用原版 LIBERO 的 init 0，每个预设、每个任务各一局。时间采用 summary.json 的 wall_s_policy，与原始 STOCK.md 一致。", "",
             f"- {verdict(both_targets)}两项碗任务均十步稳定且快于各自基线的要求。",
             f"- {verdict(complete)}四个进程正常退出、无 Python traceback 且预期产物齐全的要求。",
             f"- {verdict(stable_protocol)}零重复协议错误阻塞的要求。",
             f"- {subsecond_summary}。{wall_stats['n']} 次完成请求中有 {c['solver_at_least_1s']} 次达到或超过 1 s。",
             f"- 紧凑输出目标约为 100–160 可见 tokens/响应，四局实测为 {num(after)}。", "",
             "| Stock 任务 | P2.2 十步稳定 | GPU 原生成功 | GPU 十步稳定 | P2.2 秒 | GPU 秒 | 模型调用 | GPU 终止状态 |",
             "|---|---:|---:|---:|---:|---:|---:|---|"]
    for k,(name,_,ref) in TASKS.items():
        p, q = base["episodes"][k], cur["episodes"][k]
        assert p["wall_s"] == ref, (k, p["wall_s"], ref)
        lines.append(f"| {name} | {int(p['settled'])} | {int(q['native'])} | {int(q['settled'])} | {p['wall_s']:.1f} | {q['wall_s']:.1f} | {len(q['calls'])} | {q['status']} |")
    lines += ["", "十步稳定要求策略主动结束、完成十次保持且末态通过原生目标。Stock 接触日志记录超过 1 mm 的机器人接触和初态未出现的物体接触，其中包含抓取和放置产生的物理接触。", "",
              "| Stock 任务 | 退出码 | traceback | 协议修复/重复 | GPU 收据/调用 | 可见 tokens/响应 | TRACE 次数 | p50 / 均值 / p95 / 最大 ms | ≥1 s | 种子次数/总秒 | planning 总秒 | 接触 onset（机器人/物体） |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k,(name,_,_) in TASKS.items():
        row = cur["episodes"][k]
        totals = aggregate([row])
        wall, seed = totals["solver_wall_ms"], totals["seeds_s"]
        contact = row["stock_contacts"]["onsets"]
        robots = sum(e["kind"] == "robot" for e in contact)
        lines.append(f"| {name} | {row['exit_code']} | {row['traceback_count']} | {len(row['protocol_repairs'])}/{len(row['repeated_protocol_errors'])} | {totals['complete_receipts']}/{totals['calls']} | {num(totals['tokens']['visible']['mean'])} | {wall['n']} | {num(wall['p50'])} / {num(wall['mean'])} / {num(wall['p95'])} / {num(wall['max'])} | {totals['solver_at_least_1s']} | {seed['n']}/{seed['sum']:.2f} | {row['plan_s']:.1f} | {robots}/{len(contact)-robots} |")
    lines += ["", "每个已完成响应的可见输出为 usage.output_tokens 减 reasoning_tokens。均值以有记录的响应为分母，底层重试和缺失收据没有补零。", "",
              "| 预设 | 完整收据/逻辑调用 | 输入 | 含推理输出 | 推理 | 可见 | 合计 | 可见均值 | TRACE p50 / 均值 / p95 / 最大 ms | ≥1 s/完成请求 | seed 次数/总秒 | planning 总秒 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for label, totals in [("P2.2", b), ("v3_p22_gpu", c)]:
        tok, wall, seed = totals["tokens"], totals["solver_wall_ms"], totals["seeds_s"]
        lines.append(f"| {label} | {totals['complete_receipts']}/{totals['calls']} | {tok['input']['sum']} | {tok['output']['sum']} | {tok['reasoning']['sum']} | {tok['visible']['sum']} | {tok['total']['sum']} | {num(tok['visible']['mean'])} | {num(wall['p50'])} / {num(wall['mean'])} / {num(wall['p95'])} / {num(wall['max'])} | {totals['solver_at_least_1s']}/{wall['n']} | {seed['n']}/{seed['sum']:.2f} | {totals['plan_s']:.1f} |")
    lines += ["", f"附件给出的 P2.2 参考值约 330 tokens/响应。四个匹配任务的直接观测为 {num(before)}，GPU 为 {num(after)}，按匹配记录可见 tokens 减少 {num(reduction * 100 if reduction is not None else None)}%。",
              "", "每条 TRACE 耗时取 trace_result.wall_ms，记录端保留 0.1 ms，覆盖 TRACE 服务调用。统计直接使用该字段，展示时才对汇总值取舍。seed 时间来自独立的 trace_seed.seconds。planning 总秒采用 summary.timing.plan。策略墙钟还覆盖模型、运动执行、观察等阶段。GPU 预热位于控制计时起点之前。", "",
              f"GPU 日志含 {c['unmatched_trace_requests']} 条未返回结果的 TRACE 请求，{c['missing_responses']} 个无响应文件的模型调用，{c['logged_errors']} 条调用错误记录。每次调用、每条 TRACE、种子和 Stock 接触原始字段见 [stock_metrics.json](stock_metrics.json)。"]
    (root/"STOCK.md").write_text("\n".join(lines)+"\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-only", action="store_true")
    parser.add_argument("--run", type=Path, default=ROOT)
    args = parser.parse_args()
    data = {}
    groups = [("P2.2", P22)]
    if not args.baseline_only:
        groups.append(("v3_p22_gpu", args.run))
    for name, root in groups:
        episodes = {task: episode(root, task, name == "P2.2") for task in TASKS}
        data[name] = {"episodes": episodes, "totals": aggregate(episodes.values())}
    if args.baseline_only:
        print(json.dumps(data["P2.2"]["totals"], indent=2))
    else:
        assert len({row["build"] for row in data["v3_p22_gpu"]["episodes"].values()}) == 1
        (args.run/"stock_metrics.json").write_text(json.dumps(data, indent=2)+"\n")
        write_report(args.run, data)


if __name__ == "__main__":
    main()
