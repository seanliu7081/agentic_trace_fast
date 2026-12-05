"""Verify paired settings, initial RGB and frozen scores, then report the four cohorts."""
from collections import Counter
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import re
import statistics
import sys

sys.dont_write_bytecode = True
RUN = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("turbo_score", RUN.parent / "v3_turbo_smoke/score_turbo.py")
scorer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scorer)
LABELS = dict(p22="P2.2", fast_final="v3_fast", default_revised="v3_turbo (7cff033)", gpu="v3_turbo_gpu")


def orientation_counts(folder):
    counts = Counter()
    for file in sorted((folder / "model").glob("*.response.json")):
        output = scorer.read(file).get("output") or {}
        for line in output.get("ops", []):
            # Measurements have their own q= query syntax. Only count rotation tokens on moves.
            motion = re.split(r"\s+(?:obj=|@(?:held|rel|obs)\b)", line)[0]
            for candidate in motion.split("|"):
                words = candidate.split()
                if words and words[0] in ("T", "C"):
                    for token in words[1:]:
                        for prefix in ("tilt", "down", "q="):
                            if token.startswith(prefix):
                                counts[prefix] += 1
        for seg in output.get("segments", []):
            counts["JSON"] += sum(item.get("quaternion_wxyz") is not None for item in seg["candidates"])
    return counts


def fmt(v):
    return f"{v:.2f}" if isinstance(v, float) else str(v)


def metrics(row):
    straight, trace = [row["trace_modes"].get(k, {}) for k in ("straight", "trace")]
    seed = row["seed"]
    mean = lambda xs: statistics.mean(xs) if xs else "—"
    o = row["orientations"]
    return {
        "严格成功": row["strict"], "十步保持成功": row["settled"],
        "Monitor 无碰撞成功": row["monitor"], "User Rule 无碰撞成功": row["user"],
        "Monitor / User Rule 碰撞起点": f'{row["onsets"]} / {row["user_onsets"]}',
        "规划 timing.plan (s)": row["plan"],
        "straight / trace 请求数": f'{straight.get("starts",0)} / {trace.get("starts",0)}',
        "straight / trace solve_ms (ms)": " / ".join(f'{d.get("solve_s",0)*1000:.1f}' for d in (straight,trace)),
        "straight / trace certify_ms (ms)": " / ".join(f'{d.get("cert_s",0)*1000:.1f}' for d in (straight,trace)),
        "seed 次数 / 平均 / 最大 (s)": f'{len(seed)} / {fmt(mean(seed))} / {fmt(max(seed) if seed else "—")}',
        "模型调用 / 有 usage 回执": f'{row["calls"]} / {len(row["visible"])}',
        "可见 / reasoning tokens 每完整回执": f'{fmt(mean(row["visible"]))} / {fmt(mean(row["reasoning"]))}',
        "tilt / down / q= / JSON 四元数": " / ".join(str(o[k]) for k in ("tilt","down","q=","JSON")),
        "timing.model (s)": row["model"], "timing.execute (s)": row["execute"],
        "20 Hz 步数": row["steps"], "control_s (s)": row["wall"]}


def section(rows):
    header = ["指标", *LABELS.values()]
    values = [metrics(r) for r in rows]
    return table(header, [[k, *(fmt(v[k]) for v in values)] for k in values[0]])


def table(headers, rows):
    return "\n".join("| " + " | ".join(map(str, r)) + " |" for r in [headers, ["---"]*len(headers), *rows])


def main():
    cohorts = scorer.cohorts(LABELS)
    totals = {}
    for name, rows in cohorts.items():
        for row in rows:
            row["orientations"] = orientation_counts(row["run"])
        totals[name] = scorer.total(rows)
        totals[name]["orientations"] = sum((r["orientations"] for r in rows), Counter())
    for ref, current in zip(cohorts["default_revised"], cohorts["gpu"], strict=True):
        old = scorer.read(sorted((ref["run"] / "model").glob("*.request.json"))[0])
        new = scorer.read(sorted((current["run"] / "model").glob("*.request.json"))[0])
        pattern = r" tiltAz,El or tiltAz,El,Yaw .*? when clearance is tight\."
        stripped, replacements = re.subn(pattern, "", new["instructions"])
        assert replacements == 1 and stripped == old["instructions"]
        assert old["text"]["format"] == new["text"]["format"]
    execution_count = 0
    graphs = Counter()
    for row in cohorts["gpu"]:
        for call in scorer.records(row["run"] / "trace/trace.jsonl"):
            stats = call["response"]["stats"]
            graphs.update({k: stats.get(k, 0) for k in ("graph_captures", "graph_replays", "graph_fallbacks")})
        certified = set()
        for event in scorer.records(row["run"] / "events.jsonl"):
            if event["event"] == "trace_result" and event["result"] == "certified":
                certified.add(event["id"])
            if event["event"] == "exec_timed":
                assert event["request_id"] in certified
                execution_count += 1
    gpu = totals["gpu"]
    evidence = {m: [{k: v for k, v in r.items() if k != "run"} for r in rows] for m, rows in cohorts.items()}
    monitor_file = scorer.matched.BENCH.parent / "libero10_collision/collision.py"
    manifest = {
        "production_commit": "6b1a5fe", "build": cohorts["gpu"][0]["build"],
        "benchmark": "fe6a56bb37727e19def44122b5dae9691858725a", "monitor": "scene-contact-v3",
        "monitor_sha256": sha256(monitor_file.read_bytes()).hexdigest(),
        "user_rule_sha256": sha256(scorer.matched.RULE_PATH.read_bytes()).hexdigest(),
        "observer_sha256": "affebb923eb122edf53cee5f88b804739c87b4ea9eb1992987810195664a6ef7",
        "episodes": [{k: r[k] for k in ("key","build","initial","state_hash","thresholds",
                                          "protocol_digest","actual_tiers")} |
                     {"physical_gpu": r["args"]["gpu"], "artifact_sha256": {
                         name: sha256((r["run"] / name).read_bytes()).hexdigest() for name in
                         ("args.json","summary.json","collision.json","events.jsonl","trace/trace.jsonl")}}
                     for r in cohorts["gpu"]]}
    assert manifest["monitor_sha256"] == "49de4763804ed20a0a70babdddcb8d2b29e51803468584ed5eb8a94f038e8785"
    assert manifest["build"] == "228c79e7c7a1d46d"
    (RUN / "cohort_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (RUN / "paired_metrics.json").write_text(json.dumps(evidence, indent=2) + "\n")
    goal = "达到" if gpu["plan"] < 20 else "未达到"
    text = ["# 六个配对初态的 GPU 规划评测",
            f'六局合计规划 **{gpu["plan"]:.2f} s**，{goal}严格小于 20.0 s 的目标。'
            f'修订版为 {totals["default_revised"]["plan"]:.2f} s。新配置严格成功 **{gpu["strict"]}/6**，'
            f'十步保持 **{gpu["settled"]}/6**，Monitor 和 User Rule 无碰撞成功为 **{gpu["monitor"]}/6** 和 **{gpu["user"]}/6**。',
            "## 六局合计", section(totals.values()), "## 共同严格成功初态上的 control_s",
            "每行使用两组都严格成功的初态。加速比取基线 control_s 之和除以新配置在同一子集上的和。"]
    speeds = []
    for name in list(LABELS)[:-1]:
        pairs = [(a,b) for a,b in zip(cohorts[name],cohorts["gpu"],strict=True) if a["strict"] and b["strict"]]
        a, b = sum(x["wall"] for x,_ in pairs), sum(y["wall"] for _,y in pairs)
        speeds.append([LABELS[name], ", ".join(x["key"] for x,_ in pairs) or "—",
                       f"{a:.1f}", f"{b:.1f}", f"{a/b:.2f}×" if b else "—"])
    text.append(table(["基线","共同成功初态","基线 s","GPU s","加速比"], speeds))
    revised = totals["default_revised"]
    text.extend(["## 规划耗时与方向选择",
                 f'相对修订版，六局规划减少 {revised["plan"]-gpu["plan"]:.2f} s。'
                 f'新配置的 TRACE 请求中，straight 累计求解 {gpu["trace_modes"]["straight"]["solve_s"]:.2f} s，'
                 f'trace 累计求解 {gpu["trace_modes"]["trace"]["solve_s"]:.2f} s。'
                 f'另有 {len(gpu["seed"])} 次 seed，合计 {sum(gpu["seed"]):.2f} s。'])
    text.append(f'求解器记录了 {graphs["graph_captures"]} 次 CUDA 图捕获、{graphs["graph_replays"]} 次重放，'
                f'另有 {graphs["graph_fallbacks"]} 次回退到 eager 求解。')
    slowest = max(cohorts["gpu"], key=lambda r: r["plan"])
    text.append(f'规划耗时最多的是 {slowest["key"]}，共 {slowest["plan"]:.2f} s，'
                f'占六局的 {100*slowest["plan"]/gpu["plan"]:.1f}%。该局完成 {slowest["solves"]} 次 TRACE 请求，'
                f'其中 {slowest["no_path"]} 次返回 no_path。')
    compare = []
    for old, new in zip(cohorts["default_revised"], cohorts["gpu"], strict=True):
        if new["key"].split("/")[0] in ("t01", "t09"):
            for row in (old, new):
                o = row["orientations"]
                compare.append([row["key"], LABELS[row["mode"]], o["tilt"], o["down"], o["q="], row["calls"],
                                fmt(statistics.mean(row["reasoning"])) if row["reasoning"] else "—"])
    text.extend([table(["初态","配置","tilt","down","q=","模型调用","平均 reasoning tokens"],compare),
                 "每个初态每组只有一次独立模型采样。方向选择、搜索请求数和动作轨迹都会变化。固定输出回放可单独比较相同模型输出下的规划耗时。"])
    text += ["## 逐局对照"]
    for group in zip(*cohorts.values(),strict=True):
        text.extend(["### " + group[0]["key"], section(group),
                     table(["配置","终止状态"], [[label,r["status"]] for label,r in zip(LABELS.values(),group)])])
    text += ["## 初态核验", "四组逐局核验初态文件、首个请求中的两张解码 RGB 图像、相机标签及五项碰撞阈值。下表为像素 SHA-256。",
             table(["初态","External RGB","Wrist RGB"], [[r["key"], *r["initial"]] for r in cohorts["gpu"]]),
             "## 口径与复算",
             "每个初态每种配置各运行一次。gpt-6.2-astra、high、default 档位，模型请求和控制墙钟硬上限分别为 50 次和 600 s。GPU 队列每局独占物理卡 0–5 中的一张。",
             "计分沿用 scene-contact-v3、冻结的 User Rule 和历史 T04/T06 原生目标口径。严格成功要求在预算内达成目标，十步保持还要求主动结束并通过保持检查。两种无碰撞成功均以严格成功为前提。",
             "solve_ms 含 certify_ms，timing.plan 含服务和种子耗时。timing.execute 仅记录 TRACE transit 执行。control_s 是各局策略墙钟，包含模型等待。合计取六局之和。"
             "推理与可见 tokens 按有 usage 的完整回执计算。方向统计按模型发出的动作候选计数，包括备选和协议修复前的输出。JSON 列计数原生协议中显式给出的 quaternion_wxyz。",
             f'正式六局的 {execution_count} 个 exec_timed 记录均能匹配到先前返回 certified 的同一请求。运行代码中 certify 和 retime 与 7cff033 一致。T00/T04 固定回放的独立 CPU 复核见离线报告。',
             f'代码摘要为 `{cohorts["gpu"][0]["build"]}`。预热只用合成输入，每局在计时器启动前执行，用时分别为 '
             + ", ".join(f'{scorer.read(r["run"]/"planning_warmup.json")["seconds"]:.2f}' for r in cohorts["gpu"]) + " s。",
             "正式评测冻结提交为 `6b1a5fe`。后续提交 `7e23bf3` 修复通用地图重建时保留 GPU 查询后端的行为。该路径独立于本批六局使用的 V3 观测更新。修复后的完整回归为 213 项通过。[后续回归日志](rebuild_regression.log)",
             "[离线验证](OFFLINE.md) · [逐局数据及配置](paired_metrics.json) · [复算程序](score.py) · [运行清单与原始文件校验值](cohort_manifest.json) · [六局启动日志](launcher.log)"]
    (RUN / "COMPARISON.md").write_text("\n\n".join(text) + "\n")


if __name__ == "__main__":
    main()
