"""Recompute the five paired cohorts from their episode logs, including the independent GPU repeat."""
from collections import Counter
import importlib.util
import json
from pathlib import Path
import re
from statistics import mean
import sys

sys.dont_write_bytecode = True
RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
sys.path.insert(0, str(ROOT / "src"))
from atrace.v3_turbo_protocol import _rotation, _SUFFIX, _TILT

spec = importlib.util.spec_from_file_location("turbo_score", RUN.parent / "v3_turbo_smoke/score_turbo.py")
scorer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scorer)
LABELS = {"p22": "P2.2", "fast_final": "v3_fast", "default_revised": "v3_turbo (7cff033)",
          "gpu": "v3_turbo_gpu (6b1a5fe)", "gpu_r2": "v3_turbo_gpu_r2 (55fb2dd)"}
ORIENTATIONS = ("tilt", "down", "q=", "JSON")


def orientation_counts(folder):
    counts = Counter()
    for file in sorted((folder / "model").glob("*.response.json")):
        output = scorer.read(file).get("output") or {}
        for line in output.get("ops", []):
            for candidate in _SUFFIX.split(line, maxsplit=1)[0].split("|"):
                words = re.sub(r"\s*,\s*", ",", candidate.strip()).split()
                if not words or words[0] not in ("T", "C"):
                    continue
                args = words[2:] if words[1:2] in (["a"], ["d"]) else words[1:]
                if len(args) != 2:
                    continue
                rotation = args[1]
                for prefix in ORIENTATIONS[:3]:
                    if rotation.startswith(prefix):
                        try:
                            _rotation(rotation, [1., 0., 0., 0.])
                        except ValueError:
                            continue
                        counts[prefix] += 1
        for segment in output.get("segments", []):
            counts["JSON"] += sum(item.get("quaternion_wxyz") is not None for item in segment["candidates"])
    return counts


def enrich(row):
    events = scorer.records(row["run"] / "events.jsonl")
    row["no_path_segments"] = sum(e["event"] == "v3_segment_end" and e["result"].get("reason") == "no_path"
                                  for e in events)
    result_count = Counter(e["id"] for e in events if e["event"] == "trace_result" and e["result"] == "no_path")
    log = row["run"] / "trace/trace.jsonl"
    logged = scorer.records(log) if log.exists() else []
    # A hard wall-clock stop can interrupt between service log and trace_result.
    from_log = Counter(x["request"]["request_id"] for x in logged if x["response"]["result"] == "no_path")
    assert result_count <= from_log and sum(result_count.values()) == row["no_path"], row["run"]
    row["monitor_affected"] = int(row["onsets"] > 0)
    row["user_affected"] = int(row["user_onsets"] > 0)
    row["orientations"] = orientation_counts(row["run"])
    for key in ORIENTATIONS:
        row["orientations"].setdefault(key, 0)


def read_runs():
    # Keep the historical scoring, including calibrated goals and the same frozen collision rule.
    cohorts = scorer.cohorts(list(LABELS)[:-1])
    r2 = cohorts["gpu_r2"] = []
    for old, (task, episode) in zip(cohorts["gpu"], scorer.CASES, strict=True):
        row = scorer.score("gpu", task, episode, run=RUN / "live_r2" / old["key"])
        row["mode"] = "gpu_r2"
        assert row["key"] == old["key"] and row["initial"] == old["initial"], row["run"]
        for key in ("thresholds", "state_hash"):
            assert row[key] == old[key], (row["run"], key)
        assert {k:v for k,v in row["args"].items() if k != "out"} == {
            k:v for k,v in old["args"].items() if k != "out"}, (row["run"], "args")
        a, b = (scorer.read(sorted((r["run"] / "model").glob("*.request.json"))[0]) for r in (old, row))
        old_tilt = ('tiltAz,El or tiltAz,El,Yaw tilts downYaw (default Yaw=0) by El degrees '
                    '(0..180, 90=horizontal) toward WORLD azimuth Az (0=+X, 90=+Y); '
                    'prefer down/tilt and 1..3 "|" angle candidates when clearance is tight.')
        assert a["instructions"].count(old_tilt) == 1
        assert a["instructions"].replace(old_tilt,_TILT) == b["instructions"] and a["text"]["format"] == b["text"]["format"]
        assert row["build"] == "4d21c9e5a13b584d" and old["build"] == "228c79e7c7a1d46d"
        assert row["args"]["gpu"] == len(r2)
        r2.append(row)
    for old, gpu in zip(cohorts["default_revised"], cohorts["gpu"], strict=True):
        req = lambda r: scorer.read(sorted((r["run"] / "model").glob("*.request.json"))[0])
        a, b = req(old), req(gpu)
        stripped, n = re.subn(r" tiltAz,El or tiltAz,El,Yaw .*? when clearance is tight\.", "", b["instructions"])
        assert n == 1 and stripped == a["instructions"] and a["text"]["format"] == b["text"]["format"]
    totals = {}
    for name, rows in cohorts.items():
        for row in rows:
            enrich(row)
        t = totals[name] = scorer.total(rows)
        for key in ("no_path_segments", "monitor_affected", "user_affected"):
            t[key] = sum(r[key] for r in rows)
        t["orientations"] = Counter({k:sum(r["orientations"][k] for r in rows) for k in ORIENTATIONS})
    elapsed = scorer.read(RUN / "live_r2/launcher_elapsed.json")
    assert elapsed["commit"].startswith("55fb2dd") and set(elapsed["episodes"]) == {r["key"] for r in r2}
    totals["gpu_r2"]["launcher_elapsed_s"] = elapsed["cohort_elapsed_s"]
    for row in r2:
        process = elapsed["episodes"][row["key"]]
        assert process["exit_code"] == 0 and process["physical_gpu"] == row["args"]["gpu"]
        row["process_elapsed_s"] = process["elapsed_s"]
    return cohorts, totals


def table(headers, rows):
    return "\n".join("| " + " | ".join(map(str, r)) + " |" for r in [headers, ["---"]*len(headers), *rows])


def fmt(v):
    return f"{v:.2f}" if isinstance(v, float) else str(v)


def mean_text(xs):
    return f"{mean(xs):.2f}" if xs else "—"


def metrics(row):
    straight, trace = [row["trace_modes"].get(k, {}) for k in ("straight", "trace")]
    seed = row["seed"]
    return {
        "严格成功": row["strict"], "十步保持成功": row["settled"],
        "Monitor / User Rule 无碰撞成功": f'{row["monitor"]} / {row["user"]}',
        "Monitor / User Rule 有碰撞的局数": f'{row["monitor_affected"]} / {row["user_affected"]}',
        "Monitor / User Rule 碰撞起点数": f'{row["onsets"]} / {row["user_onsets"]}',
        "规划 timing.plan (s)": row["plan"],
        "straight / trace 请求数": f'{straight.get("starts",0)} / {trace.get("starts",0)}',
        "TRACE 返回 no_path / 以 no_path 结束的动作段": f'{row["no_path"]} / {row["no_path_segments"]}',
        "straight / trace 累计 solve_ms (ms)": " / ".join(f'{d.get("solve_s",0)*1000:.1f}' for d in (straight,trace)),
        "straight / trace 其中 certify_ms (ms)": " / ".join(f'{d.get("cert_s",0)*1000:.1f}' for d in (straight,trace)),
        "seed 次数 / 合计 / 平均 / 最大 (s)": f'{len(seed)} / {sum(seed):.2f} / {mean_text(seed)} / {fmt(max(seed)) if seed else "—"}',
        "模型调用 / 有 usage 回执": f'{row["calls"]} / {len(row["visible"])}',
        "平均可见 / reasoning tokens 每完整回执": f'{mean_text(row["visible"])} / {mean_text(row["reasoning"])}',
        "tilt / down / q= / JSON 四元数": " / ".join(str(row["orientations"][k]) for k in ORIENTATIONS),
        "timing.model (s)": row["model"], "timing.execute (s)": row["execute"],
        "20 Hz 步数": row["steps"], "control_s (s)": row["wall"]}


def section(rows):
    values = [metrics(r) for r in rows]
    return table(["指标", *LABELS.values()], [[k, *(fmt(v[k]) for v in values)] for k in values[0]])


def common_success(cohorts, target):
    data = []
    for name in LABELS:
        if name == target:
            break
        pairs = [(a,b) for a,b in zip(cohorts[name],cohorts[target],strict=True) if a["strict"] and b["strict"]]
        a, b = sum(x["wall"] for x,_ in pairs), sum(y["wall"] for _,y in pairs)
        data.append([LABELS[name], LABELS[target], ", ".join(x["key"] for x,_ in pairs) or "—",
                     f"{a:.1f}", f"{b:.1f}", f"{a/b:.2f}×" if b else "—"])
    return data


def certification(rows):
    total = 0
    graphs = Counter()
    for row in rows:
        certified = set()
        for event in scorer.records(row["run"] / "events.jsonl"):
            if event["event"] == "trace_result" and event["result"] == "certified":
                certified.add(event["id"])
            elif event["event"] == "exec_timed":
                assert event["request_id"] in certified, row["run"]
                total += 1
        log = row["run"] / "trace/trace.jsonl"
        for call in scorer.records(log) if log.exists() else []:
            stats = call["response"]["stats"]
            graphs.update({k:stats.get(k,0) for k in ("graph_captures","graph_replays","graph_fallbacks")})
    return total, graphs


def report(cohorts, totals):
    r1, r2 = totals["gpu"], totals["gpu_r2"]
    target = "达到" if r2["plan"] < 20 else "未达到"
    old_t04, new_t04 = [next(r for r in cohorts[m] if r["key"] == "t04/ep004") for m in ("gpu","gpu_r2")]
    events = scorer.read(new_t04["run"] / "collision.json")["onset_events"]
    assert len(events) == new_t04["onsets"] and all(
        e["trigger"] == "contact_force" and {e["geom1"],e["geom2"]} == {"gripper0_hand_collision","collision_obstacle_1_g1"}
        for e in events)
    text = ["# 六个配对初态的 GPU 规划评测",
            f'第二轮（R2）严格成功 **{r2["strict"]}/6**，十步保持 **{r2["settled"]}/6**，'
            f'Monitor 和 User Rule 无碰撞成功分别为 **{r2["monitor"]}/6** 和 **{r2["user"]}/6**。'
            f'六局规划共 **{r2["plan"]:.2f} s**，{target}严格小于 20.0 s 的目标。'
            f'首轮（R1）为 {r1["plan"]:.2f} s，修订版 v3_turbo 为 {totals["default_revised"]["plan"]:.2f} s。'
            f'从 R1 到 R2，Monitor 检出碰撞的回合从 {r1["monitor_affected"]}/6 降至 {r2["monitor_affected"]}/6，'
            f'起点数从 {r1["onsets"]} 升至 {r2["onsets"]}。User Rule 两轮均有 {r2["user_affected"]}/6 回合符合碰撞条件，'
            f'起点数由 {r1["user_onsets"]} 升至 {r2["user_onsets"]}。R2 的 T04 有 {len(events)} 个起点，'
            '全部由夹爪掌部 `gripper0_hand_collision` 与障碍几何 `collision_obstacle_1_g1` 的接触力触发。'
            '[T04 碰撞记录](live_r2/t04/ep004/collision.json)',
            "## 六局合计",section(totals.values()),"## 共同严格成功初态上的 control_s",
            "每行仅取两组都严格成功的初态，加速比为基线策略墙钟之和除以 GPU 组在同一子集上的策略墙钟之和。",
            table(["基线","GPU 组","共同成功初态","基线 s","GPU 组 s","加速比"],
                  common_success(cohorts,"gpu") + common_success(cohorts,"gpu_r2")),
            "## 两轮 GPU 的逐局变化",
            table(["初态","规划 R1 → R2 (s)","TRACE no_path R1 → R2","模型调用 R1 → R2",
                   "Monitor 起点 R1 → R2","User Rule 起点 R1 → R2"],
                  [[a["key"], f'{a["plan"]:.2f} → {b["plan"]:.2f}',
                    *(f"{a[k]} → {b[k]}" for k in ("no_path","calls","onsets","user_onsets"))]
                   for a,b in zip(cohorts["gpu"],cohorts["gpu_r2"],strict=True)])]
    text.append(f'T04 的 TRACE no_path 从 {old_t04["no_path"]} 次变为 {new_t04["no_path"]} 次，'
                f'动作段以 no_path 结束的次数从 {old_t04["no_path_segments"]} 变为 {new_t04["no_path_segments"]}。'
                f'规划耗时为 {old_t04["plan"]:.2f} → {new_t04["plan"]:.2f} s。'
                'R2 的 489 个起点分布在 106 个控制步。两次接近杯沿的 contact 动作分别记录了 332 和 156 个，'
                '两次均以 segment_stall 结束。余下 1 个出现在随后的 transit 后撤。'
                '[动作事件](live_r2/t04/ep004/events.jsonl) · [碰撞明细](live_r2/t04/ep004/collision.json)')
    text.append(f'R2 六进程从启动到全部退出共 **{r2["launcher_elapsed_s"]:.2f} s**。'
                f'同一批各局策略墙钟 control_s 相加为 {r2["wall"]:.2f} s。'
                '进程用时包含初始化、预热和退出处理。[启动与退出时间](live_r2/launcher_elapsed.json)')
    text += ["R1 提示模型在净空紧张时给出角度备选。R2 提示开放桌面抓取和放置默认使用朝下的 downYaw，"
             "只有上方结构挡住垂直进入才使用 tilt。两轮 strict schema 相同。同一初态的两轮分别采样模型，"
             "下表统计实际输出的方向和推理开销。",
             table(["初态","配置","tilt","down","q=","调用","平均 reasoning tokens"],
                   [[r["key"],LABELS[m],*(r["orientations"][k] for k in ORIENTATIONS[:3]),
                     r["calls"],mean_text(r["reasoning"])] for t in ("t01/ep001","t04/ep004","t09/ep001")
                    for m in ("default_revised","gpu","gpu_r2") for r in cohorts[m] if r["key"]==t]), "## 逐局对照"]
    for group in zip(*cohorts.values(),strict=True):
        text += ["### "+group[0]["key"], section(group),
                 table(["配置","终止状态"], [[label,r["status"]] for label,r in zip(LABELS.values(),group)])]
    text += ["## 初态核验",
             "五组逐局核对固定场景初态、首个请求的 External/Wrist RGB 解码像素和五项碰撞阈值。像素 SHA-256 如下。",
             table(["初态","External RGB","Wrist RGB"], [[r["key"], *r["initial"]] for r in cohorts["gpu_r2"]]),
             "## 计分与运行记录",
             "每个初态、每种配置运行一次。模型为 gpt-6.2-astra，reasoning effort 为 high，service tier 为 default，"
             "上限为 600 s 和 50 次模型调用。两轮 GPU 均按表内初态顺序分配物理卡 0–5。",
             "严格成功按历史计分器的预算内原生目标判定，T04/T06 使用归档的策略期或保持末态达成口径。"
             "十步保持以主动结束并通过保持检查为准。Monitor 和 User Rule 无碰撞成功均要求严格成功且相应起点数为零。"
             "有碰撞局数统计至少有一个对应起点的回合，起点数为所有回合内经相应规则判定的事件数，含未成功回合。",
             "TRACE no_path 按 events.jsonl 中 result 为 no_path 的 trace_result 逐条计数。"
             "动作段列按 v3_segment_end.result.reason 等于 no_path 计数。一次动作段可发出多次 TRACE 请求。"
             "straight / trace 按 trace_request.mode 分组，solve_ms 和 certify_ms 来自完成的服务日志，"
             "solve_ms 包含 certify_ms。seed 时间来自 trace_seed.seconds。timing.plan 包含服务和种子耗时。"
             "timing.execute 仅累计 TRACE transit 执行。control_s 取 wall_s_policy，包含模型等待。",
             "平均可见 tokens 为服务端 output_tokens 减 reasoning_tokens，再按完整回执加权平均。"
             "全部模型调用均进入调用数，缺少 usage 的回执不进入 tokens 均值。"
             "方向按原始输出中每个 T/C 候选的显式、语法有效方向计数，含竖线分隔的备选和协议修复前的输出。"
             "每个备选须显式给出 T/C。测量字段的 q= 不计。JSON 列为原生协议显式 quaternion_wxyz 的数量。"]
    for mode, commit in (("gpu","6b1a5fe"),("gpu_r2","55fb2dd")):
        rows = cohorts[mode]
        n, graphs = certification(rows)
        manifests = "cohort_manifest.json" if mode == "gpu" else "cohort_manifest_r2.json"
        warm = ", ".join(f'{scorer.read(r["run"]/"planning_warmup.json")["seconds"]:.2f}' for r in rows)
        text.append(f'{LABELS[mode]} 运行提交为 `{commit}`，执行代码摘要为 `{rows[0]["build"]}`。'
                    f'{n} 条 exec_timed 记录均匹配到先前返回 certified 的同一请求。CUDA 图捕获 '
                    f'{graphs["graph_captures"]} 次、重放 {graphs["graph_replays"]} 次、回退到 eager 求解 '
                    f'{graphs["graph_fallbacks"]} 次。各局策略计时前的合成预热依次为 {warm} s。[运行清单]({manifests})')
    text += ["指定的 213 项回归全部通过，用时 26.44 s。全仓另收集到 469 项，首次运行 452 项通过、9 项失败、8 项初始化报错。"
             "改用数字 GPU 编号后，8 项初始化测试通过。另有 1 项 GCP 测试在独立进程中通过。"
             "剩余 8 项（2 项 GCP 断言、6 项 LRL 测试替身缺少 ucs_r1）也在改动前的 1ea1216 上复现。"
             "[指定回归](pytest_r2.log) · [全仓 pytest](pytest_full_r2.log) · [两版本复测](pytest_rechecks_r2.log)",
             "[离线验证](OFFLINE.md) · [逐局数据及汇总](paired_metrics.json) · "
             "[复算程序](score.py) · [R2 初帧核验](frame_parity_r2.json)"]
    return "\n\n".join(text) + "\n"


def main():
    cohorts, totals = read_runs()
    comparison = report(cohorts,totals)
    evidence = {m:[{k:v for k,v in r.items() if k != "run"} for r in rows] for m,rows in cohorts.items()}
    evidence["_totals"] = {}
    for mode,t in totals.items():
        stats = {k:v for k,v in t.items() if k not in ("visible","reasoning","seed","stream_ttft","request_ttft")}
        stats.update(usage_responses=len(t["visible"]), visible_tokens_per_response=mean(t["visible"]),
                     reasoning_tokens_per_response=mean(t["reasoning"]), seed_count=len(t["seed"]),
                     seed_sum_s=sum(t["seed"]), seed_mean_s=mean(t["seed"]) if t["seed"] else None,
                     seed_max_s=max(t["seed"],default=None))
        evidence["_totals"][mode] = stats
    (RUN/"paired_metrics.json").write_text(json.dumps(evidence,indent=2)+"\n")
    (RUN/"COMPARISON.md").write_text(comparison)


if __name__ == "__main__":
    main()
