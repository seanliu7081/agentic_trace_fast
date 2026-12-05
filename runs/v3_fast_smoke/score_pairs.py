"""Score six matched v3-monitor episode pairs. Run with --archive-only for the scorer equivalence check."""
from __future__ import annotations

import argparse
import bisect
from collections import defaultdict
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import subprocess
import sys

from PIL import Image

sys.dont_write_bytecode = True
RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
BASE = ROOT.parent / "agentic_trace"
ARCHIVE = BASE / "runs/v3_trace_p2_2_libero10_full_20261201T162500Z"
BENCH = Path("/workspace/Libero10-Collision/tasks")
CASES = (("t00", 4), ("t01", 1), ("t04", 4), ("t05", 0), ("t06", 1), ("t09", 1))
RULE_PATH = BASE / "runs/video_d2d469a5_placement_v2_t03_t06_20261123T034540Z/user_rule.py"

def digest(data):
    return hashlib.sha256(data).hexdigest()


assert digest(RULE_PATH.read_bytes()) == "5c3825c1809a573cde9159da63d3c199d3778c9a183786ceb95ad0327db4699c"
spec = importlib.util.spec_from_file_location("historical_user_rule", RULE_PATH)
user_rule = importlib.util.module_from_spec(spec)
spec.loader.exec_module(user_rule)

# Source: frozen score.py, SHA-256 bdb7bb3ed7254c31a666c389a7dc3812abff5e943e3a04bfb6cad875ab9e246d.
# Preserve its actor reconstruction and ambiguous contexts verbatim. v3 monitor displacement-only
# onsets carry owner pairs with no impact geometry or contact distance, handled as absent below.
EMPTY = (None,)


def read(path):
    return json.loads(path.read_text())


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def skill(segment):
    action = segment["candidates"][0]
    return action["gripper"] if action["skill"] == "set_gripper" else action["skill"]


def candidate_bodies(text, cfg, bodies):
    """Preserve ambiguity instead of silently assigning a generic cup or plate to instance 1."""
    if not text:
        return EMPTY
    raw = text.lower().strip()
    if raw in bodies:
        return (raw,)
    words = re.sub(r"[_-]", " ", raw)
    if re.search(r"\b(cup|mug)\b", words):
        mugs = {name for name in bodies if "mug" in name}
        if "yellow" in words:
            mugs = {name for name in mugs if "yellow" in name}
        elif "red" in words:
            mugs = {name for name in mugs if "red" in name}
        elif "porcelain" in words or "white" in words:
            mugs = {name for name in mugs if "porcelain" in name}
        if mugs:
            return tuple(sorted(mugs))
    if "plate" in words and "plate_2" in bodies:
        if "left" in words:
            return (cfg["dest_of"]["porcelain_mug_1"],)
        if "right" in words:
            return (cfg["dest_of"]["white_yellow_mug_1"],)
    if cfg["operated"] and any(re.search(r"\b" + w + r"\b", words) for w in ("door", "drawer", "panel", "handle")):
        return (cfg["operated"],)
    pattern = user_rule.pattern(words)
    if pattern == "table":
        return ("table",)
    return tuple(sorted(b for b in bodies if pattern and pattern in b)) or EMPTY


def reconstruct(events, telemetry, cfg, bodies):
    """Keep segment-entry intent and physical state changes on control-step time."""
    starts, ends = {}, {}
    for e in events:
        if e["event"] in ("v3_segment_start", "v3_segment_end"):
            key = e["queue"], e["index"]
            (starts if e["event"] == "v3_segment_start" else ends)[key] = e
    changes = defaultdict(list)
    for key, e in starts.items():
        end = ends.get(key)
        if end is None or end["step"] > e["step"]:
            changes[e["step"] + 1].append(("start", e))
            if end is not None:
                changes[end["step"]].append(("end", end))
    for e in events:
        if e["event"] in ("v3_attached", "v3_detached"):
            changes[e["step"]].append(("payload", e))
    samples = {t["step"]: t for t in telemetry}
    sample_steps = sorted(samples)
    steps = [0]
    states = []
    target = held = EMPTY
    grip_z = grip_gap = grasp_step = None
    lifted = False
    current_skill = close_entry = None
    candidate, plateaus, drops, evidence = EMPTY, [], [], []
    movables = set(cfg["dest_of"])

    def state():
        return (held, target, lifted)

    def release(k, reason, slip=False):
        nonlocal held, lifted, grip_z, grip_gap, grasp_step
        if held != EMPTY:
            evidence.append(dict(step=k, change=reason, held=held))
            if slip:
                drops.append((max(grasp_step, k-user_rule.DROP_WINDOW), k, held))
        held, lifted, grip_z, grip_gap, grasp_step = EMPTY, False, None, None, None

    def grasp(k, gap, z, reason):
        nonlocal held, lifted, grip_z, grip_gap, grasp_step
        if held == EMPTY and candidate != EMPTY and gap > 2:
            held, lifted, grip_z, grip_gap, grasp_step = candidate, False, z, gap, k
            evidence.append(dict(step=k, change=reason, held=held, gap_mm=gap, z_m=z))

    states.append(state())
    for k in sorted(set(samples) | set(changes)):
        for action, e in changes[k]:
            if action != "start":
                continue
            seg = e["segment"]
            current_skill = skill(seg)
            target = candidate_bodies(seg["object"], cfg, bodies)
            if current_skill == "close":
                close_entry = k - 1
                candidate = tuple(x if x in movables else None for x in target)
                candidate = tuple(dict.fromkeys(candidate))
                if target == EMPTY:
                    candidate = (None, *sorted(movables))
                    evidence.append(dict(step=k, change="close_target_unresolved", label=seg["object"]))
                plateaus = []
        for action, e in changes[k]:
            if action != "payload":
                continue
            if e["event"] == "v3_attached":
                names = candidate_bodies(e.get("object"), cfg, bodies)
                named = tuple(x for x in names if x in movables)
                if named and held != EMPTY and set(named) <= set(held):
                    held = named
                    evidence.append(dict(step=k, change="payload_identity", held=held))
                elif named and held == EMPTY and e.get("gap_mm", 0) > 2:
                    candidate = named
                    at = bisect.bisect_right(sample_steps, k)-1
                    z = samples[sample_steps[at]]["eef"][2] if at >= 0 else None
                    grasp(k, e["gap_mm"], z, "attached_after_stable_close")
            elif e.get("reason") in ("grip_lost", "gap_rise"):
                release(k, e["reason"], slip=True)
        t = samples.get(k)
        if t:
            gap, z = t["finger"]*1000, t["eef"][2]
            if held != EMPTY:
                if t["grip"] < 0 and gap > grip_gap + 1:
                    release(k, "measured_open")
                elif t["grip"] > 0 and gap <= 2:
                    release(k, "measured_gap_collapse", slip=True)
                elif t["grip"] > 0 and gap-grip_gap >= 6:
                    release(k, "measured_gap_rise", slip=True)
                elif not lifted and grip_z is not None and z > grip_z + .01:
                    lifted = True
                    evidence.append(dict(step=k, change="measured_lift", held=held, z_m=z))
                if held != EMPTY and t["grip"] > 0:
                    grip_gap = min(grip_gap, gap)
            if current_skill == "close" and t["grip"] > 0:
                plateaus.append(gap)
                window = plateaus[-3:]
                if k-close_entry >= 12 and len(window) == 3 and min(window) > 2 and max(window)-min(window) <= .6:
                    grasp(k, gap, z, "measured_close_plateau")
        for action, e in changes[k]:
            if action != "end":
                continue
            r = e["result"]
            gap = e.get("gap_mm", r.get("gap_mm"))
            reason = str(r.get("reason", "")).lower()
            command = skill(e["segment"])
            if command == "open" and r.get("ok"):
                release(k, "completed_open")
            elif command == "close" and e.get("gripper_command") == "close" and r.get("ok") and gap is not None:
                grasp(k, gap, e["robot_pose_wxyz"][2], "completed_close_gap")
            if (reason in {"slip", "grip_lost", "gap_rise", "gap_zero", "held_gap_collapse"}
                    or ("gap" in reason and any(s in reason for s in ("jump", "lost", "collapse", "zero", "change")))):
                release(k, reason, slip=True)
            current_skill = None
        if state() != states[-1]:
            steps.append(k)
            states.append(state())
    return steps, states, drops, evidence


def score_user(run, task, episode, events, collision):
    cfg = user_rule.TASK[task]
    names = set(episode["settled_object_poses"]) | set(cfg["dest_of"]) | set(cfg["dest_of"].values())
    if cfg["operated"]:
        names.add(cfg["operated"])
    steps, states, drops, evidence = reconstruct(events, records(run/"rec/telemetry.jsonl"), cfg, names)
    outcomes = []
    for o in collision["onset_events"]:
        p = o["physics_step"]
        k = 0 if o["phase"] == "initial" else p//25 if o["phase"] == "endpoint" else math.ceil(p/25)
        held, target, lifted = states[bisect.bisect_right(steps, k)-1]
        if any(first <= k <= last and held == obj for first, last, obj in drops):
            held = EMPTY
        geom = next((g for g in (o.get("geom1"), o.get("geom2")) if g and g.startswith(("robot0", "gripper0", "mount"))), None)
        possible = []
        for h in held:
            for g in target:
                context = dict(held=h, target=g, lifted=lifted, operated=g if g == cfg["operated"] else None)
                hit, reason = user_rule.classify(o["owners"], geom, context, cfg)
                possible.append(dict(counts=hit, rule=reason, **context))
        outcomes.append(dict(step=k, owners=o["owners"], geom=geom, physics_step=p, contexts=possible,
                             onset_mm=round(-1000*o["distance_m"], 3) if "distance_m" in o else None, counts=any(x["counts"] for x in possible),
                             sensitive=len({x["counts"] for x in possible}) > 1))
    return dict(user_free=not any(r["counts"] for r in outcomes),
                user_rule_sensitive_onsets=sum(r["sensitive"] for r in outcomes),
                grip_evidence=evidence, user_onsets=outcomes)


def audit_images(run, fast):
    """Verify labels, order, frame binding, raster, PNG integrity and image detail for each request."""
    expected = ["External upright RGB", "Wrist upright RGB"]
    if fast:
        expected = [f"{view} {kind}" for view in ("External", "Wrist")
                    for kind in ("upright RGB", "aligned depth & anchor-validity map")]
    initial = []
    requests = sorted((run / "model").glob("*.request.json"))
    for index, path in enumerate(requests):
        req = read(path)
        assert req["model"] == "gpt-6.2-astra" and req["reasoning"] == {"effort": "high"}, path
        parts = req["input"][-1]["content"]
        assert len(parts) == 1 + 2 * len(expected), path
        fields = json.loads(parts[0]["text"])
        frame = fields["frame_id"]
        for label, legend, image in zip(expected, parts[1::2], parts[2::2], strict=True):
            assert legend["type"] == "input_text" and re.match(rf"^{re.escape(label)}, frame {frame}(?: |,)", legend["text"]), (path, label)
            assert image["type"] == "input_image" and image["detail"] == "high", path
            with Image.open(run / "model" / image["file"]) as rgb:
                assert rgb.format == "PNG" and rgb.size == (512, 512) and rgb.mode == "RGB", path
                if index == 0 and "upright RGB" in label:
                    assert frame == 0, path
                    initial.append(digest(rgb.tobytes()))
                else:
                    rgb.verify()
    assert len(initial) == 2, run
    return initial, len(requests)


def score(run, task, ep, *, mode):
    is_fast = mode == "fast_final"
    key = f"{task}/ep{ep:03d}"
    s, a, c = (read(run / name) for name in ("summary.json", "args.json", "collision.json"))
    events = records(run / "events.jsonl")
    manifest_path = BENCH / task / "episodes" / f"ep{ep:03d}" / "episode.json"
    manifest = read(manifest_path)
    expected_args = {"task": task, "episode": ep, "model": "gpt-6.2-astra", "effort": "high", "max_calls": 50,
                     "cap_calls": 50, "max_wall": 600, "cap_control_s": 600, "motion": "trace",
                     "instruction": re.sub(r"\bput\b", "place", manifest["language"], flags=re.I),
                     "placement": "v3_fast" if is_fast else "v3_trace", "true_scene": False,
                     "stage_truth": False, "video": True, "no_render": True}
    for name, value in expected_args.items():
        assert a[name] == value, (run, name, value, a[name])
    if is_fast:
        assert set(s["fast_parts"]) == {"anchors", "backoff", "depth_vis"}, run
        assert s["build"] == "1707234a5f020c79", (run, s["build"])
    else:
        assert s["frozen_snapshot"] == "2262a4b5a668b040" and s["build"] == "581ed78daeb6111b", run
    historical = mode == "archive"
    assert c["metric_version"] == ("scene-contact-v1" if historical else "scene-contact-v3"), run
    assert s["scene_collision_free"] == c["scene_collision_free"] == (len(c["onset_events"]) == 0), run
    assert c["distinct_onset_events"] == len(c["onset_events"]), run
    assert s["model"]["name"] == expected_args["model"] and s["model"]["effort"] == "high", run
    for artifact, expected_hash in manifest["artifact_sha256"].items():
        assert digest((manifest_path.parent / artifact).read_bytes()) == expected_hash, artifact
    if task == "t06":
        assert manifest["layout"]["plate_right_region_ranges"] == [.02, .05, .26, .27], manifest_path
    user = score_user(run, task, manifest, events, c)
    capped = bool(s["cap"]["reached"] or s["wall_s_policy"] > 600 or s["model"]["calls"] > 50)
    raw = bool(s["success"])
    if not historical and task in {"t04", "t06"}:
        # The full-run archive replay scored these two tasks at policy steps or the final observation.
        first, end = s["first_libero_done_step"], s["sim_steps"] - s["settle_steps"]
        raw = (first is not None and first <= end) or bool(c["raw_goal_success"])
    strict = int(raw and not capped)
    settled = int(s["post_retreat_settled_goal"] and not capped)
    # The relaxation event is emitted per attempted candidate. Attach each event
    # to the active segment, whose id is only unique within the current queue.
    active = None
    relaxed_segments = set()
    closed_without_relaxation = set()
    for event in events:
        kind = event["event"]
        if kind == "v3_segment_start":
            active = (event["queue"], event["index"], event["segment"]["id"])
        elif kind == "v3_backoff_envelope_relaxed":
            assert active is not None and active[2] == event["segment_id"], (key, event)
            relaxed_segments.add(active)
        elif kind == "v3_segment_end":
            assert active == (event["queue"], event["index"], event["segment"]["id"]), (key, event)
            if event["result"].get("backoff_envelope_relaxed"):
                assert active in relaxed_segments, (key, active)
            elif active in relaxed_segments:
                closed_without_relaxation.add(active)
            active = None
    results = [e["result"] for e in events if e["event"] == "v3_segment_end"]
    answers = [e["answer"] for e in events if e["event"] == "v3_contract"]
    inline = [v for v in answers if v["status"] == "execute" and v["measurements"]]
    measure_results = [m for e in events if e["event"] == "v3_measure" for m in e["result"]["results"]]
    point_results = [m for m in measure_results if m["kind"] == "point"]
    initial, num_requests = audit_images(run, is_fast)
    assert num_requests == s["model"]["calls"], (run, num_requests, s["model"]["calls"])
    return dict(key=key, strict=strict, settled=settled, monitor=int(strict and c["scene_collision_free"]),
                user=int(strict and user["user_free"]), calls=s["model"]["calls"],
                measure=sum(v["status"] == "measure" for v in answers), inline=len(inline),
                items=sum(len(v["measurements"]) for v in inline),
                rejected=sum(r["reason"] == "target_exceeds_profile_envelope" for r in results),
                relaxed=sum(r.get("backoff_envelope_relaxed") is True for r in results),
                granted=len(relaxed_segments), granted_fallback=len(closed_without_relaxation),
                relaxed_attempts=sum(e["event"] == "v3_backoff_envelope_relaxed" for e in events),
                relaxed_arrived=sum(r.get("backoff_envelope_relaxed") is True and r["ok"] for r in results),
                unavailable=sum(m.get("status") != "ok" for m in point_results), points=len(point_results),
                adjusted=sum("pixel_adjusted_from" in m for m in point_results),
                anchor_stops=sum(r.get("reason") == "anchor_measurement_unavailable" for r in results),
                stale_stops=sum(r["reason"] == "anchor_measurement_unavailable" and r.get("unavailable_anchors")
                               and all(a["reason"] == "anchor_stale" for a in r["unavailable_anchors"])
                               for r in results),
                plan_s=float(s["timing"].get("plan", 0.)),
                zero_no_path=sum(r["reason"] == "no_path" and r.get("actions") == 0 for r in results),
                model_s=float(s["timing"].get("model", 0.)), control_s=s["wall_s_policy"], cap=int(capped),
                reason=s["cap"]["reached"] or s["status"], sim_steps=s["sim_steps"],
                req_count=num_requests, initial=initial, first_status=(answers[0]["status"] if answers else "无有效契约"), args=a, build=s["build"], archived=historical,
                user_info=user, monitor_onsets=c["distinct_onset_events"],
                counted=sum(o["counts"] for o in user["user_onsets"]),
                thresholds={k: c[k] for k in ("force_threshold_n", "displacement_threshold_m",
                    "rotation_threshold_deg", "container_displacement_limit_m", "container_tilt_limit_deg") if k in c})


def archive_rows():
    official = {(r["task"], r["episode"]): r for r in read(ARCHIVE / "results.json")["episodes"]}
    overrides = read(ARCHIVE / "t06_expanded_region_eval.json")
    rows = []
    for task, ep in CASES:
        row = score(ARCHIVE / "test" / task / f"ep{ep:03d}", task, ep, mode="archive")
        ref = official[task, ep]
        assert row["user_info"]["user_onsets"] == ref["user_onsets"], row["key"]
        assert row["user_info"]["user_free"] == ref["user_free"], row["key"]
        if task in {"t04", "t06"}:
            revised = next(x for x in overrides[f"{task}_episodes"] if x["episode"] == ep)
            assert ref["strict_success"] == bool(revised["new_strict_success"] and not row["cap"]), row["key"]
            assert ref["settled"] == bool(revised["new_settled"] and not row["cap"]), row["key"]
            row.update(strict=int(ref["strict_success"]), settled=int(ref["settled"]),
                       monitor=int(ref["cf_benchmark"]), user=int(ref["cf_user"]))
        else:
            assert (row["strict"], row["settled"], row["monitor"], row["user"]) == (
                ref["strict_success"], ref["settled"], ref["cf_benchmark"], ref["cf_user"]), row["key"]
        rows.append(row)
    return rows


def table(columns, rows):
    return ["| " + " | ".join(map(str, v)) + " |" for v in [columns, ["---"] * len(columns), *rows]]


def report(p22, fast, archive):
    ints = ("strict", "settled", "monitor", "user", "calls", "measure", "inline", "items", "rejected", "relaxed",
            "granted", "granted_fallback", "relaxed_attempts", "relaxed_arrived", "unavailable", "points", "adjusted", "anchor_stops", "stale_stops", "cap", "monitor_onsets", "counted")
    def total(rows):
        return {k: sum(r[k] for r in rows) for k in (*ints, "model_s", "control_s", "req_count")}
    a, b, old = map(total, (p22, fast, archive))
    pair = lambda x, y: f"{x} → {y}"
    def per_pair(x, y, fields):
        def fmt(k, v):
            return f"{v:.1f}" if k in {"model_s", "control_s"} else str(v)
        return [pair(fmt(k, x[k]), fmt(k, y[k])) for k in fields]

    args_ignored = {"out", "placement", "fast_parts", "gpu"}
    historical_matches = []
    for x, y, h in zip(p22, fast, archive, strict=True):
        left = {k: v for k, v in x["args"].items() if k not in args_ignored}
        right = {k: v for k, v in y["args"].items() if k not in args_ignored}
        assert left == right, (x["key"], left, right)
        assert x["initial"] == y["initial"], (x["key"], "first-frame-pair", x["initial"], y["initial"])
        assert x["thresholds"] == y["thresholds"] and len(x["thresholds"]) == 5, x["key"]
        historical_matches.append(x["initial"] == h["initial"])
    assert len({json.dumps(x["thresholds"], sort_keys=True) for x in [*p22, *fast]}) == 1
    assert len({x["build"] for x in fast}) == 1
    pairs = list(zip(p22, fast, strict=True))
    names = [x["key"] for x in p22]
    n = len(pairs)
    def fraction(x):
        return f"{x}/{n}（{100*x/n:.1f}%）"
    def gain(k):
        v = a[k] - b[k]
        return f"{abs(v):.1f} 秒（{100*abs(v)/a[k]:.1f}%）" if k.endswith("_s") else str(abs(v))
    def change(k):
        return ("减少 " if a[k] >= b[k] else "增加 ") + gain(k)
    won = [x["key"] for x, y in pairs if not x["strict"] and y["strict"]]
    lost = [x["key"] for x, y in pairs if x["strict"] and not y["strict"]]
    cap_list = lambda rows: "、".join(f'{x["key"]}（{x["reason"]}，{x["control_s"]:.1f}s）' for x in rows if x["cap"]) or "无"
    lines = ["# v3_fast 与冻结 P2.2 的同初态配对评测", "",
        f"两侧在当前 Libero10-Collision 上各实跑 {n} 局，均使用 `scene-contact-v3`。下表每格按「P2.2 → v3_fast」排列。"
        f"严格成功 {fraction(a['strict'])} → {fraction(b['strict'])}，十步保持 {fraction(a['settled'])} → {fraction(b['settled'])}。"
        f"六局合计模型调用{change('calls')} 次，模型等待{change('model_s')}，控制墙钟{change('control_s')}。", "",
        "## 成功与碰撞", ""]
    fields = ("strict", "settled", "monitor", "user", "monitor_onsets", "counted")
    lines += table(["同初态", "严格成功", "十步保持", "Monitor 无碰撞成功", "User Rule 无碰撞成功", "Monitor 起点数", "User Rule 计入起点数"],
        [[f"[`{k}`](fast_final/{k}/summary.json)", *per_pair(x,y,fields)] for k,(x,y) in zip(names,pairs)] +
        [["**合计**", *per_pair(a,b,fields)]])
    lines += ["", f"严格成功新增的初态为 {'、'.join(won) or '无'}，失去的初态为 {'、'.join(lost) or '无'}。"
        f"严格失败率 {fraction(n-a['strict'])} → {fraction(n-b['strict'])}。"
        "同一初态每种配置各运行一次，包含在线模型采样差异。这六局定向覆盖测点与近表面退让场景。", "",
        "## 请求、动作与墙钟", ""]
    fields = ("measure", "inline", "items", "rejected", "granted", "relaxed_arrived", "calls", "model_s", "control_s")
    lines += table(["同初态","首个有效契约","纯 measure 轮","内联测量轮","内联测量项","包络拒止段","退让宽限放行段","宽限后到位段","模型调用","模型等待 s","control_s"],
        [[f"[`{k}`](fast_final/{k}/events.jsonl)", pair(x["first_status"], y["first_status"]), *per_pair(x,y,fields)] for k,(x,y) in zip(names,pairs)] +
        [["**合计**", "—", *per_pair(a,b,fields)]])
    lines += ["", f"模型等待取 `summary.timing.model`，包括请求构建、传输等待、可能的重试和校验。"
        "`control_s` 取 `wall_s_policy`，含模型等待。两项均为各局的实际耗时，合计为六局之和。"
        "测量轮按通过校验的协议响应计数。包络拒止按 `v3_segment_end.result.reason` 计数；"
        f"宽限放行按实时事件 `v3_backoff_envelope_relaxed` 去重到 (queue, segment index)。"
        f"快版放行 {b['relaxed_attempts']} 次候选尝试，分布于 {b['granted']} 段。最终段结果带宽限标识的有 {b['relaxed']} 段，"
        f"其中 {b['relaxed_arrived']} 段到位。获宽限后最终返回其他候选的段数为 {b['granted_fallback']}，"
        f"获宽限而中断前未写入段末结果的有 {b['granted']-b['granted_fallback']-b['relaxed']} 段。", "",
        f"点测量不可用数 / 点测量总数为 {a['unavailable']}/{a['points']} → {b['unavailable']}/{b['points']}。"
        f"快版记录了 {b['adjusted']} 次像素调整与 {b['anchor_stops']} 次锚点不可用的零步队列中断。"
        f"其中 {b['stale_stops']} 次由先前动作使所需锚点失效触发。"
        "三个部件同时开启，单项收益尚未通过独立闭环消融估计。", "",
        f"P2.2 触发或超过硬预算的初态为 {cap_list(p22)}，v3_fast 为 {cap_list(fast)}。"
        "两侧同样保留预算失败并计入分母。", "",
        "## 配对与计分核验", "",
        f"- 冻结快照 `2262a4b5a668b040` 的运行代码摘要为 `{p22[0]['build']}`，快版为 `{fast[0]['build']}`。"
        "两侧逐局比较 args.json，GPU、输出路径、placement 与快版开关以外的参数相同。"
        "模型均为 `gpt-6.2-astra`，effort 为 `high`，调用预算 50，策略墙钟预算 600 秒。",
        f"- 六对初始状态读取同一任务 manifest 的 `initial_state.npy`，校验 manifest 中的文件 SHA-256。"
        f"第 0 帧 External/Wrist 两幅 RGB 解码后逐像素相同的配对为 {n}/{n}。"
        f"历史档与本次 P2.2 首帧双图同时相符 {sum(historical_matches)}/{n}。",
        f"- 检查了 P2.2 的 {a['req_count']} 个双图请求和 v3_fast 的 {b['req_count']} 个四图请求。"
        "快版每次依次附 External RGB、External 对齐深度有效图、Wrist RGB、Wrist 对齐深度有效图，"
        f"均为高细节 512×512 PNG。[实际模型输入](fast_final/{names[0]}/model/)",
        "- 两侧按原生 LIBERO 目标及相同预算判定严格成功。T04、T06 使用 5 cm 盘心半径（含接触及高度条件），"
        "T06 盘右区为 [0.02, 0.05, 0.26, 0.27]。沿用这两项任务的正式校准分，"
        "其严格成功取策略期首次达成或十步末态达成。十步保持取显式 finish 后十个保持步的末态目标。",
        f"- Monitor 无碰撞成功要求严格成功且整局 Monitor 起点数为零。两侧监控版本与五项阈值一致，"
        f"实测配置为 `{json.dumps(p22[0]['thresholds'], sort_keys=True)}`。",
        "- User Rule 无碰撞成功要求严格成功且 Monitor 返回的全部起点经冻结 User Rule 分类后计入数为零。"
        "按控制步、夹爪/载荷记录重建持有物、目标与操作夹具；多种可能关联中有任一计入即计入。"
        "v3 位移型起点沿用其 owner pair，无几何名的事件按未知机器人部件处理。", "",
        "## 历史 P2.2 参考", "",
        "下表来自历史 `scene-contact-v1` 全量档。T04 与 T06 取该档发布的校准后成绩。"
        f"利用同一 User Rule 逐项重算全部 {old['monitor_onsets']:,} 个历史起点，"
        "与官方 results.json 的计入标志、原因、模糊上下文、参与者、步号、深度及顺序逐条相符。"
        f"[历史档案]({ARCHIVE}/COMPARISON.md)", ""]
    oldfields = ("strict","settled","monitor","user","measure","rejected","calls","model_s","control_s")
    lines += table(["同初态","严格","十步","Monitor 成功","User Rule 成功","纯测量轮","拒止段","调用","模型等待 s","control_s"],
        [[x.get("key","**合计**"), *[f"{x[k]:.1f}" if k.endswith("_s") else x[k] for k in oldfields]] for x in [*archive,old]])
    relaxed_evidence = []
    for k in names:
        events = records(RUN / "fast_final" / k / "events.jsonl")
        for e in events:
            result = e.get("result", {})
            if e["event"] == "v3_segment_end" and result.get("backoff_envelope_relaxed"):
                relaxed_evidence.append(f"{k} 第 {e['queue']} 轮走了 {result['actions']} 个控制步，"
                                        f"返回 `{result['reason']}`")
    if relaxed_evidence:
        lines.extend(["", "正式运行的宽限段保留了接触护栏。" + "。".join(relaxed_evidence) + "。"])
    rows = {x["key"]: (x, y) for x, y in pairs}
    t00, t01 = rows["t00/ep004"], rows["t01/ep001"]
    lines.extend(["", "## 逐局耗时差异", "",
        f"T01 的模型调用为 {t01[0]['calls']} → {t01[1]['calls']} 次，策略墙钟为 "
        f"{t01[0]['control_s']:.1f} → {t01[1]['control_s']:.1f} 秒。",
        "",
        f"T00 的零步 `no_path` 为 {t00[0]['zero_no_path']} → {t00[1]['zero_no_path']} 次，"
        f"模型等待为 {t00[0]['model_s']:.1f} → {t00[1]['model_s']:.1f} 秒，"
        f"TRACE 规划为 {t00[0]['plan_s']:.1f} → {t00[1]['plan_s']:.1f} 秒。"
        "[P2.2 事件](p22/t00/ep004/events.jsonl) · [快版事件](fast_final/t00/ep004/events.jsonl)"])
    lines.extend(["", "## 实现与离线验证", "",
        "基准提交为 `b58cc13`，正式快版代码提交为 `53a8c2b`。离线验证通过 56 项快版测试及 54 项既有 TRACE 回归。"
        "快版测试覆盖 8 种开关组合、同帧测点与偏移、机器人轮廓处的同面回退、不可用锚点的零步回交、抓放失效和跨轮复用。"
        "复现归档几何时，旧执行器在 0 步拒止实际跨度 8.13 cm、9.79 cm 的两个接触目标，快版进入同一接触控制器。"
        "名义跨度 9.5 cm 的对照仍被拒止。[回归用例](../../tests/test_v3_fast.py)", "",
        "正式快版六局均在修正后重跑。`test/` 保存修正前冒烟，`fast_final/` 保存正式结果。"
        "两组正式运行使用同一版 Libero10-Collision（`fe6a56b`），使用物理 GPU 0–7，单卡同时最多一局。"
        "复核表格可在新仓库运行 `.venv/bin/python -B runs/v3_fast_smoke/score_pairs.py`。"])
    git = lambda command: subprocess.check_output(["git","--no-optional-locks","-C",str(BASE),*command],text=True)
    assert git(["status","--porcelain"]) == "" and git(["diff"]) == "", "original worktree changed"
    lines += ["", "## 原仓库核验", "",
              "开始和结束核验时，两条命令均以退出码 0 结束，标准输出均为空。", "",
              "```console", "$ git -C /workspace/agentic_trace status --porcelain",
              "$ git -C /workspace/agentic_trace diff", "$", "```"]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-only", action="store_true")
    args = parser.parse_args()
    archive = archive_rows()
    print(f"Archived User Rule: {sum(x['monitor_onsets'] for x in archive)} onsets matched exactly.")
    if args.archive_only:
        return
    p22, fast = ([score(RUN / mode / t / f"ep{i:03d}", t, i, mode=mode) for t, i in CASES]
                 for mode in ("p22", "fast_final"))
    doc = report(p22, fast, archive)
    (RUN / "COMPARISON.md").write_text(doc)
    print(RUN / "COMPARISON.md")


if __name__ == "__main__":
    main()
