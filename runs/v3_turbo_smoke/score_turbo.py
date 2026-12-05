"""Rebuild the six-state turbo report from episode evidence (project venv, python -B)."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import statistics
import subprocess
import sys

sys.dont_write_bytecode = True
RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
PRIOR = RUN.parent / "v3_fast_smoke"
spec = importlib.util.spec_from_file_location("matched_scorer", PRIOR / "score_pairs.py")
matched = importlib.util.module_from_spec(spec)
spec.loader.exec_module(matched)
CASES = matched.CASES
read = matched.read
records = matched.records
table = matched.table
LABEL = {"p22":"P2.2", "fast_final":"v3_fast", "default":"turbo default 初版", "default_revised":"turbo default 修订版", "fast":"turbo fast"}
DEFAULT_PARTS = {"dsl","anchors","local_grasp","dedup_ends","seed_cap","no_trace_io","gpu_esdf","contact_fast","fast_grip"}
THRESHOLDS = ("force_threshold_n", "displacement_threshold_m", "rotation_threshold_deg",
              "container_displacement_limit_m", "container_tilt_limit_deg")


def request_stats(run, summary, mode):
    completed = partial = errors = blocked = 0
    visible, reasoning, stream_ttft, request_ttft = [], [], [], []
    actual_tiers, sent_tiers = Counter(), Counter()
    protocol_digests=set()
    requests = sorted((run / "model").glob("*.request.json"))
    for request in requests:
        q = read(request)
        assert q["text"]["format"]["strict"] is True, request
        encoded=json.dumps([q["instructions"],q["text"]["format"]],sort_keys=True).encode()
        protocol_digests.add(sha256(encoded).hexdigest())
        properties = q["text"]["format"]["schema"]["properties"]
        if mode in {"default","default_revised","fast","gpu"}:
            assert set(properties) == {"s","why","meas","ops","boxes"}, request
            assert all(token not in q["instructions"] for token in ("440,137", "378,228", "obj=soup")), request
        assert q["reasoning"]["effort"] == "high" and q["model"] == "gpt-6.2-astra", request
        sent_tiers[q["service_tier"]] += 1
        path = request.with_name(request.name.removesuffix(".request.json")+".response.json")
        if not path.exists():
            partial += 1
            continue
        r = read(path)
        rec = r["record"]
        if rec["status"] != "ok":
            errors += 1
            continue
        assert r["model"] == "gpt-6.2-astra", path
        answer = r["output"]
        blocked += answer.get("s", answer.get("status")) in {"block","blocked"}
        usage = r["usage"]
        detail = usage["output_tokens_details"]["reasoning_tokens"]
        vis = usage["output_tokens"] - detail
        assert detail >= 0 and vis >= 0, path
        assert rec.get("output_tokens") == usage["output_tokens"] and rec.get("reasoning_tokens") == detail, path
        completed += 1
        visible.append(vis)
        reasoning.append(detail)
        if rec.get("first_text_s") is not None:
            stream_ttft.append(rec["first_text_s"])
        if rec.get("request_ttft_s") is not None:
            request_ttft.append(rec["request_ttft_s"])
        if mode in {"default","default_revised","fast","gpu"}:
            assert rec["requested_service_tier"] == ("fast" if mode=="fast" else "default") and rec["sent_service_tier"] == q["service_tier"], path
            actual_tiers[rec["effective_service_tier"]] += 1
    calls = summary["model"]["calls"]
    assert completed == summary["model"]["ok"] and completed + partial + errors == len(requests) <= calls, run
    assert sum(visible) + sum(reasoning) == summary["model"]["output_tokens"], run
    assert sum(reasoning) == summary["model"]["reasoning_tokens"], run
    if mode != "fast":
        assert set(sent_tiers) == {"default"}, (run, sent_tiers)
    assert len(protocol_digests)==1, run
    return dict(protocol_digest=protocol_digests.pop(), calls=calls, ok=completed, errors=errors, partial=partial+calls-len(requests), blocks=blocked,
                visible=visible, reasoning=reasoning, stream_ttft=stream_ttft, request_ttft=request_ttft,
                actual_tiers=actual_tiers, sent_tiers=sent_tiers)


def score(mode, task, ep, *, run=None):
    key = f"{task}/ep{ep:03d}"
    base = PRIOR if mode in {"p22","fast_final"} else RUN
    if run is None:
        run = RUN.parent/"v3_turbo_gpu_smoke"/"live"/key if mode == "gpu" else base/mode/key
    args, s, c = [read(run/name) for name in ("args.json","summary.json","collision.json")]
    events = records(run/"events.jsonl")
    manifest_path = matched.BENCH/task/f"episodes/ep{ep:03d}"/"episode.json"
    manifest = read(manifest_path)
    for filename, digest in manifest["artifact_sha256"].items():
        assert sha256((manifest_path.parent/filename).read_bytes()).hexdigest() == digest, manifest_path
    if task == "t06":
        assert manifest["layout"]["plate_right_region_ranges"] == [.02,.05,.26,.27]
    expected = dict(task=task, episode=ep, model="gpt-6.2-astra", effort="high", max_calls=50, cap_calls=50,
                    max_wall=600, cap_control_s=600, motion="trace", true_scene=False, stage_truth=False,
                    video=True, no_render=True, no_verify=False)
    assert all(args.get(k) == v for k,v in expected.items()), run
    assert s["cap"]["calls"] == 50 and s["cap"]["control_s"] == 600
    assert args["placement"] == s["placement"] == {"p22":"v3_trace","fast_final":"v3_fast","gpu":"v3_turbo_gpu"}.get(mode,"v3_turbo")
    if mode == "p22":
        assert s["frozen_snapshot"] == "2262a4b5a668b040" and s["build"] == "581ed78daeb6111b"
    elif mode == "fast_final":
        assert set(s["fast_parts"]) == {"anchors","depth_vis","backoff"}
    else:
        expected_parts = DEFAULT_PARTS | {"gpu_trace", "tilt_dsl"} if mode == "gpu" else DEFAULT_PARTS
        assert args["service_tier"] == ("fast" if mode=="fast" else "default") and set(s["turbo_parts"]) == expected_parts, run
        assert not args["trace_dump_snapshots"] and not list((run/"trace").glob("req_*.pkl")), run
        assert not list((run/"trace").rglob("*.npz")), run
    assert c["metric_version"] == "scene-contact-v3" and len(c["onset_events"]) == c["distinct_onset_events"], run
    assert c["scene_collision_free"] == s["scene_collision_free"] == (len(c["onset_events"]) == 0), run
    user = matched.score_user(run,task,manifest,events,c)
    # Preserve the archived >600 condition including recorded tenths and hard stops at exactly 600.0.
    capped = bool(s["cap"]["reached"] or s["wall_s_policy"] > 600 or s["model"]["calls"] > 50)
    raw = s["success"]
    if task in ("t04","t06"):
        first = s["first_libero_done_step"]
        raw = (first is not None and first <= s["sim_steps"]-s["settle_steps"]) or c["raw_goal_success"]
    strict = bool(raw and not capped)
    settled = bool(s["post_retreat_settled_goal"] and not capped)
    monitor, usr = bool(strict and c["scene_collision_free"]), bool(strict and user["user_free"])
    first_images, n_req = matched.audit_images(run, mode=="fast_final")
    counts = request_stats(run,s,mode)
    assert n_req <= counts["calls"]
    if mode in {"p22","fast_final"}:
        previous = matched.score(run, task, ep, mode=mode)
        assert (strict,settled,monitor,usr) == tuple(previous[k] for k in ("strict","settled","monitor","user")), run
    seed = [e["seconds"] for e in events if e["event"]=="trace_seed"]
    solves = [e for e in events if e["event"]=="trace_result"]
    trace_modes, return_stages = {}, {}
    for e in events:
        if e["event"]=="trace_request":
            trace_modes.setdefault(e["mode"], Counter())["starts"] += 1
    log=run/"trace/trace.jsonl"
    for item in records(log) if log.is_file() else []:
        stats=item["response"]["stats"]
        final_stage=return_stages.setdefault(stats["stage"],Counter())
        final_stage["requests"]+=1
        final_stage["solve_s"]+=stats["solve_ms"]/1000.
        mode_stats=trace_modes[item["request"]["mode"]]
        mode_stats["completed"] += 1
        mode_stats["solve_s"] += stats["solve_ms"]/1000.
        mode_stats["cert_s"] += stats["certify_ms"]/1000.
        mode_stats["certified"] += item["response"]["result"]=="certified"
        assert 0 <= stats["certify_ms"] <= stats["solve_ms"]+1e-3, run
    actions = Counter()
    for e in events:
        if e["event"] == "v3_segment_end":
            candidate = e["segment"]["candidates"][e["result"].get("candidate",0)]
            if candidate["skill"] == "set_gripper":
                actions["grip"] += e["result"]["actions"]
            elif candidate["profile"] == "contact" and candidate["skill"] != "wait":
                actions["contact"] += e["result"]["actions"]
    contracts = [e["answer"] for e in events if e["event"] == "v3_contract"]
    timing = s["timing"]
    return dict(mode=mode,key=key,run=run,build=s["build"],args=args,initial=first_images,state_hash=manifest["artifact_sha256"]["initial_state.npy"],
                thresholds={k:c[k] for k in THRESHOLDS},strict=int(strict),settled=int(settled),monitor=int(monitor),
                user=int(usr),onsets=c["distinct_onset_events"],user_onsets=sum(o["counts"] for o in user["user_onsets"]),
                ambiguous=user["user_rule_sensitive_onsets"],
                status=s["status"],last_why=contracts[-1]["why"] if contracts else "",cap=int(capped),
                hard_stop=s["cap"]["reached"],at_s=s["cap"]["at_s"],first_goal=s["first_libero_done_step"],hold_steps=s["settle_steps"],repairs=sum(e["event"]=="v3_protocol_repair" for e in events),
                trace_modes=trace_modes,return_stages=return_stages,seed=seed,solves=len(solves),service_wall=sum(e["wall_ms"] for e in solves)/1000.,
                no_path=sum(e["result"]=="no_path" for e in solves),contact=actions["contact"],grip=actions["grip"],steps=s["sim_steps"],physics=c["physics_steps"],sim=s["sim_time_s"],
                model=timing.get("model",0.),plan=timing.get("plan",0.),execute=timing.get("execute",0.),wall=s["wall_s_policy"],
                **counts)


def total(rows):
    sums = ("strict","settled","monitor","user","calls","ok","errors","partial","blocks","repairs","steps",
            "contact","grip","physics","sim","model","plan","execute","wall","cap","onsets","user_onsets","ambiguous",
            "solves","service_wall","no_path")
    sequences = ("visible","reasoning","stream_ttft","request_ttft","seed")
    r = {k:sum(row[k] for row in rows) for k in sums}
    r.update({k:[v for row in rows for v in row[k]] for k in sequences})
    for k in ("actual_tiers","sent_tiers"):
        r[k] = sum((row[k] for row in rows), Counter())
    for name in ("trace_modes","return_stages"):
        r[name]={}
        for row in rows:
            for key,stats in row[name].items():
                r[name].setdefault(key,Counter()).update(stats)
    return r


def average(values):
    return statistics.mean(values) if values else None


def fmt(number, digits=1):
    return "—" if number is None else f"{number:.{digits}f}"


def ratio(a,b):
    return f"{a/b:.2f}×" if b else "—"


def percentage(old, new):
    return (100*(old-new)/old) if old else None


def outcome_change(gained, lost):
    if gained and lost:
        return f"新增严格成功 {'、'.join(gained)}，{'、'.join(lost)} 从成功转为失败。"
    if gained:
        return f"新增严格成功 {'、'.join(gained)}，其余初态的严格成败相同。"
    if lost:
        return f"只有 {'、'.join(lost)} 从严格成功转为失败。"
    return "全部初态的严格成败相同。"


def cohorts(modes):
    all_rows = {m:[score(m,t,i) for t,i in CASES] for m in modes}
    for group in zip(*all_rows.values(),strict=True):
        ref = group[0]
        skip = {"out","gpu","placement","fast_parts","turbo_parts","service_tier","trace_dump_snapshots"}
        settings = {k:v for k,v in ref["args"].items() if k not in skip}
        for row in group:
            assert row["key"] == ref["key"] and row["initial"] == ref["initial"], (row["run"],"first RGB")
            assert row["thresholds"] == ref["thresholds"] and row["state_hash"] == ref["state_hash"], row["run"]
            assert {k:v for k,v in row["args"].items() if k not in skip} == settings, (row["run"],"settings")
    excluded=RUN/"dev_with_coordinate_examples"
    if "default" in modes and excluded.is_dir():
        assert len([p for p in excluded.glob("t*/ep*") if p.is_dir()])==len(CASES)
        assert not list(excluded.glob("t*/ep*/summary.json"))
    if "default" in modes and (RUN/"cohort_manifest.json").is_file():
        manifest=read(RUN/"cohort_manifest.json")
        assert all(r["build"]==manifest["build"] for r in all_rows["default"])
        if "default_revised" in modes:
            assert all(r["build"]==manifest["default_revised"]["build"] for r in all_rows["default_revised"])
            assert all(a["protocol_digest"]==b["protocol_digest"] for a,b in
                       zip(all_rows["default"],all_rows["default_revised"],strict=True))
    for rows in all_rows.values():
        assert len({r["build"] for r in rows})==1, "mixed episode code digests"
        if rows[0]["mode"] in ("default","default_revised","gpu"):
            assert sorted(r["args"]["gpu"] for r in rows)==list(range(6)), "turbo physical GPU assignment"
        assert len({tuple(r["thresholds"].values()) for r in rows})==1, "mixed monitor thresholds"
    return all_rows


def cell(r, field):
    if field in ("visible","reasoning","stream_ttft","request_ttft"):
        return fmt(average(r[field]),2 if "ttft" in field else 1)
    if field in ("model","plan","execute","sim","wall"):
        return fmt(r[field])
    return str(r[field])


def report(data, tier_probe):
    modes = list(data)
    g = {k:total(v) for k,v in data.items()}
    a,b,d = g["p22"],g["fast_final"],g["default"]
    av = {k:average(g[k]["visible"]) for k in modes}
    pct = percentage(av["fast_final"],av["default"])
    def row_metric(title,field):
        return [title, *[cell(g[m],field) for m in modes]]
    lines=["# v3_turbo 六局同初态评测", "",
        f"相同服务档位下，v3_turbo 初版的严格成功为 **{d['strict']}/6**，十步保持为 **{d['settled']}/6**。"
        f"P2.2 和 v3_fast 的严格成功分别为 {a['strict']}/6、{b['strict']}/6。"
        f"单轮平均可见输出为 {av['fast_final']:.1f} → {av['default']:.1f} tokens（v3_fast → turbo）"
        f"，相对 v3_fast 的降幅为 {pct:.1f}%（65% 目标{'达成' if pct>=65 else '未达成'}），"
        f"相对 P2.2 的降幅为 {percentage(av['p22'],av['default']):.1f}%。"
        f"六局合计规划 {d['plan']:.1f} 秒，20 秒目标{'达成' if d['plan']<20 else '未达成'}。"
        f"策略墙钟 {d['wall']:.1f} 秒，相对 P2.2 为 {ratio(a['wall'],d['wall'])}，相对 v3_fast 为 {ratio(b['wall'],d['wall'])}。", "",
        "## 六局汇总", ""]
    if "default_revised" in g:
        v=g["default_revised"]
        vis=average(v["visible"])
        by_task={row["key"]:row for row in data["default_revised"]}
        microwave,book=by_task["t09/ep001"],by_task["t05/ep000"]
        lines[2:2]=[f"修订版在相同六个初态和 default 档位上独立运行。严格成功 {v['strict']}/6，"
            f"十步保持 {v['settled']}/6，Monitor / User Rule 无碰撞成功 {v['monitor']}/6、{v['user']}/6。"
            f"平均可见输出 {vis:.1f} tokens（对 v3_fast 减少 {percentage(av['fast_final'],vis):.1f}%），"
            f"规划 {v['plan']:.1f} 秒（20 秒目标{'达成' if v['plan']<20 else '未达成'}），控制墙钟 {v['wall']:.1f} 秒。"
            f"对 P2.2 / v3_fast 的墙钟加速比为 {ratio(a['wall'],v['wall'])} / {ratio(b['wall'],v['wall'])}。", "",
            f"T09/ep001 在 {microwave['calls']} 轮、{microwave['wall']:.1f} 秒后完成并保持目标，"
            f"Monitor 记录 {microwave['onsets']} 个碰撞起点。T05/ep000 另有 {book['onsets']} 个，"
            f"六局合计 {v['onsets']} 个。其余四局同时满足严格成功与 Monitor 无碰撞。",""]
    metrics = [("严格成功（局）","strict"),("十步保持（局）","settled"),("Monitor 无碰撞成功（局）","monitor"),
        ("User Rule 无碰撞成功（局）","user"),("触发 / 超出预算（局）","cap"),("Monitor 起点总数","onsets"),
        ("User Rule 计入起点","user_onsets"),("因指代歧义影响 User Rule 的起点","ambiguous"),("模型调用","calls"),("完整返回","ok"),("无完整回执","partial"),
        ("错误回执","errors"),("协议修复次数","repairs"),("模型响应 block/blocked 次数","blocks"),
        ("平均可见输出 tokens / 完整响应","visible"),("平均推理 tokens / 完整响应","reasoning"),
        ("平均首个可见增量秒数（已收 HTTP 头）","stream_ttft"),("平均端到端首个可见增量秒数（含 HTTP 头前耗时）","request_ttft"),
        ("模型等待 timing.model（秒）","model"),("规划 timing.plan（秒）","plan"),("TRACE transit 执行 timing.execute（秒）","execute"),
        ("20 Hz 控制步","steps"),("500 Hz 物理子步（监控器）","physics"),("已结束的 contact 运动控制步","contact"),("已结束的夹爪控制步","grip"),
        ("仿真时间（秒）","sim"),("策略墙钟 control_s（秒）","wall")]
    lines+=table(["指标",*[LABEL[k] for k in modes]], [row_metric(x,y) for x,y in metrics] +
        [["相对 P2.2 墙钟加速比",*[ratio(a["wall"],g[k]["wall"]) for k in modes]],
         ["相对 v3_fast 墙钟加速比",*[ratio(b["wall"],g[k]["wall"]) for k in modes]]])
    lines+=["", "## 逐局结果", "",
        "下列表格每格按 "+" / ".join(LABEL[m] for m in modes)+" 排列。每个初态每种配置运行一次。", ""]
    def episode_table(headers, fields):
        rows = []
        for group in zip(*data.values(),strict=True):
            key=group[0]["key"]
            evidence = f"[`{key}`](default/{key}/summary.json)"
            if "default_revised" in modes:
                evidence += f" · [修订](default_revised/{key}/summary.json)"
            rows.append([evidence]+
                        [" / ".join(cell(r,k) for r in group) for k in fields])
        return table(["同初态",*headers],rows)
    lines+=episode_table(["严格","十步","Monitor 成功","User Rule 成功","终止状态","模型调用","完整返回","未完成/无回执"],
                         ["strict","settled","monitor","user","status","calls","ok","partial"])
    lines+=["",*episode_table(["平均可见 tokens","平均推理 tokens","平均首增量 s（收头后）","平均首增量 s（整请求）","模型等待 s"],
                              ["visible","reasoning","stream_ttft","request_ttft","model"])]
    lines+=["",*episode_table(["规划 s","TRACE transit 执行 s","20 Hz 控制步","仿真 s","control_s"],
                              ["plan","execute","steps","sim","wall"])]
    per_case_speed=[]
    for group in zip(*data.values(),strict=True):
        baseline,fast_ref=group[:2]
        per_case_speed.append([baseline["key"],*[f"{ratio(baseline['wall'],r['wall'])} / {ratio(fast_ref['wall'],r['wall'])}" for r in group[2:]]])
    lines+=["",*table(["同初态",*[f"{LABEL[m]} 加速比（对 P2.2 / 对 v3_fast）" for m in modes[2:]]],per_case_speed)]
    if all(a0["strict"]==b0["strict"] for a0,b0 in zip(data["p22"],data["fast_final"],strict=True)):
        lines+=["","P2.2 与 v3_fast 在这六个初态上的严格成功标记逐局相同。"]
    for m in modes[2:]:
        wins, losses = [], []
        for previous, current in zip(data["fast_final"],data[m],strict=True):
            if previous["strict"] != current["strict"]:
                (wins if current["strict"] else losses).append(current["key"])
        lines+=["",f"{LABEL[m]} 与 v3_fast 逐局配对，"+outcome_change(wins,losses)]
        both=[(r,q) for r,q in zip(data["fast_final"],data[m],strict=True) if r["strict"] and q["strict"]]
        if both:
            old_seconds=sum(r["wall"] for r,q in both)
            new_seconds=sum(q["wall"] for r,q in both)
            lines+=["",f"均严格成功的 {len(both)} 局中，v3_fast / {LABEL[m]} 合计策略墙钟为 "
                f"{old_seconds:.1f} / {new_seconds:.1f} 秒（{ratio(old_seconds,new_seconds)}）。"]
    if "default_revised" in modes:
        first=data["default"]
        revised=data["default_revised"]
        gained=[v["key"] for u,v in zip(first,revised) if not u["strict"] and v["strict"]]
        lost=[v["key"] for u,v in zip(first,revised) if u["strict"] and not v["strict"]]
        lines+=["","两组 turbo 直接配对，修订版相对初版"+outcome_change(gained,lost)]
    t09=[next(row for row in data[m] if row["key"]=="t09/ep001") for m in modes]
    lines+=["","T09/ep001 的预算判读如下。控制时间硬停标志直接触发原归档的预算失败条件，"
        "包括 control_s 恰好显示 600.0 秒的情形。",""]
    lines+=table(["配置","终止状态","硬停原因","硬停时刻 s","control_s","调用 / 50","首次原生目标步","执行保持步"],
        [[LABEL[m],r["status"],r["hard_stop"] or "无",fmt(r["at_s"]),fmt(r["wall"]),f"{r['calls']} / 50",
          r["first_goal"] if r["first_goal"] is not None else "无",r["hold_steps"]] for m,r in zip(modes,t09)])
    for m in modes[2:]:
        for row in data[m]:
            if row["status"] == "finished" and not row["strict"] and not row["cap"]:
                quoted=" ".join(row["last_why"].split())
                lines+=["",f"{LABEL[m]} 的 {row['key']} 在 {row['wall']:.1f} 秒主动结束，预算内原生目标未获确认。"
                    f"模型末轮判断为“{quoted}”。[事件]({m}/{row['key']}/events.jsonl)"]
    lines+=["","## 规划与执行","",
        "seed 的用时从每次 `trace_seed.seconds` 读取。下表分别展示两局原规划耗时较长的初态。",""]
    seed_rows=[]
    for m,rows in data.items():
        for r in rows:
            if r["key"] not in ("t00/ep004","t04/ep004"):continue
            seed_rows.append([r["key"], LABEL[m],fmt(r["plan"]),r["solves"],fmt(r["service_wall"]),len(r["seed"]),fmt(sum(r["seed"])),
                              fmt(max(r["seed"],default=None),3),sum(t>1.3 for t in r["seed"])])
    lines+=table(["初态","配置","timing.plan s","TRACE 求解次数","TRACE 求解墙钟 s","seed 调用","seed 合计 s","最慢单次 s","超过 1.3 s 次数"],seed_rows)
    lines+=["", "按 TRACE 请求模式累计的六局用时如下。", ""]
    solve_rows=[]
    for m in modes:
        all_stats=Counter()
        for name, stats in sorted(g[m]["trace_modes"].items()):
            all_stats.update(stats)
            solve_rows.append([LABEL[m],name,stats["starts"],stats["completed"],stats["certified"],
                               fmt(stats["solve_s"]),fmt(stats["cert_s"])])
        solve_rows.append([LABEL[m],"合计",all_stats["starts"],all_stats["completed"],all_stats["certified"],
                           fmt(all_stats["solve_s"]),fmt(all_stats["cert_s"])])
    lines+=table(["配置","TRACE 模式","请求","完整求解记录","certified 结果","累计 solve_ms（转为秒）",
                  "其中 certify_ms（秒）"],solve_rows)
    stage_columns=sorted(set().union(*(r["return_stages"] for r in g.values())))
    lines+=["","TRACE 的 `mode` 是请求类型。`stage` 是返回阶段，按阶段分组的时间包含该请求在返回前执行的全部步骤。"
        "下表每格为完整请求数 / 该组累计 solve_ms 换算的秒数。",""]
    lines+=table(["配置", *stage_columns], [[LABEL[m], *[
        f"{g[m]['return_stages'].get(st,{}).get('requests',0)} / {g[m]['return_stages'].get(st,{}).get('solve_s',0):.1f}"
        for st in stage_columns]] for m in modes])
    if "default_revised" in g:
        v=g["default_revised"]
        straight=v["trace_modes"].get("straight",Counter())
        lines+=["",f"在修订版实际请求序列上，仅 {straight['completed']} 次 straight 求解的内部用时就累计 "
            f"{straight['solve_s']:.3f} 秒，已高于全部六局规划 20 秒的目标。"]
        lines+=["",f"修订版同初态六局规划相对初版为 {d['plan']:.1f} → {v['plan']:.1f} 秒。"
            f"完成 {v['solves']} 次 TRACE 服务调用，外部测得累计 {v['service_wall']:.1f} 秒。"
            f"{len(v['seed'])} 次 seed 合计 {sum(v['seed']):.1f} 秒，最慢 {fmt(max(v['seed'], default=None),3)} 秒。"
            f"相对 20 秒上限{'超出' if v['plan']>20 else '低于'} {abs(v['plan']-20):.1f} 秒。"]
    gap=d["plan"]-20
    cert_time=sum(st["cert_s"] for st in d["trace_modes"].values())
    lines+=["", f"在初版实际访问的场景与目标上，认证累计 {cert_time:.1f} 秒；"
        f"即使这批动作的 seed 开销降为零，按实测扣除后规划仍需约 {d['plan']-sum(d['seed']):.1f} 秒。"]
    lines+=["", f"turbo 初版的 timing.plan 比六局 20 秒目标{'多' if gap>0 else '少'} {abs(gap):.1f} 秒。"
        "certify_ms 统计路径认证工作，包含于同一请求的 solve_ms 中。solve_ms 已包含在规划墙钟里。"
        "硬停截断且未写入完成记录的请求只进入请求列，其已耗时间仍计入策略总墙钟。正式 turbo 六局的 trace 目录均无请求 pickle 或快照 NPZ。"]
    lines+=["",f"turbo 初版六局共记录 {d['solves']} 次 TRACE 求解，合计 {d['service_wall']:.1f} 秒，其中 {d['no_path']} 次返回 no_path。"
        f"另外 {len(d['seed'])} 次 seed 合计 {sum(d['seed']):.1f} 秒，最长已完成 seed 为 {fmt(max(d['seed'],default=None),3)} 秒。"
        "timing.plan 包含 TRACE 求解和 seed 规划。timing.execute 只累计 TRACE transit 的轨迹执行用时。"
        "接触/夹爪步数来自已结束动作段，控制步总数还含 transit、等待和末尾保持等。"
        "仿真时间按 20 Hz 控制时钟计算。control_s 使用 summary.wall_s_policy，包含模型等待、规划、执行及观测等开销。"
        "各局墙钟相加用于配对速度比，工作进程并行所用的实际经过时间另计。", "",
        "## 配对、计分与档位", "",
        "- 六对初态的任务 manifest、初态文件 SHA-256、第一帧 External 和 Wrist RGB 的解码像素逐一相符。"
        "每组 turbo 六局均使用物理 GPU 0–5，各初态各用一卡。GPU 编号、输出位置和配置特有开关之外的参数逐局相同。模型均为 gpt-6.2-astra、high，硬预算为 600 秒 / 50 调用。"
        "按历史规则，cap 标志非空或已记录 control_s > 600 或 calls > 50 则严格与保持都记零。"
        "T04/T06 的盘面阈值为 5 cm，T06 盘右区为 [0.02, 0.05, 0.26, 0.27]。",
        "- 严格成功取预算内原生目标曾达成，T04/T06 延续档案校准口径，取策略期曾达成或保持末态达成。"
        "保持还要求主动 finish 并在十个保持动作后满足目标。Monitor 与 User Rule 无碰撞成功都以严格成功为前提。"
        "全部配置使用 scene-contact-v3 并实核五项阈值一致。User Rule 复用同一冻结的持有物/目标重建与逐起点分类。"
        "[配对基线及评测器](../v3_fast_smoke/COMPARISON.md)",
        "- 首批开发请求的系统说明含附件里的具名像素示例，T00 第一次点选与其中一个示例相同。"
        "六局均未结束时即整体排除该批，并删除示例。核对了每个正式请求的系统说明。"
        "六个初态与两组既有配对基线均沿用原定安排。[排除的六局开发记录](dev_with_coordinate_examples/)",
        "- 可见输出 tokens 使用服务端 output_tokens 减 reasoning_tokens，均值按有完整 usage 的响应加权。"
        "协议修复响应与 block 响应有 usage 时同样纳入，硬停导致无回执的请求计入总调用和实际等待，无可用的 tokens / TTFT。"
        "TTFT 统计第一条可见文本增量，各版本共同提供从收到 HTTP 头开始的值。各 turbo 版本另保存从 AstraClient.call 计时开始的整请求 TTFT。"
        "timing.model 还覆盖请求准备、PNG 编码、网络等待、重试或校验。", ""]
    audit_rows=[]
    for m in modes:
        z=g[m]
        sent=", ".join(f"{k} × {v}" for k,v in z["sent_tiers"].items())
        actual=", ".join(f"{k} × {v}" for k,v in z["actual_tiers"].items()) or "历史回执未保存"
        audit_rows.append([LABEL[m],data[m][0]["build"],z["calls"],sent,actual,len(z["stream_ttft"]),len(z["request_ttft"]),
            "4" if m=="fast_final" else "2"])
    lines+=table(["配置","运行代码摘要","调用","发送档位","有效档位（完整回执）","收头后 TTFT 样本","整请求 TTFT 样本","每次 512² PNG 数"],audit_rows)
    launcher=RUN/"default_launcher.log"
    if launcher.is_file():
        provenance=launcher.read_text().splitlines()[0].split()
        assert provenance[0]=="benchmark" and provenance[2]=="observer_sha256" and len(provenance)==4
        assert provenance[3]==sha256((matched.ARCHIVE/"observed_episode.py").read_bytes()).hexdigest()
        lines+=["",f"正式运行的 benchmark 提交为 `{provenance[1]}`，记录器 SHA-256 为 `{provenance[3]}`。"
            "[启动日志](default_launcher.log)"]
    if tier_probe:
        rec=tier_probe["record"]
        lines+=["",f"独立快速档探针发出 `{rec['sent_service_tier']}`，服务器回报 `{rec.get('response_service_tier')}`，"
            f"有效档位为 `{rec['effective_service_tier']}`。"
            +("探针得到 default，本次六局主评测采用 default。" if rec["effective_service_tier"]=="default" else
               "额外六局按快速档设置运行，实际接收的服务档位见上表。")
            +"[探针回执](tier_probe/01_turbo_service_probe.response.json)"]
    lines+=["","本次六局是定向配对冒烟。多项协议、规划和执行器改动组合运行，模型采样以及不同轨迹长度均会影响耗时与成功率。"
        "[运行器](run_turbo.py) · [复算脚本](score_turbo.py) · [回归测试](../../tests/test_v3_turbo.py)"]
    test_log=RUN/"offline_tests.log"
    if test_log.is_file():
        passed=[line.strip() for line in test_log.read_text().splitlines() if " passed" in line]
        if passed:
            lines+=["",f"离线回归结果为 `{passed[-1].strip('= ')}`。[测试日志](offline_tests.log)"]
    replay_file=RUN/"planner_replays.json"
    if replay_file.is_file():
        replay=read(replay_file)
        t0,t0r=replay["t00"]["fixed_baseline"],replay["t00"]["final_candidate"]
        t4,t4r=replay["t04"]["fixed_baseline"],replay["t04"]["intermediate_candidate"]
        lines+=["","固定模型输出回放保留在线几何和整臂认证，绕过实际模型调用。按原轮次回放相同输出仍可执行出不同轨迹。"
            "这些探针独立于正式六局。[回放数据](planner_replays.json)",""]
        lines+=table(["初态","对照版本","固定模型输出数","规划 s（初版 → 对照）","控制步","原生目标"],
            [[name,version,x["calls"],f"{x['plan_s']:.3f} → {y['plan_s']:.3f}",
              f"{x['sim_steps']} → {y['sim_steps']}",f"{int(x['success'])} → {int(y['success'])}"]
             for name,version,x,y in (("T00/ep004",f"正式修订 `{t0r['build']}`",t0,t0r),
                                      ("T04/ep004",f"中间开发 `{t4r['build']}`",t4,t4r))])
    probe_file=RUN/"contact_probe.json"
    if probe_file.is_file():
        local=read(probe_file)
        sweep=local["open_lift_lower_close"]
        fast_steps=[x for x in sweep["results"] if x["turbo"] and x["op"] in {"up","down"}]
        stops=[x["reason"] for x in local["palm_obstacle"]["results"] if x["op"]=="down"]
        lines+=["", f"固定指令的独立 MuJoCo 执行器探针中，上抬和下探各 64 mm 共 "
            f"{sweep['baseline_motion_steps']} → {sweep['turbo_motion_steps']} 步，降幅 {sweep['motion_step_reduction_pct']:.1f}%。"
            f"快版近区实测最大位置导引为 {max(x['near_peak_command_mm'] for x in fast_steps):.1f} mm。"
            f"掌部接近障碍的两次探针均返回 `{stops[0]}`。"
            + "该探针采样早于持续受力分支最终收紧，最终分支另有 3 N 回归。[控制器探针](contact_probe.json)" if len(stops)==2 and len(set(stops))==1 else "详见[控制器探针](contact_probe.json)。"]
    revised_tests=RUN/"offline_revised_tests.log"
    if "default_revised" in modes and revised_tests.is_file():
        passed=[x.strip() for x in revised_tests.read_text().splitlines() if " passed" in x]
        manifest=read(RUN/"cohort_manifest.json")["default_revised"]
        lines+=["",f"修订版提交 `{manifest['commit']}`，摘要 `{manifest['build']}`。"
            f"逐请求核对了两版的模型系统指令和 strict schema 的 SHA-256，均一致。"
            f"独立离线回归为 `{passed[-1].strip('= ')}`。[修订版测试](offline_revised_tests.log) · [修订版启动记录](default_revised_launcher.log)"]
    if (RUN/"OFFLINE.md").is_file():
        lines+=["","[离线验证记录](OFFLINE.md) · [运行清单](cohort_manifest.json)"]
    for args in (["status","--porcelain"],["diff"]):
        assert subprocess.check_output(["git","--no-optional-locks","-C",str(matched.BASE),*args]) == b""
    lines+=["","## 原仓库核验","","以下命令的退出码均为 0，标准输出均为空。","","```console",
        "$ git -C /workspace/agentic_trace status --porcelain","$ git -C /workspace/agentic_trace diff","```"]
    return "\n".join(lines)+"\n"


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baselines-only",action="store_true")
    args=ap.parse_args()
    mode_list=["p22","fast_final"]
    probe_path=RUN/"tier_probe/01_turbo_service_probe.response.json"
    probe=read(probe_path) if probe_path.is_file() else None
    if not args.baselines_only:
        mode_list.append("default")
        if all((RUN/"default_revised"/t/f"ep{i:03d}"/"summary.json").is_file() for t,i in CASES):
            mode_list.append("default_revised")
        if probe and probe["record"]["effective_service_tier"] != "default":
            mode_list.append("fast")
    data=cohorts(mode_list)
    for m,rows in data.items():
        d=total(rows)
        print(m, len(rows),"episodes",d["strict"],"strict",d["calls"],"calls",d["ok"],"answered",
              fmt(average(d["visible"])),"visible/answer",fmt(d["plan"]),"plan_s",fmt(d["wall"]),"control_s")
    if not args.baselines_only:
        path=RUN/"COMPARISON.md"
        path.write_text(report(data,probe))
        print(path)


if __name__=="__main__":
    main()
