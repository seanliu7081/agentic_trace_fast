"""Audit first model-visible RGB pairs and the frozen R2 run. Execute from the repository root."""
import argparse
import ast
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import subprocess

from PIL import Image

ROOT = Path.cwd()
SMOKE = Path("runs/v3_turbo_gpu_smoke")
CASES = ("t00/ep004", "t01/ep001", "t04/ep004", "t05/ep000", "t06/ep001", "t09/ep001")
MODES = {"p22": Path("runs/v3_fast_smoke/p22"), "fast_final": Path("runs/v3_fast_smoke/fast_final"),
         "default_revised": Path("runs/v3_turbo_smoke/default_revised"), "gpu": SMOKE / "live",
         "gpu_r2": SMOKE / "live_r2"}
R1, R2 = "6b1a5fef1cfc7e063b1d4410c6990827fa17b881", "55fb2dd16baa0015e7a6ec1a6f068c2810ffab71"
BUILDS = ["228c79e7c7a1d46d", "4d21c9e5a13b584d"]
BENCH = ROOT.parent / "Libero10-Collision"
SCORER = Path("runs/v3_fast_smoke/score_pairs.py")
OBSERVER = Path("runs/v3_trace_p2_2_libero10_full_20261201T162500Z/observed_episode.py")
USER_RULE = Path("runs/video_d2d469a5_placement_v2_t03_t06_20261123T034540Z/user_rule.py")
META = SMOKE / "cohort_manifest.json"


def digest(data):
    return sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_text())


def records(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()]


def git(*args, cwd=ROOT):
    return subprocess.check_output(["git", "--no-optional-locks", *args], cwd=cwd)


def pixel_pair(run):
    req_path = sorted((run / "model").glob("*.request.json"))[0]
    assert req_path.name.startswith("01_"), req_path
    content = read(req_path)["input"][-1]["content"]
    assert json.loads(content[0]["text"])["frame_id"] == 0, req_path
    found = {}
    for label, image in zip(content[1::2], content[2::2], strict=True):
        title, frame, *_ = label["text"].split(", ")
        if title not in ("External upright RGB", "Wrist upright RGB"):
            continue
        assert label["type"] == "input_text" and frame.split()[0:2] == ["frame", "0"], label
        assert image["type"] == "input_image" and image["detail"] == "high"
        path = req_path.parent / image["file"]
        with Image.open(path) as rgb:
            assert rgb.format == "PNG" and rgb.mode == "RGB" and rgb.size == (512, 512), path
            name = title.split()[0].lower()
            assert name not in found
            found[name] = {"pixel_sha256": digest(rgb.tobytes()), "png": str(path.relative_to(run))}
    assert list(found) == ["external", "wrist"], req_path
    return found


def verify_frames(modes):
    cases = []
    for gpu, case in enumerate(CASES):
        hashes = {mode: pixel_pair(MODES[mode] / case) for mode in modes}
        for view in ("external", "wrist"):
            assert len({data[view]["pixel_sha256"] for data in hashes.values()}) == 1, (case, view)
        cases.append({"case": case, "physical_gpu": gpu, "views": hashes})
    return {"method": "First model request, frame 0, 512 x 512 upright RGB PNG, SHA-256 over decoded row-major RGB bytes.",
            "all_equal": True, "modes": modes, "episodes": cases}


def initial_request_digest(path, tilt):
    request = read(path)
    assert request["instructions"].count(tilt) == 1
    request["instructions"] = request["instructions"].replace(tilt, "<orientation guidance>")
    part = request["input"][-1]["content"][0]
    context = json.loads(part["text"])
    elapsed = context["context"]["timing"].pop("wall_s")
    part["text"] = context
    return digest(json.dumps(request, sort_keys=True).encode()), elapsed


def runtime_audit():
    files = git("ls-tree", "-r", "--name-only", R2, "src/atrace", "src/traceplan").decode().splitlines()
    files = [f for f in files if f.count("/") == 2 and f.endswith(".py")] + ["scripts/run_episode.py"]
    contents = [{f: git("show", f"{rev}:{f}") for f in files} for rev in (R1, R2)]
    builds = [digest(b"".join(f.values()))[:16] for f in contents]
    assert builds == BUILDS
    old, new = contents
    changed = [f for f in files if old[f] != new[f]]
    harness, protocol = "src/atrace/harness.py", "src/atrace/v3_turbo_protocol.py"
    assert set(changed) == {harness, protocol}
    patch = (b'        if getattr(self.checker.near, "gpu", None) is not None:\n'
             b'            self.scene.device_esdf = base.device_esdf\n')
    assert new[harness].count(patch) == 1 and new[harness].replace(patch, b"") == old[harness]
    texts, modules = [], []
    for src in (old[protocol], new[protocol]):
        module = ast.parse(src)
        assignment = next(n for n in module.body if isinstance(n, ast.Assign)
                          and isinstance(n.targets[0], ast.Name) and n.targets[0].id == "_TILT")
        texts.append(ast.literal_eval(assignment.value))
        assignment.value = ast.Constant(None)
        modules.append(ast.dump(module))
    assert modules[0] == modules[1]
    assert not git("diff", "--name-only", R1, R2, "--", "scripts/recorder.py", str(SCORER),
                   "runs/v3_turbo_smoke/score_turbo.py", "runs/v3_turbo_smoke/run_turbo.py")
    return {"r1_commit": R1, "r2_commit": R2, "r1_build": builds[0], "r2_build": builds[1],
            "runner_digest_input_count": len(files), "changed_runner_inputs": changed,
            "protocol_implementation_after_removing_tilt_text_equal": True,
            "harness_change": "Carry over the DeviceESDF in Harness.rebuild_map when a GPU NearField is active.",
            "recorder_and_frozen_scoring_sources_unchanged": True,
            "first_request_normalization": "Replace the single orientation guidance string with a common placeholder, parse the first input text as JSON, omit only context.timing.wall_s, then hash the complete request sorted by JSON keys."}, texts


def manifest(parity, observer):
    reference = read(META)
    first = {e["key"]: e for e in reference["episodes"]}
    source, (before, after) = runtime_audit()
    manifest = {k: reference[k] for k in ("benchmark", "monitor", "monitor_sha256", "user_rule_sha256", "observer_sha256")}
    manifest.update(production_commit=R2, build=BUILDS[1], runtime_audit=source, episodes=[])
    assert git("rev-parse", "HEAD", cwd=BENCH).decode().strip() == manifest["benchmark"]
    assert not git("status", "--porcelain", "--untracked-files=no", cwd=BENCH)
    manifest["frozen_scoring_sources"] = {str(f): digest(f.read_bytes()) for f in (
        SCORER, Path("runs/v3_turbo_smoke/score_turbo.py"))}
    for path, name in ((BENCH / "libero10_collision/collision.py", "monitor_sha256"),
                       (observer, "observer_sha256"), (ROOT.parent / "agentic_trace" / USER_RULE, "user_rule_sha256")):
        assert digest(path.read_bytes()) == manifest[name], path
    for gpu, frame in enumerate(parity["episodes"]):
        case = frame["case"]
        old = MODES["gpu"] / case
        run = MODES["gpu_r2"] / case
        args, args0 = read(run / "args.json"), read(old / "args.json")
        assert {k: v for k, v in args.items() if k != "out"} == {k: v for k, v in args0.items() if k != "out"}
        assert args["gpu"] == gpu and args["model"] == "gpt-6.2-astra" and args["effort"] == "high"
        assert args["cap_calls"] == args["max_calls"] == 50 and args["cap_control_s"] == args["max_wall"] == 600
        assert args["placement"] == "v3_turbo_gpu" and args["service_tier"] == "default"
        summary, collision = read(run / "summary.json"), read(run / "collision.json")
        assert summary["build"] == BUILDS[1] and read(run / "rec/meta.json")["build"] == BUILDS[1]
        assert collision["metric_version"] == manifest["monitor"]
        thresholds = {k: collision[k] for k in first[case]["thresholds"]}
        assert thresholds == first[case]["thresholds"]
        state_dir = BENCH / "tasks" / case.split("/")[0] / "episodes" / case.split("/")[1]
        state = digest((state_dir / "initial_state.npy").read_bytes())
        assert state == first[case]["state_hash"] == read(state_dir / "episode.json")["artifact_sha256"]["initial_state.npy"]
        r1_request = sorted((old / "model").glob("*.request.json"))[0]
        r2_request = sorted((run / "model").glob("*.request.json"))[0]
        digest1, clock1 = initial_request_digest(r1_request, before)
        digest2, clock2 = initial_request_digest(r2_request, after)
        assert digest1 == digest2, case
        template = read(r1_request)
        assert template["instructions"].count(before) == 1
        prompt = template["instructions"].replace(before, after)
        requests = sorted((run / "model").glob("*.request.json"))
        for req_file in requests:
            req = read(req_file)
            assert req["instructions"] == prompt and req["text"]["format"] == template["text"]["format"]
            assert req["model"] == args["model"] and req["reasoning"] == {"effort": "high"} and req["service_tier"] == "default"
        tiers = Counter()
        for path in sorted((run / "model").glob("*.response.json")):
            record = read(path)["record"]
            if record["status"] == "ok":
                assert {record[key] for key in ("requested_service_tier", "sent_service_tier",
                        "effective_service_tier", "response_service_tier")} == {"default"}, path
                tiers[record["effective_service_tier"]] += 1
        assert sum(tiers.values()) == summary["model"]["ok"]
        map_counts = {}
        for mode, folder in (("gpu", old), ("gpu_r2", run)):
            reasons = [e["reason"] for e in records(folder / "rec/maps/index.jsonl")]
            assert len(reasons) == read(folder / "rec/meta.json")["n_maps"] and "rebuild" not in reasons
            map_counts[mode] = dict(Counter(reasons))
        artifact_names = ["args.json", "summary.json", "collision.json", "events.jsonl", "rec/maps/index.jsonl"]
        if (run / "trace/trace.jsonl").exists():
            artifact_names.append("trace/trace.jsonl")
        else:
            assert not any(e["event"] == "trace_result" for e in records(run / "events.jsonl"))
        manifest["episodes"].append({"key": case, "physical_gpu": gpu, "build": summary["build"],
            "initial": [frame["views"]["gpu_r2"][v]["pixel_sha256"] for v in ("external", "wrist")],
            "state_hash": state, "thresholds": thresholds,
            "first_request_r1_r2_normalized_sha256": digest1,
            "first_request_wall_s": {"gpu": clock1, "gpu_r2": clock2},
            "protocol_digest": digest(json.dumps([prompt, template["text"]["format"]], sort_keys=True).encode()),
            "actual_tiers": dict(tiers), "map_update_reasons": map_counts,
            "artifact_sha256": {f: digest((run / f).read_bytes()) for f in artifact_names}})
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--frames-only", action="store_true")
    parser.add_argument("--observer", type=Path, default=ROOT.parent / "agentic_trace" / OBSERVER)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    parity = verify_frames(list(MODES))
    (args.out / "frame_parity_r2.json").write_text(json.dumps(parity, indent=2) + "\n")
    if not args.frames_only:
        audit = manifest(parity, args.observer)
        (args.out / "cohort_manifest_r2.json").write_text(json.dumps(audit, indent=2) + "\n")
