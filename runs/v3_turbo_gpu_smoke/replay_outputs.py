"""Replay a recorded sequence of model outputs against the live episode simulator."""
import argparse
import copy
import json
from pathlib import Path
import runpy
import sys

parser = argparse.ArgumentParser(__doc__)
parser.add_argument("code", type=Path)
parser.add_argument("source", type=Path)
parser.add_argument("output", type=Path)
parser.add_argument("--gpu", required=True)
parser.add_argument("--placement", choices=("v3_turbo", "v3_turbo_gpu"), required=True)
parser.add_argument("--audit-certs", action="store_true",
                    help="recertify accepted splines on an isolated CPU checker, adds audit time to plan")
args = parser.parse_args()
root = args.code.resolve()
sys.path[:0] = [str(root / "src"), "/workspace/Libero10-Collision"]
from lrl_train import gcp_device_scope

original_ordinal = gcp_device_scope.scoped_egl_ordinal
turns = [json.loads(f.read_text()) for f in sorted((args.source / "model").glob("*.response.json"))]
assert turns and turns[-1]["output"]["s"] in ("done", "block")


def setup(gpu):
    local = original_ordinal(gpu)
    from atrace.llm import AstraClient

    def replay(client, *unused, **kwargs):
        turn = turns[len(client.calls)]
        client.calls.append(copy.deepcopy(turn["record"]))
        return copy.deepcopy(turn["output"]), copy.deepcopy(turn["record"])

    AstraClient.call = replay
    if args.audit_certs:
        from audit_cpu import install
        install(root, args.output.resolve())
    return local


gcp_device_scope.scoped_egl_ordinal = setup
ref = json.loads((args.source / "args.json").read_text())
entry = root / "scripts/run_episode.py"
sys.argv = [str(entry), "--task", ref["task"], "--episode", str(ref["episode"]),
            "--instruction", ref["instruction"], "--gpu", args.gpu, "--out", str(args.output.resolve()),
            "--placement", args.placement, "--motion", "trace", "--model", ref["model"], "--effort", "high",
            "--max-wall", "600", "--cap-control-s", "600", "--cap-calls", "50", "--max-calls", "50",
            "--no-render"]
runpy.run_path(str(entry), run_name="__main__")
if args.audit_certs:
    from audit_cpu import verify_coverage
    verify_coverage(args.output.resolve())
