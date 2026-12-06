"""Compatibility checks for the frozen P2.2 controller with GPU planning and compact output."""
from collections import deque
from contextlib import nullcontext
import json
from types import SimpleNamespace
from unittest.mock import Mock, create_autospec

import numpy as np
import pytest

from atrace import v3_protocol
from atrace import v3_turbo_planning as planning
from atrace.geometry import quat_wxyz_to_mat, rot_z
from atrace.v3_trace import V3Motion
from atrace.v3_turbo_protocol import P22_GPU_PARTS, V3TurboProtocol, compile_dsl, parse_turbo_parts
from atrace.v3_turbo_trace import BatchGrasps, V3TurboMotion


def test_p22_gpu_parts_and_prompt():
    parts = parse_turbo_parts(P22_GPU_PARTS)
    assert parts == {"p22_instructions", "dsl", "anchors", "dedup_ends",
                     "no_trace_io", "gpu_esdf", "gpu_trace"}
    protocol = V3TurboProtocol.__new__(V3TurboProtocol)
    protocol.parts = parts
    instructions = protocol._instructions()
    assert instructions.startswith(v3_protocol.INSTRUCTIONS + "\n")
    addendum = instructions[len(v3_protocol.INSTRUCTIONS):]
    for term in ("s=exec", "@id+dx,dy,dz", "down0", "q=w,x,y,z"):
        assert term in addendum
    for term in ("tiltAz", "gap>2", "Omit a routine @held"):
        assert term not in instructions


def test_p22_gpu_compact_contract():
    data = dict(s="exec", why="transfer", meas=["p: wrist 10,20"], boxes=None,
                ops=["T @p+0,0,.04 down30 | T @p+0,0,.05 q=0,1,0,0 obj=part @obs",
                     "close obj=part @held", "open obj=part @rel"])
    down = [0., 1., 0., 0.]
    result = compile_dsl(data, frame_id=7, down0_hand_wxyz=down, parts=P22_GPU_PARTS)
    assert result["status"] == "execute"
    point, = result["measurements"]
    assert (point["id"], point["pixel"], point["view"], point["frame_id"]) == ("p", [10, 20], "wrist", 7)
    segments = result["segments"]
    assert [s["checkpoint"] for s in segments] == ["observe", "held", "released"]
    assert all(s["object"] == s["checkpoint_object"] == "part" for s in segments)
    first, second = segments[0]["candidates"]
    assert first["anchor_id"] == second["anchor_id"] == "p"
    assert first["offset_xyz_m"] == [0., 0., .04]
    assert second["offset_xyz_m"] == [0., 0., .05]
    np.testing.assert_allclose(quat_wxyz_to_mat(first["quaternion_wxyz"]),
                               rot_z(np.pi / 6) @ quat_wxyz_to_mat(down), atol=1e-12)
    assert second["quaternion_wxyz"] == down
    assert [s["candidates"][0]["gripper"] for s in segments[1:]] == ["close", "open"]


def test_p22_request_preserves_native_reason_and_next_turn_history():
    protocol = V3TurboProtocol.__new__(V3TurboProtocol)
    protocol.parts = parse_turbo_parts(P22_GPU_PARTS)
    protocol.history = deque()
    protocol.active_anchors = {}
    protocol.down0 = np.array([0., 1., 0., 0.])
    protocol.rb = SimpleNamespace(steps=8, grip_cmd=-1, joint_vel=lambda: np.zeros(7))
    protocol.measured_pose = lambda q: [0.] * 8
    protocol._capabilities = dict
    protocol._calibration = lambda *frames: {"cameras": {"wrist": {"pose_source": "fixed"}}}
    frame = SimpleNamespace(q=np.zeros(9), step=8, rgb=np.zeros((512, 512, 3), dtype=np.uint8))
    reason = "reason " * 71 + "end"  # The full native wire limit of 500 characters.
    raw = dict(s="exec", why=reason, meas=["p: point wrist 10,20 q=red cup"],
               ops=["C @p+0,0,.01 | C d 0,0,.01 obj=cup @obs", "close obj=cup @held"], boxes=None)
    done = dict(s="done", why="done", meas=[], ops=[], boxes=None)
    call = Mock(side_effect=[(raw, {}), (done, {})])
    protocol.h = SimpleNamespace(instruction="Move.", astra=SimpleNamespace(call=call), log=Mock())
    assert protocol.request(frame, frame, {})["why"] == reason
    protocol.request(frame, frame, {})
    schema = call.call_args_list[0].args[3]
    assert schema["properties"]["why"] == v3_protocol.harness_schema()["properties"]["why"]
    expected = {"historical_contract_frame": 8, "status": "execute", "why": reason[:240],
                "segments": [{"id": "segment_01", "object": "cup", "checkpoint": "observe",
                              "skill": "move_to_pose", "candidate_count": 2},
                             {"id": "segment_02", "object": "cup", "checkpoint": "held",
                              "skill": "set_gripper", "candidate_count": 1}],
                "measurement_intents": [{"id": "p", "kind": "point", "query": "red cup", "view": "wrist",
                                         "frame_id": 8}]}
    assert call.call_args.kwargs["history"] == [
        {"role": "assistant", "content": json.dumps(expected, ensure_ascii=False)}]
    for parts, too_long in ((P22_GPU_PARTS, 501), ("dsl", 141)):
        with pytest.raises(v3_protocol.ProtocolRepairError, match=r"response\.why"):
            compile_dsl(dict(done, why="x" * too_long), frame_id=8, parts=parts)


@pytest.mark.parametrize("line", ["close gap>2", "T 0,0,.5 tilt30,45"])
def test_p22_gpu_rejects_turbo_only_syntax(line):
    with pytest.raises(v3_protocol.ProtocolRepairError, match=r"ops\[0\]"):
        compile_dsl(dict(s="exec", why="move", ops=[line], meas=[], boxes=None),
                    frame_id=0, parts=P22_GPU_PARTS)


@pytest.mark.parametrize(("parts", "cfg", "budget"), [
    ({"gpu_trace"}, {"seed_budget_s": 2.0}, 2.0),
    ({"gpu_trace"}, {}, 2.0),
    ({"gpu_trace"}, {"seed_budget_s": 2.7}, 2.7),
    ({"gpu_trace", "seed_cap"}, {"seed_budget_s": 2.0}, 1.2),
])
def test_p22_gpu_seed_budget(monkeypatch, parts, cfg, budget):
    # Capture the combined deadline and the time passed into the native route planner.
    start = 23.
    monkeypatch.setattr(planning.time, "perf_counter", lambda: start)
    watchdog = Mock(return_value=nullcontext())
    monkeypatch.setattr(planning, "_seed_watchdog", watchdog)
    planner_factory = Mock()
    monkeypatch.setattr(planning, "SeedPlanner", planner_factory)
    planner = planner_factory.return_value
    planner.plan.return_value = (None, "seed_deadline")
    h = Mock(turbo_parts=parts, timing={})
    h.rb.q.return_value = np.zeros(9)
    h.rm.site_pose.return_value = (None, None)
    planning._bounded_add_seeds(SimpleNamespace(h=h, cfg=cfg), [SimpleNamespace(q=np.ones(7))],
                                .04, None, False)
    watchdog.assert_called_once_with(start + budget)
    assert planner.plan.call_args.kwargs["time_budget"] == budget
    assert planner_factory.call_args.kwargs["gpu_trace"] is True


def test_p22_gpu_preserves_native_ik_and_seed_priority(monkeypatch):
    from atrace import v3_turbo_rollout

    monkeypatch.setattr(v3_turbo_rollout, "install_fused_rollout", lambda cm: None)
    tm = SimpleNamespace(svc_cfg={"device": "cpu"})
    h = SimpleNamespace(turbo_parts=parse_turbo_parts(P22_GPU_PARTS), tm=tm,
                        rm=SimpleNamespace(points=None), cm=None)
    planning.setup_turbo_planning(h, None)
    assert not hasattr(tm, "adapt_ik_check")
    assert not tm.svc_cfg["certify_seed_first"]
    assert tm.svc_cfg["gpu_trace"] and tm.svc_cfg["cache_exact_queries"]
    assert tm.retry_cache is not None


@pytest.fixture
def motion():
    instance = V3TurboMotion.__new__(V3TurboMotion)
    instance.h = SimpleNamespace(turbo_parts=parse_turbo_parts(P22_GPU_PARTS))
    instance.rb = object()
    return instance


@pytest.mark.parametrize("action", [{"skill": "move_to_pose"}, {"skill": "wait"},
                                    {"skill": "set_gripper", "gripper": "open"},
                                    {"skill": "set_gripper", "gripper": "close"}])
def test_p22_gpu_contact_delegates_to_frozen_controller(motion, monkeypatch, action):
    native = create_autospec(V3Motion._contact)
    monkeypatch.setattr(V3Motion, "_contact", native)
    rotation, position = np.eye(3), np.zeros(3)
    assert motion._contact(action, rotation, position, "part") is native.return_value
    native.assert_called_once_with(motion, action, rotation, position, "part")


def test_p22_gpu_native_transit_and_execute(motion, monkeypatch):
    transit, execute = Mock(), Mock()
    monkeypatch.setattr(V3Motion, "_transit", transit)
    monkeypatch.setattr(V3Motion, "execute", execute)
    segment = {"object": "part"}
    assert motion.execute(segment) is execute.return_value
    execute.assert_called_once_with(motion, segment)

    first = (2, np.eye(3), np.zeros(3))
    duplicate = (4, np.eye(3), np.zeros(3))
    adjacent = (5, np.eye(3), np.array([.001, 0., 0.]))
    rotated = (6, rot_z(.01), np.zeros(3))
    last = (7, np.eye(3), np.ones(3))
    assert motion._transit([first, duplicate, adjacent, rotated, last], "part") is transit.return_value
    transit.assert_called_once_with(motion, [first, adjacent, rotated, last], "part")


def test_p22_gpu_anchor_expiration_preserves_close_result(motion):
    batch = BatchGrasps()
    pos = np.zeros(3)
    anchors = {"part": {"xyz_m": pos}, "static": {"xyz_m": [.1, 0, 0]}}
    close = {"object": "part", "candidates": [{"skill": "set_gripper", "gripper": "close"}]}
    result = {"ok": True, "reason": "stable_gap", "candidate": 0}
    local = "local_grasp" in motion.h.turbo_parts
    assert not local

    for gap, expected_expired in ((.001, []), (.015, ["part"])):
        observed = result.copy()
        batch.observe(observed, close, anchors, gap, pos, local)
        assert observed == result
        assert set(anchors) == {"part", "static"}
        assert batch.handoff(anchors) == expected_expired
    assert set(anchors) == {"static"}
