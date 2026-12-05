"""Contract, RGB-D anchors and TRACE handoff regressions for v3_fast."""
from collections import deque
from copy import deepcopy
from itertools import combinations
import json
from time import perf_counter
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from atrace import v3_fast_trace as fast_trace
from atrace import v3_protocol as base_protocol
from atrace.geometry import rotvec_to_mat
from atrace.llm import AstraClient
from atrace.sim_iface import Frame, HEAD_CAMERA, WRIST_CAMERA
from atrace.v3_fast_depth import render_aligned_depth_validity
from atrace.v3_fast_protocol import (
    DEFAULT_FAST_PARTS, INSTRUCTIONS, ProtocolRepairError, V3FastProtocol,
    harness_schema, parse_fast_parts, validate_contract,
)
from atrace.v3_fast_trace import V3FastMotion, _FastTransit
from atrace.v3_trace import V3Motion, _V3Transit


def fast_draft():
    return {
        "status": "execute", "why": "Approach the measured surface.", "obstacle_map": None,
        "segments": [{"object": "plate", "checkpoint": None, "candidates": [
            {"skill": "move_to_pose", "anchor_id": "rim", "xyz_m": None,
             "offset_xyz_m": [0., 0., .025], "quaternion_wxyz": None, "profile": "transit"}
        ]}],
        "measurements": [{"id": "rim", "kind": "point", "pixel": [212, 231],
                          "region": None, "query": None, "view": "external"}],
    }


def test_fast_contract_same_frame_and_reuse():
    draft = fast_draft()
    before = deepcopy(draft)
    result = validate_contract(draft, frame_id=13, image_shape=(512, 512))
    candidate = result["segments"][0]["candidates"][0]
    assert (candidate["anchor_id"], candidate["xyz_m"], candidate["offset_xyz_m"]) == ("rim", None, [0., 0., .025])
    assert result["measurements"][0]["frame_id"] == 13
    assert draft == before
    draft["measurements"].clear()
    assert validate_contract(draft, active_anchors={"rim": {"frame_id": 4, "xyz_m": [0, 0, .2]}})
    with pytest.raises(ProtocolRepairError):
        validate_contract(draft, active_anchors={"rim": {"stale": True}})


@pytest.mark.parametrize("patch", [
    {"xyz_m": [0., 0., .1]}, {"anchor_id": "unknown"}, {"offset_xyz_m": [0., 0., -.5001]},
    {"offset_xyz_m": [0., float("nan"), 0.]}, {"skill": "approach"},
    {"anchor_id": None, "xyz_m": [0., 0., .1]}, {"anchor_id": None, "offset_xyz_m": None},
])
def test_invalid_motion_rejects_entire_contract(patch):
    draft = fast_draft()
    draft["segments"][0]["candidates"][0].update(patch)
    with pytest.raises(ProtocolRepairError) as err:
        validate_contract(draft, frame_id=4)
    assert err.value.evidence["no_candidate_executed"]


@pytest.mark.parametrize("status,segments,measurements,ok", [
    ("execute", 1, 0, True), ("execute", 24, 8, True), ("execute", 25, 0, False),
    ("execute", 1, 9, False), ("execute", 0, 1, False),
    ("measure", 0, 8, True), ("measure", 0, 0, False), ("measure", 1, 1, False),
    ("finish", 0, 0, True), ("finish", 0, 1, False), ("blocked", 1, 0, False),
])
def test_fast_status_cardinality(status, segments, measurements, ok):
    draft = fast_draft()
    draft["status"] = status
    draft["segments"][0]["candidates"][0].update(anchor_id=None, offset_xyz_m=None, xyz_m=[0., 0., .1])
    draft["segments"] = [deepcopy(draft["segments"][0]) for _ in range(segments)]
    draft["measurements"] = [dict(draft["measurements"][0], id=f"p{i}") for i in range(measurements)]
    if ok:
        assert validate_contract(draft, frame_id=1)["status"] == status
    else:
        with pytest.raises(ProtocolRepairError):
            validate_contract(draft, frame_id=1)


def test_fast_contract_redeclared_id_requires_current_point_and_native_limits():
    draft = fast_draft()
    draft["measurements"][0]["kind"] = "surface"
    with pytest.raises(ProtocolRepairError):
        validate_contract(draft, frame_id=1, active_anchors={"rim": {"xyz_m": [0, 0, 0]}})
    draft = fast_draft()
    with pytest.raises(ProtocolRepairError):
        validate_contract(draft, frame_id=1, anchors=False)
    assert harness_schema(anchors=False) == base_protocol.harness_schema()
    with pytest.raises(ValueError):
        parse_fast_parts("depth_vis,typo")
    assert parse_fast_parts("") == parse_fast_parts("none") == frozenset()
    assert parse_fast_parts(None) == parse_fast_parts(DEFAULT_FAST_PARTS)


def test_depth_alignment_only_needs_observable_arrays():
    depth = np.linspace(.1, 1.8, 512 * 512, dtype=np.float32).reshape(512, 512)
    depth[15, 13:19] = [np.nan, np.inf, -np.inf, .02, 5., 5.1]
    robot = np.zeros(depth.shape, bool)
    held = np.zeros_like(robot)
    robot[13:20, 300:315] = True
    held[100:110, 375:380] = True
    held[15, 13] = True
    # The renderer gets exactly three observation fields. Private simulator access fails the test.
    frame = SimpleNamespace(depth=depth, robot_mask=robot, meta={"held_mask": held})
    image, stats = render_aligned_depth_validity(frame)
    mask = robot | held
    valid = (np.isfinite(depth) & (depth > .02) & (depth < 5.) & ~mask)
    assert image.shape == (512, 512, 3) and image.dtype == np.uint8
    assert np.array_equal(np.all(image == [48, 52, 64], axis=2), mask)
    assert np.array_equal(np.all(image == 0, axis=2), ~valid & ~mask)
    assert stats["valid_px_pct"] == pytest.approx(100 * valid.mean())
    assert [stats["d_min_m"], stats["d_max_m"]] == pytest.approx(np.percentile(depth[valid], [2, 98]))
    for constant in (.024, .7, 1.99, 2.7, np.nan):
        depth[:] = constant
        _, info = render_aligned_depth_validity(frame)
        assert .05 <= info["d_min_m"] < info["d_max_m"] <= 2.
        assert info["d_max_m"] - info["d_min_m"] >= .15


_PART_COMBINATIONS = [parts for n in range(4) for parts in combinations(DEFAULT_FAST_PARTS.split(","), n)]


@pytest.mark.parametrize("parts", _PART_COMBINATIONS)
def test_request_for_every_ablation(parts, tmp_path):
    fast = V3FastProtocol.__new__(V3FastProtocol)
    fast.fast_parts = parse_fast_parts(",".join(parts))
    fast.history = deque()
    fast.active_anchors = {"rim": {"xyz_m": [1, 2, 3], "frame_id": 4, "view": "external", "pixel": [1, 1]}}
    fast.rb = SimpleNamespace(steps=5, grip_cmd=-1, joint_vel=lambda: np.zeros(7))
    fast.measured_pose = lambda q: [0.] * 8
    fast._calibration = lambda *args: {"cameras": {"wrist": {"pose_source": "fixed_mount"}}}
    fast._capabilities = lambda: {}
    capture = {}
    def call(kind, instructions, content, schema, effort, history):
        capture.update(instructions=instructions, schema=schema, content=content)
        return {"why": "done", "status": "finish", "measurements": [], "segments": [], "obstacle_map": None}, {}
    fast.h = SimpleNamespace(instruction="Move.", astra=SimpleNamespace(call=call), log=lambda *a, **kw: None)
    q = np.zeros(9)
    def frame(color):
        rgb = np.zeros((512, 512, 3), np.uint8)
        rgb[101, 319] = color
        return SimpleNamespace(step=5, q=q, rgb=rgb, depth=np.ones((512, 512)), meta={},
                               robot_mask=np.zeros((512, 512), bool))
    views = (frame([30, 120, 230]), frame([80, 180, 60]))
    assert fast.request(*views, {})["status"] == "finish"
    anchored, depth_vis = "anchors" in parts, "depth_vis" in parts
    assert capture["schema"] == harness_schema(anchors=anchored)
    assert capture["instructions"] == (INSTRUCTIONS if anchored else base_protocol.INSTRUCTIONS)
    fields = json.loads(capture["content"][0]["text"])
    anchors = fields["context"]["capabilities"].get("active_anchors")
    assert anchors == ({"rim": {"xyz_m": [1, 2, 3], "frame_id": 4}} if anchored else None)
    client = AstraClient.__new__(AstraClient)
    client.log_dir = tmp_path
    images = [x for x in client._strip_images(capture["content"], "request") if x["type"] == "input_image"]
    expected = []
    for view in views:
        expected.append(view.rgb)
        if depth_vis:
            expected.append(render_aligned_depth_validity(view)[0])
    assert len(images) == len(expected)
    for entry, rgb in zip(images, expected):
        decoded = cv2.imread(str(tmp_path / entry["file"]))[:, :, ::-1]
        assert np.array_equal(decoded, rgb)
        assert entry["detail"] == "high"


def _anchor_frames():
    calib = np.array([[256., 0., 256.], [0., 256., 256.], [0., 0., 1.]])

    def make(name, x):
        transform = np.eye(4)
        transform[0, 3] = x
        return Frame(name, np.zeros((512, 512, 3), np.uint8), np.full((512, 512), .5, np.float32),
                     calib.copy(), transform, np.zeros((512, 512), bool), 0, np.zeros(9))
    return make(HEAD_CAMERA, 0.), make(WRIST_CAMERA, .03)


def _anchor_request(ident="surface", pixel=(255, 255)):
    return dict(id=ident, kind="point", query=None, view="external", region=None, pixel=list(pixel), frame_id=0)


def _anchor_move(ident, offset=(.02, -.01, .03)):
    return dict(skill="move_to_pose", xyz_m=None, anchor_id=ident, offset_xyz_m=list(offset),
                quaternion_wxyz=None, profile="transit", gripper="keep")


class _AnchorMotion:
    def __init__(self, position=(0., 0., 0.)):
        self.segments = []
        self.position = np.array(position, dtype=float)
        self.rb = SimpleNamespace(eef_pose=lambda: (np.eye(3), self.position))

    def execute(self, segment):
        self.segments.append(segment)
        return dict(ok=True, reason="arrived", candidate=0, actions=1)


def test_inline_point_latency_and_first_segment_target():
    head, wrist = _anchor_frames()
    # A nearer occluder in the second view is normal, and leaves the source ray usable.
    wrist.depth[:] = .25
    request = _anchor_request()
    offset = np.array([.02, -.01, .03])
    segment = dict(candidates=[_anchor_move("surface", offset)])
    samples = []
    for _ in range(3):
        table, motion = {}, _AnchorMotion()
        start = perf_counter()
        measured = fast_trace.measure_and_register((head, wrist), [request], 0, None, table)
        out = fast_trace.execute_anchored_segment(motion, segment, table, measured["results"])
        samples.append(perf_counter() - start)
    assert np.median(samples) < .050, samples
    expected = np.array([-.5 / 256 * .5, -.5 / 256 * .5, .5])
    assert measured["results"][0]["crossview"]["status"] == "single_view_unverified"
    np.testing.assert_allclose(table["surface"]["xyz_m"], expected)
    np.testing.assert_allclose(motion.segments[0]["candidates"][0]["xyz_m"], expected + offset)
    assert segment["candidates"][0]["xyz_m"] is None
    assert out["anchor_bindings"][0]["anchor_id"] == "surface"


def test_adjust_one_pixel_at_robot_edge_and_exclude_held_pixels():
    head, wrist = _anchor_frames()
    head.robot_mask[255, 255] = True
    held = head.meta["held_mask"] = np.zeros_like(head.robot_mask)
    held[254, 255] = True
    table = {}
    result = fast_trace.measure_and_register((head, wrist), [_anchor_request()], 0, None, table)
    item = result["results"][0]
    assert item["status"] == "ok" and item["pixel_adjusted_from"] == [255, 255]
    assert item["pixel"] == table["surface"]["pixel"] == [254, 255]
    held[255, 255] = True
    result = fast_trace.measure_and_register((head, wrist), [_anchor_request()], 0, None, table)
    assert result["results"][0]["reason"] == "selected_pixel_held_occluded"
    assert not table


@pytest.mark.parametrize("neighbor_depth", [.5, .85])
def test_three_visible_samples_on_robot_edge_only_adjust_on_same_surface(neighbor_depth):
    head, wrist = _anchor_frames()
    head.robot_mask[:, :258] = True
    head.robot_mask[255, 255:258] = False
    head.depth[:, 256:] = neighbor_depth
    wrist.depth[:] = .25
    table = {}
    output = fast_trace.measure_and_register((head, wrist), [_anchor_request()], 0, None, table)
    item = output["results"][0]
    if neighbor_depth == .5:
        assert item["status"] == "ok" and item["pixel_adjusted_from"] == [255, 255]
        assert table["surface"]["pixel"] == [256, 255]
    else:
        assert item["status"] == "unavailable" and not table


@pytest.mark.parametrize("cause", ["black", "conflict", "sparse"])
def test_unavailable_same_id_shadows_prior_and_blocks_at_zero_steps(cause):
    head, wrist = _anchor_frames()
    if cause == "black":
        head.depth[253:258, 253:258] = np.nan
    elif cause == "sparse":
        head.depth[:] = np.nan
        head.depth[255, 255] = .50
    else:
        wrist.depth[:] = .9
    table = {"surface": {"xyz_m": [.1, .1, .1]}}
    measured = fast_trace.measure_and_register((head, wrist), [_anchor_request()], 0, None, table)
    assert measured["status"] == "unavailable" and not table
    reasons = {"black": "selected_pixel_depth_unavailable", "conflict": "crossview_conflicting",
               "sparse": "insufficient_local_surface_samples"}
    assert measured["results"][0]["reason"] == reasons[cause]
    motion = _AnchorMotion()
    segment = dict(candidates=[_anchor_move("surface")])
    result = fast_trace.execute_anchored_segment(motion, segment, table, measured["results"])
    assert result["reason"] == "anchor_measurement_unavailable" and result["actions"] == 0
    assert result["measurement_results"] == measured["results"]
    assert not motion.segments
    metric = dict(_anchor_move(None), xyz_m=[.1, 0., 0.], offset_xyz_m=None)
    segment["candidates"].append(metric)
    result = fast_trace.execute_anchored_segment(motion, segment, table, measured["results"])
    assert result["ok"] and result["candidate"] == 1
    assert motion.segments[0]["candidates"] == [metric]


@pytest.mark.parametrize(("skill", "command"), [("set_gripper", "open"), ("set_gripper", "close"),
                                              ("move_relative", "keep")])
def test_contact_expires_close_anchors_preserves_static_target(skill, command):
    table = {"grasp": {"xyz_m": [0., .01, 0.]}, "plate": {"xyz_m": [.2, .1, 0.]}}
    motion = _AnchorMotion()
    segment = {"candidates": [dict(skill=skill, gripper=command, profile="contact")]}
    result = fast_trace.execute_anchored_segment(motion, segment, table, [])
    assert result["stale_anchors"] == ["grasp"] and list(table) == ["plate"]
    referenced = dict(candidates=[_anchor_move("grasp")])
    blocked = fast_trace.execute_anchored_segment(motion, referenced, table, [])
    assert blocked["actions"] == 0 and blocked["unavailable_anchors"][0]["reason"] == "anchor_stale"
    referenced = dict(candidates=[_anchor_move("plate")])
    allowed = fast_trace.execute_anchored_segment(motion, referenced, table, [])
    assert allowed["ok"] and allowed["anchor_bindings"][0]["anchor_id"] == "plate"


def test_fast_loop_standalone_registration_inline_measure_and_symbolic_handoff(monkeypatch):
    head, wrist = _anchor_frames()
    head.depth[348:353, 348:353] = np.nan
    captures, calls, events = [], [], []
    frames = {HEAD_CAMERA: head, WRIST_CAMERA: wrist}
    harness = SimpleNamespace(fast_parts={"anchors"}, astra=SimpleNamespace(calls=calls),
                              rb=SimpleNamespace(steps=0, finger_opening=lambda: .08), seg=None,
                              timing={}, max_wall_s=60, elapsed=lambda: 0., ledger=[])
    harness.log = lambda event, **fields: events.append((event, fields))
    harness.capture = lambda name: captures.append(name) or frames[name]

    def segment(ident, anchored):
        return dict(id=ident, object=None, checkpoint="none", checkpoint_object=None, candidates=[_anchor_move(anchored)])

    class ScriptedProtocol:
        def __init__(self, h):
            self.active_anchors = {}

        def request(self, head, wrist, context):
            calls.append(len(calls))
            if len(calls) == 1:
                return dict(status="measure", measurements=[_anchor_request("static")], segments=[], obstacle_map=None)
            if len(calls) == 2:
                assert "static" in self.active_anchors
                return dict(status="execute", measurements=[_anchor_request("missing", (350, 350)), _anchor_request("ok")],
                            segments=[segment("s1", "missing"), segment("s2", "static")], obstacle_map=None)
            feedback = context["feedback"]
            assert feedback["reason"] == "anchor_measurement_unavailable"
            assert [item["status"] for item in feedback["evidence"]["measurement_results"]] == ["unavailable", "ok"]
            assert feedback["remaining_segment_ids"] == ["s2"] and feedback["evidence"]["actions"] == 0
            assert context["queue_remaining"][0]["candidates"][0]["anchor_id"] == "static"
            assert context["queue_remaining"][0]["candidates"][0]["offset_xyz_m"] == [.02, -.01, .03]
            assert "missing" not in self.active_anchors and {"ok", "static"} == set(self.active_anchors)
            assert len(context["tool_results"]) == 2
            return dict(status="finish", measurements=[], segments=[], obstacle_map=None)

        def measured_pose(self):
            return [0., 0., 0., 1., 0., 0., 0., 0.]

    class MockMotion:
        gripper_command = "open"

        def __init__(self, h, protocol):
            pass

        def observe(self, head, wrist):
            pass

        def set_obstacles(self, snapshot):
            pass

        def execute(self, segment):
            pytest.fail("Unavailable anchor moved the robot")

    monkeypatch.setattr(fast_trace, "V3FastProtocol", ScriptedProtocol)
    monkeypatch.setattr(fast_trace, "V3Motion", MockMotion)
    assert fast_trace.run_v3_fast(harness, head, wrist) == "finished"
    assert captures == [HEAD_CAMERA, WRIST_CAMERA] * 2 and harness.rb.steps == 0
    assert [fields["inline"] for event, fields in events if event == "v3_measure"] == [False, True]
    assert harness.timing["measure"] > 0


def test_same_step_capture_reprojects_held_mask_and_release_drops_it():
    from dataclasses import replace
    from atrace.harness import Harness

    head, wrist = _anchor_frames()
    frames = {HEAD_CAMERA: head, WRIST_CAMERA: wrist}
    rb = SimpleNamespace(q=lambda: np.zeros(9), eef_pose=lambda: (np.eye(3), np.zeros(3)),
                         capture=lambda cam: replace(frames[cam], meta={}))
    world_points = np.array([[[0., 0., .5]]])
    h = SimpleNamespace(rb=rb, held=1, ucs_r1=False, checker=SimpleNamespace(
        attached=SimpleNamespace(pts_site=world_points[0]), world_points=lambda q: (None, world_points)))
    # V3's same-step early return caches old observations; production harness.capture
    # supplies fresh attachment projections even when this map update is skipped.
    motion = SimpleNamespace(frames=(head, wrist))
    captured = tuple(Harness.capture(h, cam) for cam in (HEAD_CAMERA, WRIST_CAMERA))
    fast_trace.V3Motion.observe(motion, *captured)
    assert captured[0].meta["held_mask"][256, 256]
    output = fast_trace.measure_and_register(captured, [_anchor_request(pixel=(256, 256))], 0, None, {})
    assert output["results"][0]["reason"] == "selected_pixel_held_occluded"
    motion.frames = captured
    h.held = h.checker.attached = None
    released = tuple(Harness.capture(h, cam) for cam in (HEAD_CAMERA, WRIST_CAMERA))
    fast_trace.V3Motion.observe(motion, *released)
    assert "held_mask" not in released[0].meta
    output = fast_trace.measure_and_register(released, [_anchor_request(pixel=(256, 256))], 0, None, {})
    assert output["results"][0]["status"] == "ok"


def test_mixed_anchor_fallback_preserves_logged_index_and_public_evidence():
    from atrace.v3_protocol import native
    motion = fast_trace.V3FastMotion.__new__(fast_trace.V3FastMotion)
    events = []
    motion.h = SimpleNamespace(log=lambda event, **fields: events.append((event, fields)))
    motion.rb = SimpleNamespace(steps=10, eef_pose=lambda: (np.eye(3), np.zeros(3)))
    motion._obstacle_stop = None
    motion._backoff_handoff = dict(step=10, nominal_xyz_m=np.array([.025, 0., 0.]),
                                   realized_xyz_m=np.zeros(3), standoff_m=.025)
    motion._contact = lambda *args: (True, "arrived", {})
    segment = dict(id="s", object=None, candidates=[_anchor_move("reward"),
                   dict(_anchor_move(None), xyz_m=[.095, 0., 0.], offset_xyz_m=None, profile="contact")])
    result = fast_trace.execute_anchored_segment(motion, segment, {}, [])
    assert result["ok"] and result["candidate"] == 1 and result["backoff_envelope_relaxed"]
    assert events[0][0] == "v3_backoff_envelope_relaxed" and events[0][1]["candidate"] == 1
    assert native._public(result)["unavailable_anchors"][0]["anchor_id"] == "reward"


def test_empty_fast_parts_dispatches_to_frozen_loop(monkeypatch):
    h = SimpleNamespace(fast_parts=frozenset())
    head, wrist = object(), object()
    original = []
    monkeypatch.setattr(fast_trace, "run_v3_trace", lambda *args: original.append(args) or "finished")
    assert fast_trace.run_v3_fast(h, head, wrist) == "finished" and original == [(h, head, wrist)]


def backoff_fixture(realized):
    # Isolate the entry envelope. Log calls into contact, where the frozen OSC controller takes over.
    motion = V3FastMotion.__new__(V3FastMotion)
    motion.rb = SimpleNamespace(steps=17, eef_pose=lambda: (np.eye(3), np.asarray(realized, dtype=float)))
    motion.events = []
    motion.h = SimpleNamespace(log=lambda event, **fields: motion.events.append((event, fields)))
    motion._obstacle_stop = None
    motion.reset_backoff()
    motion.contacts = []

    def contact(candidate, R, p, name):
        motion.contacts.append(p.copy())
        motion.rb.steps += 1
        return True, "arrived", {}

    motion._contact = contact
    return motion


def backoff_segment(goal, skill="move_to_pose", quat=None):
    return {"id": "contact", "object": None, "candidates": [
        {"skill": skill, "xyz_m": goal, "quaternion_wxyz": quat, "profile": "contact"}
    ]}


def backoff_certify(monkeypatch, motion, nominal, standoff, status=(True, "arrived", {})):
    nominal = np.asarray(nominal, dtype=float)
    motion.h.tm = SimpleNamespace(last_end=SimpleNamespace(p=nominal), last_resp=SimpleNamespace(standoff=standoff))
    monkeypatch.setattr(V3Motion, "_transit", lambda self, goals, name: status)
    assert motion._transit([(0, np.eye(3), nominal)], None) == status


@pytest.mark.parametrize("nominal,realized,target,standoff", [
    # Measured geometry from P2.2 t06/ep001 queue 6 and t05/ep000 queue 2.
    ([.12, .16, .515], [.1201921929, .1605286564, .5352567346], [.12, .16, .454], .020),
    ([-.186, .198, 1.067], [-.1863118538, .1978461999, 1.0929197220], [-.186, .198, .995], .0261014544),
    # Controlled 6.5 cm nominal, 8.5 cm realized variant.
    ([0., 0., 0.], [0., 0., .020], [0., 0., -.065], .020),
])
def test_backoff_archived_geometry(monkeypatch, nominal, realized, target, standoff):
    motion = backoff_fixture(realized)
    segment = backoff_segment(target)
    baseline = V3Motion.execute(motion, segment)
    assert baseline == {"ok": False, "reason": "target_exceeds_profile_envelope", "actions": 0}
    backoff_certify(monkeypatch, motion, nominal, standoff)
    assert motion._backoff_handoff["step"] == motion.rb.steps
    np.testing.assert_allclose(motion._backoff_handoff["realized_xyz_m"], realized)
    got = motion.execute(segment)
    expected = {"backoff_envelope_relaxed": True,
                "nominal_span_m": round(float(np.linalg.norm(np.subtract(target, nominal))), 4),
                "realized_span_m": round(float(np.linalg.norm(np.subtract(target, realized))), 4)}
    assert got == {"ok": True, "reason": "arrived", "actions": 1, "candidate": 0, **expected}
    assert motion.events == [("v3_backoff_envelope_relaxed", {"candidate": 0, "segment_id": "contact", **expected})]
    np.testing.assert_allclose(motion.contacts, [target])
    assert motion._backoff_handoff is None
    assert motion.execute(segment)["reason"] == "target_exceeds_profile_envelope"


@pytest.mark.parametrize("scenario", [
    "nominal_over_limit", "slack_cap", "rotation", "relative", "stale_step",
    "new_batch", "intervening_segment", "zero_standoff", "failed_transit",
])
def test_backoff_boundaries(monkeypatch, scenario):
    nominal = np.zeros(3)
    realized = np.array([0., 0., .055 if scenario == "slack_cap" else .02])
    motion = backoff_fixture(realized)
    # In nominal_over_limit the true span fits the slack ceiling but violates the nominal ceiling.
    if scenario == "nominal_over_limit":
        realized[2] = -.010
    status = (False, "no_path", {}) if scenario == "failed_transit" else (True, "arrived", {})
    backoff_certify(monkeypatch, motion, nominal, 0. if scenario == "zero_standoff" else .02, status)
    target = np.array([0., 0., -.095 if scenario == "nominal_over_limit" else -.075])
    skill, quat = "move_to_pose", None
    if scenario == "stale_step":
        motion.rb.steps += 1
    elif scenario == "new_batch":
        motion.reset_backoff()
    elif scenario == "intervening_segment":
        assert motion.execute(backoff_segment([1., 1., 1.]))["actions"] == 0
    elif scenario == "relative":
        skill, target = "move_relative", target - realized
    elif scenario == "rotation":
        quat = [0., 1., 0., 0.]
        motion.bridge = SimpleNamespace(site_rotation=lambda _: rotvec_to_mat(np.array([.51, 0., 0.])))
    got = motion.execute(backoff_segment(target, skill, quat))
    assert got == {"ok": False, "reason": "target_exceeds_profile_envelope", "actions": 0}
    assert not motion.contacts and not motion.events and motion._backoff_handoff is None


def test_backoff_retains_response_and_controller(monkeypatch):
    tm = _FastTransit.__new__(_FastTransit)
    response = SimpleNamespace(standoff=.025)
    monkeypatch.setattr(_V3Transit, "plan", lambda self, req, snap, finger: response)
    assert tm.plan(None, None, .04) is response and tm.last_resp is response
    assert V3FastMotion._contact is V3Motion._contact
