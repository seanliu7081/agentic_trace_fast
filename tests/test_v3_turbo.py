"""Contract, execution, conservative planning and service-tier regressions for v3_turbo."""
from collections import deque
import json
from types import SimpleNamespace
import numpy as np
import pytest
from atrace import v3_turbo_protocol as turbo_proto
from atrace.geometry import quat_wxyz_to_mat, rot_z
from atrace.v3_trace import V3Motion
from atrace.v3_turbo_trace import BatchGrasps, V3TurboMotion, execute_turbo_segment
import io
from urllib.error import HTTPError
from atrace import llm as turbo_llm


def _dsl(ops=(), meas=(), state="exec", **kw):
    return dict(s=state, why="move", ops=list(ops), meas=list(meas), boxes=None) | kw


def test_turbo_dsl_full_batch():
    data = _dsl(
        ["T @soup+0,0,.065 down0 obj=alphabet soup",
         "C @soup+0,0,-.01 keep obj=alphabet soup",
         "close gap>2 obj=alphabet soup", "C d 0, 0, .07",
         "T @basket+0,0,.08 | T 0.1,-.2,.8 down90 obj=basket",
         "C a 0,0,-.05", "open", "C d 0,0,.05 obj=basket @rel"],
        ["soup: wrist 440,137", "basket: ext 378,228"],
        boxes={"c": .03, "b": [[0, 0, 0, 1, 2, 3]]})
    out = turbo_proto.compile_dsl(data, frame_id=4)
    assert out["status"] == "execute"
    assert [(m["id"], m["view"], m["frame_id"]) for m in out["measurements"]] == [
        ("soup","wrist",4),("basket","external",4)]
    seg = out["segments"]
    assert seg[0]["candidates"][0]["xyz_m"] is None
    assert seg[1]["candidates"][0]["offset_xyz_m"] == [0, 0, -.01]
    assert seg[2]["candidates"][0]["gripper"] == "close"
    assert seg[3]["candidates"][0]["skill"] == "move_relative"
    assert len(seg[4]["candidates"]) == 2 and seg[4]["object"] == "basket"
    assert seg[5]["candidates"][0]["skill"] == "approach"
    assert seg[7]["checkpoint"] == "released" and seg[7]["checkpoint_object"] == "basket"
    assert out["obstacle_map"] == {"clearance_m": .03,"avoid_boxes":[{"lower_xyz_m":[0,0,0],"upper_xyz_m":[1,2,3]}]}
    assert set(turbo_proto.harness_schema()["required"]) == {"s","why","ops","meas","boxes"}


def test_turbo_down_pose_with_measured_panda_frame():
    # P2.2 t00/ep004, frame 0. The site and hand differ by a quarter turn about z.
    measured = np.array([-.0003948734,.999614321,.0005321225,-.0277627491])
    bridge = rot_z(-np.pi / 2)
    down = turbo_proto.down_reference(measured, bridge)
    assert np.dot(down, measured) > .999
    q = turbo_proto.compile_dsl(_dsl(["T 0,0,.5 down0", "T 0,0,.5 down90", "T 0,0,.5 down360",
                                      "C 0,0,.5 q=0,1.049,0,0"]), frame_id=0, down0_hand_wxyz=down)
    rotations = [r["candidates"][0]["quaternion_wxyz"] for r in q["segments"]]
    sites = [quat_wxyz_to_mat(r) @ bridge for r in rotations]
    for R in sites:
        np.testing.assert_allclose(R.T@R, np.eye(3), atol=1e-12)
        assert np.linalg.det(R) == pytest.approx(1.0)
        np.testing.assert_allclose(R[:,2], [0,0,-1], atol=1e-12)
    np.testing.assert_allclose(sites[1], rot_z(np.pi/2) @ sites[0], atol=1e-12)
    np.testing.assert_allclose(rotations[0], rotations[2], atol=1e-12)
    assert rotations[3] == [0,1,0,0]


def test_turbo_dsl_masks_and_reusable_anchors():
    tool = turbo_proto.compile_dsl(_dsl(meas=["p: point ext [20,30] box=0,0,80,90 q=red mug",
        "surface: surface wrist box=1,2,50,90", "mask: segment ext q=black book"], state="meas"),frame_id=6)
    p, surface, mask = tool["measurements"]
    assert (p["pixel"],p["region"],p["query"]) == ([20,30],[0,0,80,90],"red mug")
    assert surface["pixel"] is None and mask["query"] == "black book"
    out = turbo_proto.compile_dsl(_dsl(["T @p+0,0,.03 @obs obj=red mug", "wait 3 @held"]),
        frame_id=7,active_anchors={"p":{"frame_id":6,"xyz_m":[0,0,.4]}})
    assert out["segments"][0]["checkpoint"] == "observe" and out["segments"][1]["checkpoint"] == "held"
    assert out["segments"][0]["candidates"][0]["anchor_id"] == "p"


@pytest.mark.parametrize("data,part,fragment", [
    (_dsl(["T @p+0,0,.1"]), None, "ops[0]"),
    (_dsl(["T @p+0,0,.1"], ["p: ext 5,8"]), "dsl", "ops[0]"),
    (_dsl(["T @p+0,0,.501"], ["p: ext 5,8"]), None, "ops[0]"),
    (_dsl(["close gap>2"]), "dsl", "ops[0]"),
    (_dsl(["T 0,0,0 q=0,.949,0,0"]), None, "ops[0]"),
    (_dsl(["C d 0,0,.085"]), None, "ops[0]"),
    (_dsl(["T a 0,0,.05"]), None, "ops[0]"),
    (_dsl(["T 0,0,0 downnan"]), None, "ops[0]"),
    (_dsl(["open | close"]), None, "ops[0]"),
    (_dsl(["wait 121"]), None, "ops[0]"),
    (_dsl(["C 0,0,0 @obs @held"]), None, "ops[0]"),
    (_dsl(["C 0,0,0 obj=mug @oops"]), None, "ops[0]"),
    (_dsl(meas=["p: ext 512,3"],state="meas"), None, "meas[0]"),
    (_dsl(meas=["p: segment ext 55,50 q=red mug"],state="meas"), None, "meas[0]"),
    (_dsl(["wait 3"],state="done"), None, "segment"),
])
def test_turbo_dsl_repair_is_atomic(data, part, fragment):
    with pytest.raises(turbo_proto.ProtocolRepairError) as ex:
        turbo_proto.compile_dsl(data,frame_id=2,parts=part)
    assert fragment in str(ex.value)
    assert ex.value.evidence["no_candidate_executed"]


@pytest.mark.parametrize("parts", ["none","anchors","dsl","dsl,anchors,local_grasp","dsl,depth_vis"])
def test_turbo_request_ablation(parts):
    protocol = turbo_proto.V3TurboProtocol.__new__(turbo_proto.V3TurboProtocol)
    protocol.parts = turbo_proto.parse_turbo_parts(parts)
    protocol.history = deque()
    protocol.active_anchors = {"p":{"xyz_m":[0,0,.4],"frame_id":1}}
    protocol.down0 = np.array([0.,1.,0.,0.])
    protocol.rb = SimpleNamespace(steps=2,grip_cmd=-1,joint_vel=lambda: np.zeros(7))
    protocol.measured_pose = lambda q: [0.]*8
    protocol._calibration = lambda *a: {"cameras":{"wrist":{"pose_source":"fixed"}}}
    protocol._capabilities = lambda: {}
    captured = {}
    def call(kind, instructions, content, schema, **kw):
        captured.update(instructions=instructions, content=content, schema=schema)
        if "dsl" in protocol.parts:
            return _dsl(state="done"), {}
        return {"status":"finish","why":"done","segments":[],"measurements":[],"obstacle_map":None}, {}
    protocol.h = SimpleNamespace(instruction="Move.",astra=SimpleNamespace(call=call),log=lambda *a, **kw: None)
    fr = SimpleNamespace(q=np.zeros(9),step=2,depth=np.ones((512,512)),robot_mask=np.zeros((512,512),bool),
        rgb=np.zeros((512,512,3),np.uint8),meta={})
    assert protocol.request(fr,fr,{})["status"] == "finish"
    assert len(protocol.history[-1]["content"].splitlines()) == 1
    assert set(captured["schema"]["required"]) == ({"s","why","meas","ops","boxes"} if "dsl" in protocol.parts
        else {"status","why","measurements","segments","obstacle_map"})
    content = captured["content"]
    assert sum(x["type"] == "input_image" for x in content) == (4 if "depth_vis" in protocol.parts else 2)
    caps = json.loads(content[0]["text"])["context"]["capabilities"]
    assert ("active_anchors" in caps) == ("anchors" in protocol.parts)
    assert ("down0_hand_wxyz" in caps) == ("dsl" in protocol.parts)


class _TurboServo:
    """Measured Cartesian tracking lag with independent sampled clearance and wrist force."""
    def __init__(self, finger=.08, jump_at=None):
        self.position = np.array([0., 0., .01])
        self.posture = np.zeros(7)
        self.steps = 0
        self.finger = finger
        self.jump_at = jump_at
        self.commands = []

    def q(self):
        q = np.zeros(9)
        q[0], q[7], q[8] = self.position[2], .04, -.04
        return q

    def eef_pose(self):
        return np.eye(3), self.position.copy()

    def wrench(self):
        force = 26. if self.jump_at is not None and self.steps >= self.jump_at else 0.
        return np.array([force, 0., 0.]), np.zeros(3)

    def finger_opening(self):
        return self.finger

    def step(self, rotation, target, grip, posture):
        displacement = target - self.position
        self.commands.append((self.position[2], np.linalg.norm(displacement)))
        self.position += .25 * displacement
        self.steps += 1


def _turbo_servo(parts=(), finger=.08, wall=None, jump_at=None):
    m = V3TurboMotion.__new__(V3TurboMotion)
    rb = m.rb = _TurboServo(finger, jump_at)
    limits = np.tile([-2., 2.], (7, 1))
    m.h = SimpleNamespace(turbo_parts=set(parts), cm=SimpleNamespace(), held=None,
                          scene=SimpleNamespace(table_z=0.), rm=SimpleNamespace(limits=limits))
    checker = SimpleNamespace(attached=None,
                              point_clearance=lambda xyz, exc, unknown: np.full(len(xyz), .3))
    m._contact_checker = lambda: checker
    m._contact_model = SimpleNamespace(points_world=lambda q, groups: rb.position.reshape(1, 1, 3),
                                       points=SimpleNamespace(group=np.array([2]), radius=np.zeros(1)))
    m.gripper_command, m.gap_floor, m._obstacle_stop = "open", None, None
    m.gaps = deque(maxlen=5)
    m._self_collision = lambda: None
    m._detach = lambda: setattr(m, "gap_floor", None)
    m.frames = ()
    m._refresh = lambda: setattr(m, "frames", (SimpleNamespace(step=rb.steps),))

    def predictor(q, posture):
        def predict(displacement):
            nxt = q[:7].copy()
            nxt[0] += displacement[2]
            return nxt
        return predict

    def clearance(ck, exc, q, finger):
        point = np.array([0., 0., q[0]])
        rows = {name: (.25, point, .005) for name in ("arm", "palm")}
        if wall is not None:
            rows["plane_arm"] = (wall - q[0], point, .008)
        return rows
    m._contact_predictor = predictor
    m._contact_clearances = clearance
    return m


def _servo_move(m):
    return m._contact(dict(skill="move_to_pose"), np.eye(3), np.array([0., 0., .088]), None)


def test_turbo_clear_travel_faster_and_near_table_stays_five_mm():
    slow = _turbo_servo()
    fast = _turbo_servo(["contact_fast"])
    assert _servo_move(slow)[0] and _servo_move(fast)[0]
    assert fast.rb.steps < .8 * slow.rb.steps
    assert all(d <= .005000001 for z, d in fast.rb.commands if z <= .022 or .088 - z <= .018)
    assert max(d for z, d in slow.rb.commands) == pytest.approx(.005)
    assert max(d for z, d in fast.rb.commands) > .01
    assert fast.rb.position[2] == pytest.approx(.088, abs=.002)


def test_turbo_adaptive_descent_slows_for_payload_near_table():
    m = _turbo_servo(["contact_fast"])
    m.rb.position[2] = .090
    # Payload extends 25 mm below the sampled fingers; both approach the table.
    ck = m._contact_checker()
    ck.attached = SimpleNamespace(pts_site=np.array([[0., 0., -.025]]))
    m._contact_checker = lambda: ck
    ok, _, _ = m._contact(dict(skill="move_to_pose"), np.eye(3), np.array([0., 0., .015]), None)
    assert ok
    assert any(z - .025 <= .022 and z - .015 > .018 for z, d in m.rb.commands)
    assert all(d <= .005000001 for z, d in m.rb.commands if z - .025 <= .022)
    assert any(d > .01 for _, d in m.rb.commands)


def test_turbo_preserves_obstacle_and_25n_force_interruptions():
    m = _turbo_servo(["contact_fast"], wall=.048)
    ok, reason, info = _servo_move(m)
    assert not ok and reason == "obstacle_clearance" and info["body"] == "plane_arm"
    assert m.rb.position[2] < .048 - .008
    m = _turbo_servo(["contact_fast"], jump_at=1)
    ok, reason, _ = _servo_move(m)
    assert not ok and reason == "wrist_force_jump" and m.rb.steps == 1


@pytest.mark.parametrize("opening,command,min_fast,min_slow",
                         [(.08, "open", 4, 8), (.014, "close", 6, 12), (.001, "close", 6, 12)])
def test_turbo_gripper_convergence(opening, command, min_fast, min_slow):
    fast = _turbo_servo(["fast_grip"], opening)
    slow = _turbo_servo([], opening)
    for m, expected in [(fast, min_fast), (slow, min_slow)]:
        ok, why, _ = m._contact(dict(skill="set_gripper", gripper=command), *m.rb.eef_pose(), "can")
        assert ok and why == "stable_gap" and m.rb.steps == expected
        if command == "close" and opening > .002:
            assert m.gap_floor == pytest.approx(opening)


def test_turbo_batch_anchor_survives_contact_close_and_open_until_handoff():
    pose = np.array([0., 0., .2])
    chamber = {"a": {"xyz_m": list(pose)}, "plate": {"xyz_m": list(pose + [.02, 0., 0.]), "query": "plate"}}
    approach = dict(skill="move_to_pose", anchor_id="a", offset_xyz_m=[0., 0., 0.], profile="contact", gripper="keep")
    move = dict(id="s1", object="can", candidates=[approach])
    close = dict(id="s2", object="can", candidates=[dict(skill="set_gripper", gripper="close")])
    release = dict(id="s3", object="can", candidates=[dict(skill="set_gripper", gripper="open")])
    rig = SimpleNamespace(execute=lambda segment: dict(ok=True, reason="arrived", actions=1, candidate=0))
    batch = BatchGrasps()

    for segment in (move, close, move, release):
        result = execute_turbo_segment(rig, segment, chamber, [])
        assert result["ok"]
        batch.observe(result, segment, chamber, .016, pose, local_grasp=True)
        if segment is close:
            assert result["local_nonempty_grasp"]
        assert set(chamber) == {"a", "plate"}
    assert batch.handoff(chamber) == ["a"] and list(chamber) == ["plate"]
    assert batch.handoff(chamber) == []


def test_turbo_empty_grasp_and_static_release():
    batch = BatchGrasps()
    pose = np.zeros(3)
    chamber = {"static": {"xyz_m": list(pose), "query": "dish"}}
    close = dict(object="can", candidates=[dict(skill="set_gripper", gripper="close")])
    result = dict(ok=True, reason="stable_gap", candidate=0)
    batch.observe(result, close, chamber, .002, pose, local_grasp=True)
    assert not result["ok"] and result["reason"] == "empty_grasp"
    assert batch.handoff(chamber) == []
    result.update(ok=True, reason="stable_gap")
    batch.observe(result, close, chamber, .0015, pose, local_grasp=False)
    assert result["ok"]
    close["candidates"][0]["gripper"] = "open"
    batch.observe(result, close, chamber, .082, pose, local_grasp=True)
    assert batch.handoff(chamber) == [] and "static" in chamber


@pytest.mark.parametrize("opening,expected_ops", [(.0015, ["close"]), (.012, ["close", "wait"])])
def test_turbo_loop_gates_next_operation_on_actual_stable_opening(monkeypatch, opening, expected_ops):
    from atrace import v3_turbo_trace as runner, v3_turbo_protocol as protocol_module

    executed, handoffs = [], []
    frame = SimpleNamespace(step=0)
    h = SimpleNamespace(turbo_parts={"dsl", "local_grasp"}, elapsed=lambda: 0., max_wall_s=600,
                        astra=SimpleNamespace(calls=[]), rb=SimpleNamespace(steps=0, finger_opening=lambda: opening),
                        timing={}, ledger=[], capture=lambda cam: frame, log=lambda *args, **kw: None)

    class ScriptedProtocol:
        def __init__(self, h):
            self.active_anchors = {}

        def measured_pose(self):
            return [0., 0., 0., 1., 0., 0., 0., 0.]

        def request(self, head, wrist, context):
            h.astra.calls.append(True)
            if len(h.astra.calls) == 2:
                handoffs.append(context["feedback"])
                return dict(status="finish")
            ops = []
            for name, skill, grip in [("close", "set_gripper", "close"), ("wait", "wait", "keep")]:
                ops.append(dict(id=name, object="can", checkpoint="none", checkpoint_object=None,
                                candidates=[dict(skill=skill, profile="contact", gripper=grip)]))
            return dict(status="execute", measurements=[], obstacle_map=None, segments=ops)

    class ScriptedMotion:
        gripper_command = "open"
        def __init__(self, *args):
            pass

        def observe(self, *frames):
            pass

        def set_obstacles(self, snapshot):
            pass

        def execute(self, op):
            executed.append(op["id"])
            h.rb.steps += 6 if op["id"] == "close" else 1
            return dict(ok=True, candidate=0, actions=6 if op["id"] == "close" else 1, reason="stable_gap")

    monkeypatch.setattr(protocol_module, "V3TurboProtocol", ScriptedProtocol)
    monkeypatch.setattr(runner, "V3TurboMotion", ScriptedMotion)
    assert runner.run_v3_turbo(h, frame, frame) == "finished" and executed == expected_ops
    if opening <= .002:
        assert handoffs[0]["reason"] == "empty_grasp" and handoffs[0]["remaining_segment_ids"] == ["wait"]
    else:
        assert handoffs[0]["reason"] == "batch_complete"


def test_turbo_unnamed_close_at_prior_release_keeps_dish_and_expires_new_pick():
    batch = BatchGrasps()
    position = np.zeros(3)
    table = {"first": {"xyz_m": [0., 0., 0.]}, "dish": {"xyz_m": [.2, 0., 0.]},
             "second": {"xyz_m": [.21, 0., 0.]}}
    def observed(skill, gripper="keep", anchor=None):
        candidate = dict(skill=skill, gripper=gripper, anchor_id=anchor)
        batch.observe(dict(ok=True, candidate=0), dict(object=None, candidates=[candidate]),
                      table, .018, position, local_grasp=True)
    observed("move_to_pose", anchor="first")
    observed("set_gripper", "close")
    position[0] = .2
    observed("move_to_pose", anchor="dish")
    observed("set_gripper", "open")
    assert batch.handoff(table) == ["first"] and table["dish"]["release_target"]
    # Metric approach to a second object on the dish; close carries no obj label.
    observed("move_to_pose")
    observed("set_gripper", "close")
    assert batch.handoff(table) == ["second"] and "dish" in table


def test_turbo_sustained_constraint_caps_lead_from_measured_site():
    m = _turbo_servo(["contact_fast"])
    rb = m.rb
    rb.position[2] = .04
    rb.wrench = lambda: (np.array([0., 0., 3. if rb.steps else 0.]), np.zeros(3))
    ok, why, _ = m._contact(dict(skill="move_to_pose"), np.eye(3), rb.position + [0., 0., .074], None)
    assert ok and why == "arrived"
    assert len(rb.commands) > 25
    assert max(dist for _, dist in rb.commands[2:]) <= .0050000001


def test_turbo_exact_lru_is_per_solve_bit_identical_and_bounded():
    from traceplan.scene import PlanExactCache, exact_distance
    geometry = dict(box=0., held=0.)
    points = np.array([[.1, .2, .3], [.4, .5, .6]])
    calls = []
    def provider(p, exclude, unknown):
        calls.append((tuple(exclude), unknown))
        return p[:, 0] - geometry["box"] - geometry["held"] + len(exclude) + float(unknown)
    snap = SimpleNamespace(exact=provider)
    cache = PlanExactCache(snap, max_entries=2, max_bytes=128)
    local = cache.snapshot()
    first = exact_distance(local, points)
    first[0] = -900.
    np.testing.assert_array_equal(exact_distance(local, points.copy()), points[:,0])
    changed = points.copy()
    changed[0,0] = np.nextafter(changed[0,0], 1.)
    assert exact_distance(local, changed)[0] != points[0,0]
    assert cache.hits == 1 and cache.misses == 2
    np.testing.assert_array_equal(exact_distance(local, points, ("cup",)), points[:,0]+1)
    np.testing.assert_array_equal(exact_distance(local, points, ("cup",), True), points[:,0]+2)
    assert len(cache.cache) == 2 and cache.bytes == 128
    exact_distance(local, points)
    assert cache.misses == 5  # evicted by the two other fields
    exact_distance(local, np.zeros((5,3)))  # oversized request bypass
    assert len(cache.cache) == 2 and cache.bytes == 128
    geometry.update(box=.02, held=.04)
    next_solve = PlanExactCache(snap).snapshot()
    np.testing.assert_array_equal(exact_distance(next_solve, points), points[:,0]-.02-.04)
    assert snap.exact is provider and local._trace_cache is next_solve._trace_cache


def test_turbo_dedup_keeps_first_and_independent_orientations():
    import numpy as np
    from atrace.geometry import rotvec_to_mat
    from atrace.v3_turbo_planning import deduplicate_goals

    xyz, R = np.array([.2, .1, .8]), np.eye(3)
    goals = [(3, R, xyz), (7, rotvec_to_mat(np.array([0., 0., .019])), xyz + [0., .001, 0.]),
             (8, R, xyz + [.0021, 0., 0.]), (9, rotvec_to_mat(np.array([.021, 0., 0.])), xyz)]
    assert [g[0] for g in deduplicate_goals(goals)] == [3, 8, 9]


def test_turbo_seed_deadline_covers_blocked_direct_and_lift():
    import signal
    from time import perf_counter, sleep
    from types import SimpleNamespace
    import numpy as np
    import torch
    from atrace.motion import Planner
    from atrace.v3_turbo_planning import _bounded_add_seeds

    rm = SimpleNamespace(limits=np.tile([-2., 2.], (7, 1)), full_q=lambda q, finger: q,
                         site_pose=lambda q: (np.tile(np.eye(3), (len(q), 1, 1)), np.zeros((len(q), 3))))
    ck = SimpleNamespace(rm=rm, clearance=lambda *args: {"arm": np.array([0.])},
                         near=SimpleNamespace(_struct={"previous": 1}))

    def blocked(q, *args):
        sleep(.015)
        return np.zeros(len(q), bool), {"arm": np.full(len(q), -1.)}

    ck.ok = blocked
    # A slow SDK call in the lift stage (which the old RRT-only budget didn't cover).
    def slow_ik(*args, **kwargs):
        assert "deadline" in kwargs
        with torch.inference_mode():
            sleep(3)
        return np.empty((0, 7))
    rm.solve_ik = slow_ik
    rows = []
    source = Planner(ck)
    h = SimpleNamespace(planner=source, rb=SimpleNamespace(q=lambda: np.zeros(9)),
                        rm=rm, timing={}, log=lambda ev, **fields: rows.append(fields),
                        _lift_heights=lambda *args: [.4])
    end = SimpleNamespace(q=np.ones(7))
    handler = signal.getsignal(signal.SIGALRM)
    grad, inference = torch.is_grad_enabled(), torch.is_inference_mode_enabled()
    t = perf_counter()
    _bounded_add_seeds(SimpleNamespace(h=h), [end], .04, None, False)
    elapsed = perf_counter()-t
    assert elapsed < 1.3 and rows[-1]["how"] == "seed_deadline" and not rows[-1]["ok"]
    assert signal.getsignal(signal.SIGALRM) == handler and signal.getitimer(signal.ITIMER_REAL)[0] == 0.
    assert source.relax is None and source.goal_relax is None
    assert (torch.is_grad_enabled(), torch.is_inference_mode_enabled()) == (grad, inference)
    assert ck.near._struct == {"previous": 1}


def test_turbo_esdf_device_matches_checker_everywhere():
    from types import SimpleNamespace
    import numpy as np
    import pytest
    import torch
    from atrace.perception import SceneMap, FREE, UNKNOWN, OCC
    from atrace.v3_trace import _BoxChecker
    from atrace.v3_turbo_planning import DeviceESDF

    if not torch.cuda.is_available():
        pytest.skip("GPU ESDF consistency needs CUDA")
    rng = np.random.default_rng(207)
    m = SceneMap([-.4, -.25, -.1], [.4, .25, .4], res=.02)
    m.state.fill(FREE)
    m.state[8:20, 6:9, 2:14] = OCC
    m.label[8:14, 6:9, 2:14] = 3
    m.state[-6:, 11:, 8:] = UNKNOWN
    m.cloud = m.centers[(m.state.ravel() == OCC)][::5].copy()
    m._touch()
    box = _BoxChecker(SimpleNamespace(points=SimpleNamespace(group=np.array([], int), radius=np.array([]))), m)
    box.boxes = [(np.array([-.07,-.06,.04]), np.array([.06,.08,.18]))]
    box.free_near = [(np.array([[.3,.1,.17]]), .045, True)]
    faces = m.lo + rng.integers(-1, np.array(m.shape)+2, (500,3)) * m.res
    points = np.vstack([rng.uniform(m.lo-.07, m.hi+.07, (3500,3)), faces,
                        np.nextafter(faces, -np.inf), np.nextafter(faces, np.inf), m.lo, m.hi])
    options = [(exclude, unknown, exact) for exclude in ((), (3,)) for unknown in (True, False)
               for exact in (True, False)]
    cpu = [box.point_clearance(points, ex, exact=exact, unknown=unknown) for ex, unknown, exact in options]
    m.device_esdf = DeviceESDF("cuda:0")
    for expected, (ex, unknown, exact) in zip(cpu, options):
        gpu = box.point_clearance(points, ex, exact=exact, unknown=unknown)
        np.testing.assert_array_equal(gpu, expected)
    old = m.device_esdf.field(m, (), False)
    assert old.is_cuda and old.dtype == torch.float32
    m._touch()
    assert m.device_esdf.field(m, (), False) is old
    m.state[10, 10, 10] = OCC
    m.finalize()
    new = m.device_esdf.field(m, (), False)
    assert new is not old and new[10, 10, 10].item() == 0.


def test_turbo_ik_reuse_checks_slack_pose_and_request_identity():
    import numpy as np
    from types import SimpleNamespace
    from atrace.v3_turbo_planning import _reuse_ik

    rm = SimpleNamespace(limits=np.tile([-2., 2.], (7, 1)), full_q=lambda q, finger: q,
                         site_pose=lambda q: (np.eye(3)[None], np.zeros((1, 3))))
    calls = []
    def fallback(R, p, q):
        calls.append(p.copy())
        return False, None
    check = _reuse_ik(fallback, rm, .04)
    q, R, p = np.zeros(7), np.eye(3), np.zeros(3)
    assert check(R, p, q)[0] and not calls
    assert not check(R, p + .02, q)[0]
    assert not check(R, p + .02, q)[0] and len(calls) == 1
    assert not check(R, p, q + 1.95)[0] and len(calls) == 2


def test_turbo_trace_replay_dump_switch(tmp_path):
    from types import SimpleNamespace
    from traceplan.service import TraceService
    from traceplan.contract import TraceRequest, TraceResponse
    from unittest.mock import MagicMock
    import numpy as np
    import json

    fields = dict(request_id="r01", scene_version=1, seed=7, budget_ms=2000, start_R=np.eye(3),
                  start_p=np.zeros(3), start_q=np.zeros(7), finger=.04, holding=None,
                  ends=[], terms=[], bodies=None, margins={}, limits={})
    req = TraceRequest(**fields)
    resp = TraceResponse("r01", "no_path")
    snap = SimpleNamespace(version=1, save=MagicMock())
    svc = TraceService({"dump_replay": False}, tmp_path)
    svc._log(req, snap, resp)
    assert {p.name for p in tmp_path.iterdir()} == {"trace.jsonl"}
    assert json.loads((tmp_path/"trace.jsonl").read_text())["response"]["result"] == "no_path"
    snap.save.assert_not_called()
    svc.cfg["dump_replay"] = True
    svc._log(req, snap, resp)
    snap.save.assert_called_once_with(tmp_path/"snapshots/v1.npz")
    assert (tmp_path/"req_r01.pkl").is_file()


@pytest.mark.parametrize("requested, replies, sent, effective", [
    ("default", ["default"], ["default"], "default"),
    ("fast", ["priority"], ["priority"], "priority"),
    ("fast", ["default"], ["priority"], "default"),
    ("fast", [400, "fast"], ["priority", "fast"], "fast"),
    ("fast", [400, 400, "default"], ["priority", "fast", "default"], "default"),
])
def test_turbo_subscription_tier(tmp_path, monkeypatch, requested, replies, sent, effective):
    seen = []
    stream = iter(replies)
    def send(req, timeout):
        tier = json.loads(req.data)["service_tier"]
        seen.append(tier)
        reply = next(stream)
        if reply == 400:
            error = {"error": {"message": "Unsupported value", "param": "service_tier"}}
            raise HTTPError(req.full_url, 400, "Bad request", {}, io.BytesIO(json.dumps(error).encode()))
        events = [{"type": "response.output_text.delta", "delta": "{}"}, {"type": "response.completed",
            "response": {"service_tier": reply, "output": [{"type": "message", "content": [
                {"type": "output_text", "text": "{}"}]}]}}]
        return io.BytesIO(b"".join(b"data: " + json.dumps(e).encode() + b"\n\n" for e in events))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.setattr(turbo_llm, "SubscriptionCredentials", lambda _: SimpleNamespace(
        access_token=lambda: "mock", status=lambda: {"selected_profile": "fixture"}))
    monkeypatch.setattr(turbo_llm, "build_opener", lambda *_: SimpleNamespace(open=send))
    def call():
        client = turbo_llm.AstraClient(tmp_path / "model", service_tier=requested, retries=0)
        return client.call("mock", "", [], {})
    result, rec = call()
    assert seen == sent and rec["effective_service_tier"] == effective
    assert rec["requested_service_tier"] == requested and rec["sent_service_tier"] == sent[-1]
    assert result == {} and rec["request_ttft_s"] >= rec["first_text_s"] >= 0
    assert json.loads(next((tmp_path / "model").glob("*.request.json")).read_text())["service_tier"] == sent[-1]
    if requested == "fast":
        stream = iter([effective])
        call()
        assert seen == [*sent, effective]


def test_turbo_tier_unrelated_400():
    from atrace.service_tier import unsupported_tier
    assert not unsupported_tier(400, {"param": "text.format", "code": "invalid_json_schema"})
    assert not unsupported_tier(403, {"param": "service_tier"})


def test_turbo_kinematics_preserves_fk_and_jacobian_for_batched_and_single_queries():
    import mujoco
    from atrace.robot_model import RobotModel
    from atrace.v3_turbo_kinematics import install_kinematics

    rng = np.random.default_rng(517)
    robot = RobotModel.__new__(RobotModel)
    robot.bodies = list(range(10))
    robot.parent = np.array([-1, 0, 1, 2, 3, 4, 5, 6, 7, 7])
    robot.root_R, robot.root_p = rot_z(.7), np.array([.1, .5, -.2])
    robot.local_R = np.stack([rot_z(angle) for angle in rng.normal(size=10)])
    robot.local_p = rng.normal(size=(10, 3)) * .2
    robot.joint_of_body = [None]
    for index in range(9):
        axis = rng.normal(size=3)
        kind = mujoco.mjtJoint.mjJNT_HINGE if index < 7 else mujoco.mjtJoint.mjJNT_SLIDE
        robot.joint_of_body.append((kind, axis / np.linalg.norm(axis), rng.normal(size=3) * .02, index))
    robot.arm_body_of_joint = list(range(1, 8))
    robot.site_body, robot.site_R, robot.site_p = 7, rot_z(-.3), np.array([.01, .03, .11])
    fk, jacobian = robot.fk, robot.jacobian
    install_kinematics(robot)
    configurations = rng.uniform(-1., 1., (33, 9))
    for joints in (configurations[0], configurations, configurations[::3, :7]):
        R, p = fk(joints)
        Rt, pt = robot.fk(joints)
        np.testing.assert_allclose(Rt, R, atol=1e-13, rtol=0)
        np.testing.assert_allclose(pt, p, atol=1e-13, rtol=0)
        np.testing.assert_allclose(robot.jacobian(joints), jacobian(joints, R, p), atol=1e-13, rtol=0)


def test_plan_callbacks_use_exact_state_and_only_the_immediate_seeded_retry():
    from atrace.v3_turbo_retry import RetryCache
    cache = RetryCache()
    scene = object()
    request = SimpleNamespace(mode="straight", holding=None, start_q=np.zeros(7),
                              start_R=np.eye(3), start_p=np.zeros(3))
    seen = []
    def query(*args):
        seen.append(args)
        return {"value": np.array([len(seen)])}
    args = (np.eye(3)[None], np.zeros((1, 3)), np.array([0.]), np.zeros((1, 7)))
    arm, _ = cache.callbacks(request, scene, .04, query, query)
    arm(*args)["value"][:] = -1
    request.mode = "trace"
    cache.following_straight = True
    arm, _ = cache.callbacks(request, scene, .04, query, query)
    assert arm(*args)["value"].item() == 1 and len(seen) == 1
    changed = (*args[:-1], args[-1].copy())
    changed[-1][0, 0] = np.nextafter(0., 1.)
    assert arm(*changed)["value"].item() == 2
    for target, finger, immediate in ((object(), .04, True), (scene, .03, True), (scene, .04, False)):
        request.mode = "straight"
        arm, _ = cache.callbacks(request, scene, .04, query, query)
        arm(*args)
        n = len(seen)
        request.mode = "trace"
        cache.following_straight = immediate
        arm, _ = cache.callbacks(request, target, finger, query, query)
        assert arm(*args)["value"].item() == n + 1


def test_sliding_end_tries_local_ik_with_native_posture_and_pose_guards():
    from atrace.v3_turbo_planning import _reuse_ik
    q = np.zeros(7)
    rm = SimpleNamespace(limits=np.tile([-1., 1.], (7, 1)), full_q=lambda q, finger: q,
                         site_pose=lambda q: (np.eye(3)[None], np.array([[0., 0., .6]])))
    fallback = []
    def exhaustive(R, p, start):
        fallback.append(p.copy())
        return True, start
    for valid, solution, error, expected in ((True, .3*q + .1, .0009, True),
                                             (True, q + .98, .0009, False),
                                             (True, q + .1, .0015, False), (False, q + .1, 0., False)):
        rm.ik = lambda *args, **kw: (solution[None], np.array([valid]), np.array([error]), np.zeros(1))
        n = len(fallback)
        ok, posture = _reuse_ik(exhaustive, rm, .04)(np.eye(3), np.array([0., 0., .62]), q)
        assert ok and len(fallback) == n + int(not expected)
        np.testing.assert_array_equal(posture, solution if expected else q)
