"""Parity of the fused whole-arm rollout and deadline-bounded joint seeds."""
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from atrace.body import ControllerModel
from atrace.motion import Planner, densify
from atrace.v3_turbo_planning import SeedPlanner, _SeedExpired
from atrace.v3_turbo_rollout import _so3_log, install_fused_rollout


@pytest.fixture(scope="module")
def panda():
    from xml.etree import ElementTree
    import mujoco
    from robosuite.models.grippers import gripper_factory
    from robosuite.models.robots.manipulators.panda_robot import Panda
    from atrace.robot_model import RobotModel

    robot = Panda()
    robot.add_gripper(gripper_factory("PandaGripper", idn=0))
    xml = ElementTree.fromstring(robot.get_xml())
    compiler = xml.find("compiler")
    if compiler is None:
        compiler = ElementTree.SubElement(xml, "compiler")
    compiler.set("angle", "radian")
    model = mujoco.MjModel.from_xml_string(ElementTree.tostring(xml, encoding="unicode"))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return RobotModel(model, data)


@pytest.mark.parametrize("samples,hard", [(1, False), (34, False), (128, False), (128, True)])
def test_fused_rollout_matches_original_on_panda(panda, samples, hard):
    cm = ControllerModel(panda)
    rng = np.random.default_rng(1971)
    q0 = np.array([0., -.25, -.003, -2.2, -.003, 1.9, .78])
    if hard:
        q0[0] = cm.rm.limits[0, 0] + .004  # low start margin permits a bounded retreat
    target = np.clip(q0 + rng.uniform(-.5, .5, 7), cm.lo, cm.hi)
    q_ref = np.linspace(q0, target, samples)
    R, p = panda.site_pose(panda.full_q(q_ref))
    if hard:
        p += np.linspace(0., .25, samples)[:, None]
        R = Rotation.from_rotvec([.51, .73, -.38]).as_matrix() @ R
    expected = cm.rollout(q0, R, p, q_ref)
    install_fused_rollout(cm)
    for value, reference in zip(cm.rollout(q0, R, p, q_ref), expected):
        np.testing.assert_allclose(value, reference, atol=1e-12, rtol=0)


def test_so3_log_with_small_angles_and_half_turns():
    rng = np.random.default_rng(9)
    for u in (np.array([1., 0., 0.]), np.array([0., -1., 0.]), rng.normal(size=3)):
        for angle in (0., 1e-15, 1e-6, .55, np.pi - 1e-12, np.pi, np.pi + 1e-12):
            R = Rotation.from_rotvec(u / np.linalg.norm(u) * angle).as_matrix()
            np.testing.assert_allclose(_so3_log(R), Rotation.from_matrix(R).as_rotvec(), atol=1e-14, rtol=0)
    # An exact zero quaternion scalar at a half-turn needs the lexicographic tie breaker.
    for v in np.eye(3):
        R = 2 * np.outer(v, v) - np.eye(3)
        np.testing.assert_allclose(_so3_log(R), Rotation.from_matrix(R).as_rotvec(), atol=1e-14, rtol=0)


def test_gpu_seed_keeps_dense_samples_and_aborts_after_slow_last_chunk():
    seen = []
    def ok(q, *args):
        seen.append(q.copy())
        return np.ones(len(q), bool), {"arm": np.ones(len(q))}
    checker = SimpleNamespace(rm=SimpleNamespace(limits=np.tile([-4., 4.], (7, 1))), ok=ok)
    planner = SeedPlanner(Planner(checker), perf_counter() + 2., gpu_trace=True)
    path = [np.full(7, -2.), np.full(7, 2.)]
    good, _, dense = planner.path_ok(path, {})
    assert good and max(map(len, seen)) == 64
    np.testing.assert_equal(np.concatenate(seen), densify(path))
    np.testing.assert_equal(dense, densify(path))

    def expired(q, *args):
        planner.deadline = perf_counter() - 1.
        return ok(q)
    planner.ck.ok = expired
    with pytest.raises(_SeedExpired):
        planner.path_ok([path[0]], {})
    assert planner.checked_path is None


def test_fused_rollout_recomputes_ill_conditioned_reach_on_reference_robot(panda):
    # An unreachable target near a kinematic singularity amplifies ulp-size arithmetic
    # differences across the sequential keyframes. This path diverged ~1e-5 rad in a
    # direct comparison before introducing the fallback.
    cm = ControllerModel(panda)
    start = np.array([.27438587, .03256749, -.39266564, -1.26199484, .07120587, 2.11323828, 1.06122027])
    target = start + [.32607468, .23515045, .10471575, .53758459, .35347453, -.08177738, -.51414598]
    offset = [.27693748, .34414147, -.2613404]
    q_ref = np.linspace(start, target, 128)
    R, p = panda.site_pose(panda.full_q(q_ref))
    R = Rotation.from_rotvec(offset).as_matrix() @ R
    p += np.linspace(0., .1, len(p))[:, None]
    expected = cm.rollout(start, R, p, q_ref)
    install_fused_rollout(cm)
    assert np.max(expected[1]) > .3
    for value, reference in zip(cm.rollout(start, R, p, q_ref), expected):
        np.testing.assert_array_equal(value, reference)
