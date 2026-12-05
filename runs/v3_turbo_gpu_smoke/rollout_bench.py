"""Measure 32 deterministic whole-arm rollouts from the repository root (OPENBLAS_NUM_THREADS=1)."""
import json
from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation

from atrace.body import ControllerModel
from atrace.v3_turbo_kinematics import install_kinematics
from atrace.v3_turbo_rollout import install_fused_rollout, warm_rollout


def probe():
    from xml.etree import ElementTree
    import mujoco
    from robosuite.models.grippers import gripper_factory
    from robosuite.models.robots.manipulators.panda_robot import Panda
    from atrace.robot_model import RobotModel

    model = Panda()
    model.add_gripper(gripper_factory("PandaGripper", idn=0))
    xml = ElementTree.fromstring(model.get_xml())
    compiler = xml.find("compiler")
    if compiler is None:
        compiler = ElementTree.SubElement(xml, "compiler")
    compiler.set("angle", "radian")
    model = mujoco.MjModel.from_xml_string(ElementTree.tostring(xml, encoding="unicode"))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    panda = RobotModel(model, data)
    base = ControllerModel(panda)
    cases = []
    q0 = np.array([0., -.25, -.003, -2.2, -.003, 1.9, .78])
    rng = np.random.default_rng(1971)
    for i in range(32):
        start = np.clip(q0 + rng.normal(0, .35, 7), base.lo, base.hi)
        q_ref = np.linspace(start, np.clip(start + rng.uniform(-.6, .6, 7), base.lo, base.hi), 128)
        R, p = panda.site_pose(panda.full_q(q_ref))
        if i % 2:
            R = Rotation.from_rotvec(rng.normal(0, .3, 3)).as_matrix() @ R
            p += np.linspace(0, .1, 128)[:, None]
        cases.append((start, R, p, q_ref))

    def bench(c):
        times, vals = [], []
        for case in cases:
            t = perf_counter()
            vals.append(c.rollout(*case))
            times.append((perf_counter() - t) * 1000)
        return vals, np.array(times)

    t = perf_counter()
    warm_rollout()
    report = dict(robot="robosuite Panda/PandaGripper", samples=128, cases=len(cases), warmup_s=perf_counter() - t)
    for name in ("numpy_fk", "turbo_fk"):
        cm = ControllerModel(panda)
        if name == "turbo_fk":
            install_kinematics(panda)
        reference, ref_times = bench(cm)
        install_fused_rollout(cm)
        kernel = cm._fused_rollout
        fallback = []
        def record(*a):
            result = kernel(*a)
            fallback.append(result is None)
            return result
        cm._fused_rollout = record
        after, new_times = bench(cm)
        fast = ~np.array(fallback)
        errors = np.max([[np.max(np.abs(u - v)) for u, v in zip(ref, new)]
                         for ref, new in zip(reference, after)], axis=0)
        assert max(errors) <= 1e-12, errors
        report[name] = dict(max_abs_error_Q_ep_er=errors.tolist(), fallback_count=sum(fallback),
                            original_median_ms=np.median(ref_times), fused_median_ms=np.median(new_times),
                            common_original_ms=np.median(ref_times[fast]), common_fused_ms=np.median(new_times[fast]),
                            original_total_s=sum(ref_times) / 1000, fused_total_s=sum(new_times) / 1000)
    return report


if __name__ == '__main__':
    print(json.dumps(probe(), indent=2))
