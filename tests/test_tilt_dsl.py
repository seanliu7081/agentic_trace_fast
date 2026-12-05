import numpy as np
import pytest

from atrace import v3_turbo_protocol as protocol
from atrace.geometry import quat_wxyz_to_mat, rot_z


# Recorded reference and selected raw orientation tokens from revised T09/ep001.
DOWN = np.array([-6.2145492837357504e-21, .9999999895994074, .0001442261590620678, 2.189523425326609e-19])


def pose(token, parts="tilt_dsl"):
    raw = {"s": "exec", "why": "move", "meas": [], "ops": ["open", "T 0,0,.5 " + token], "boxes": None}
    result = protocol.compile_dsl(raw, frame_id=0, parts=parts, down0_hand_wxyz=DOWN)
    return np.asarray(result["segments"][1]["candidates"][0]["quaternion_wxyz"])


@pytest.mark.parametrize("yaw", [0, 23.5, -359, 450])
def test_zero_tilt_preserves_down(yaw):
    np.testing.assert_allclose(pose(f"tilt(13,0,{yaw})", "dsl"), pose(f"down{yaw}"), atol=1e-14)


@pytest.mark.parametrize("az,el", [(-90, 90), (0, 45), (90, 45), (135, 180), (450, 90)])
def test_tilt_site_axes(az, el):
    q = pose(f"tilt{az},{el}")
    a, e = np.deg2rad([az, el])
    site = quat_wxyz_to_mat(q) @ rot_z(-np.pi/2)
    np.testing.assert_allclose(site[:, 2], [np.sin(e)*np.cos(a), np.sin(e)*np.sin(a), -np.cos(e)], atol=2e-15)
    assert np.dot(q, DOWN) >= 0
    level_jaws = quat_wxyz_to_mat(pose("tilt90,60,89.98347289952342")) @ rot_z(-np.pi/2)
    np.testing.assert_allclose(np.abs(level_jaws[:, 0]), [1, 0, 0], atol=1e-14)


@pytest.mark.parametrize("token,err", [
    ("tilt90,-.01", "elevation"), ("tilt(90,181)", "elevation"), ("tilt90,nan", "finite"),
    ("tiltinf,90", "finite"), ("tilt90,0,1e999", "finite"), ("tilt90", "expected"),
    ("tilt((90,45))", "finite"), ("tilt0,90,0,0", "expected")])
def test_bad_tilt_localizes_operation(token, err):
    with pytest.raises(protocol.ProtocolRepairError, match=r"ops\[1\].*" + err):
        pose(token)


@pytest.mark.parametrize("angles, archived", [
    ("90,90,89.98347289952342", ".5,-.5,-.5,-.5"),
    ("90,65.76247933054961,89.98347289952342", "-.384,.594,.594,.384"),
    ("90,44.99993372559502,-.0165271004765762", ".382683,-.923880,0,0"),
    ("90,90,-.01652710047657868", "-.7071,.7071,0,0")])
def test_t09_archived_side_entry_orientation(angles, archived):
    raw = pose("q=" + archived)
    candidate = pose("tilt" + angles)
    np.testing.assert_allclose(candidate, np.sign(np.dot(raw, candidate)) * raw, atol=2e-15)


def test_new_preset_advertises_tilt_and_preserves_legacy_prompt():
    adapter = protocol.V3TurboProtocol.__new__(protocol.V3TurboProtocol)
    adapter.parts = protocol.parse_turbo_parts()
    assert "tiltAz" not in adapter._instructions()
    adapter.parts = protocol.parse_turbo_parts(protocol.GPU_TURBO_PARTS)
    instructions = adapter._instructions()
    assert "prefer down/tilt" not in instructions
    assert "Use vertical downYaw by default" in instructions
    assert "tiltAz,El,Yaw" in instructions
    assert {"gpu_trace", "dsl", "tilt_dsl"} <= adapter.parts
    with pytest.raises(protocol.ProtocolRepairError, match="unknown rotation"):
        pose("tilt90,45", parts="anchors")
