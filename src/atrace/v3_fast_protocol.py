"""Optional same-frame symbolic motion targets and aligned depth inputs for Astra."""
from __future__ import annotations

from copy import deepcopy
from importlib import import_module
import json

import numpy as np

from . import v3_protocol as v3
from .llm import image_part, text_part
from .v3_fast_depth import render_aligned_depth_validity

_wire = import_module(f"{v3._pkg}.foundation_vision_harness_V3.protocol")
ProtocolRepairError = v3.ProtocolRepairError
DEFAULT_FAST_PARTS = "anchors,backoff,depth_vis"
_PARTS = frozenset(DEFAULT_FAST_PARTS.split(","))

# Keep the archived instructions intact. The addendum names the superseded rules.
INSTRUCTIONS = v3.INSTRUCTIONS + """
Fast protocol update: the following rules supersede the execute/measure and xyz_m
restrictions above. Prefer status="execute" with both measurements (0-8) and
segments (1-24) when visible surface points determine the next motion. The
harness measures first using the exact RGB-D pair you just saw, then executes
in this same turn. For example, request kind="point", query=null at the material
pixels for the grasp and placement surfaces. A separate status="measure" is
only needed when the returned evidence changes which action you will choose.

Every motion candidate includes anchor_id, offset_xyz_m and xyz_m. To bind a
visible surface point, use skill="move_to_pose", anchor_id="<point id>",
offset_xyz_m=[dx,dy,dz], xyz_m=null. The world grip_site target equals the
calibrated point_world_m plus this world-axis offset (each axis within 0.50 m).
Aim for the grip_site pose you need, accounting for where the selected surface
lies relative to the desired grasp/placement. Reference a point in this response
or an existing id in capabilities.active_anchors. Reuse static destinations
across turns. A fresh measurement for an id replaces the old one, even on
failure. Nearby anchors expire after gripper changes or contact. If no candidate
can resolve, execution pauses for a new pixel. For all ordinary metric motions,
supply xyz_m as before and set anchor_id=null, offset_xyz_m=null. Grip and wait
keep their original compact forms.
"""


def parse_fast_parts(value=DEFAULT_FAST_PARTS) -> frozenset[str]:
    """Parse a comma-separated subset; an empty string or 'none' disables all parts."""
    if value is None:
        return _PARTS
    if isinstance(value, str):
        if value.strip() in ("", "none"):
            return frozenset()
        value = value.split(",")
    names = frozenset(part.strip() for part in value)
    unknown = names - _PARTS
    if unknown:
        raise ValueError(f"unknown fast part(s) {sorted(unknown)}; choose from {DEFAULT_FAST_PARTS}")
    return names


def harness_schema(*, anchors=True):
    schema = v3.harness_schema()
    if anchors:
        segment = schema["properties"]["segments"]["items"]["properties"]
        motion = segment["candidates"]["items"]["anyOf"][0]
        props = motion["properties"]
        props.update(xyz_m=_wire._nullable(props["xyz_m"]),
                     anchor_id=_wire._nullable(_wire._string(64)),
                     offset_xyz_m=_wire._nullable(_wire._vector(3)))
        motion["required"] = list(props)
    return schema


def validate_contract(data, *, frame_id=None, image_shape=None, active_anchors=None, anchors=True):
    """Validate the entire batch before executing or registering any measurement."""
    frame = dict(frame_id=frame_id, image_shape=image_shape)
    if not anchors:
        return v3.validate_contract(data, **frame)
    try:
        _wire._conform(data, harness_schema())
        if data["status"] != "execute":
            return v3.validate_contract(data, **frame)

        # Let the native validator bind frames, validate regions, routes, candidate
        # families, profiles and quaternions. Its two statuses are validated separately.
        measurements = []
        if data["measurements"]:
            measurement_only = {**data, "status": "measure", "obstacle_map": None, "segments": []}
            measurements = v3.validate_contract(measurement_only, **frame)["measurements"]
        declared = {m["id"]: m["kind"] for m in measurements}
        available = {key for key, value in (active_anchors or {}).items() if not value.get("stale")}
        available.difference_update(declared)
        available.update(key for key, kind in declared.items() if kind == "point")

        execution = {**data, "segments": deepcopy(data["segments"]), "measurements": []}
        for segment in execution["segments"]:
            for c in segment["candidates"]:
                if "anchor_id" not in c:  # compact open, close and wait
                    continue
                anchor, offset = c.pop("anchor_id"), c.pop("offset_xyz_m")
                if anchor is None:
                    if c["xyz_m"] is None or offset is not None:
                        raise ValueError("metric motion requires xyz_m and null offset_xyz_m")
                    continue
                if c["skill"] != "move_to_pose" or c["xyz_m"] is not None or offset is None:
                    raise ValueError("an anchored move_to_pose requires null xyz_m and a world offset_xyz_m")
                if any(abs(axis) > .50 for axis in offset):
                    raise ValueError("each anchor offset must be within 0.50 m")
                if anchor not in available:
                    raise ValueError(f"unknown or inactive point anchor {anchor!r}")
                # The offset is already a finite 3-vector. An absolute move has no
                # translation limit until segment entry. Restore its symbol below.
                c["xyz_m"] = offset

        result = v3.validate_contract(execution, **frame)
        for raw, segment in zip(data["segments"], result["segments"]):
            for original, normalized in zip(raw["candidates"], segment["candidates"]):
                if "anchor_id" in original:
                    normalized.update(anchor_id=original["anchor_id"],
                                      offset_xyz_m=deepcopy(original["offset_xyz_m"]))
                    if original["anchor_id"] is not None:
                        normalized["xyz_m"] = None
        result["measurements"] = measurements
        return result
    except ProtocolRepairError as exc:
        # Include the original proposal (with symbolic targets) in repair evidence.
        raise ProtocolRepairError(str(exc), data) from None
    except (ValueError, TypeError, KeyError, OverflowError) as exc:
        raise ProtocolRepairError(f"V3 fast contract: {exc}", data) from None


class V3FastProtocol(v3.V3Protocol):
    def __init__(self, harness, fast_parts=None):
        super().__init__(harness)
        self.fast_parts = parse_fast_parts(getattr(harness, "fast_parts", None) if fast_parts is None
                                           else fast_parts)
        self.active_anchors = {}

    def request(self, head, wrist, context):
        anchors, depth_vis = "anchors" in self.fast_parts, "depth_vis" in self.fast_parts
        if not (anchors or depth_vis):
            return super().request(head, wrist, context)
        if head.step != wrist.step or head.step != self.rb.steps or not np.array_equal(head.q, wrist.q):
            raise ValueError("V3 RGB views and proprioception must refer to one robot state")
        if set(context) - v3.native.CONTEXT_KEYS:
            raise ValueError(f"unexpected V3 context keys: {set(context) - v3.native.CONTEXT_KEYS}")
        step = int(head.step)
        current = v3.native._public({**context, "task_prompt": self.h.instruction, "step": step,
            "frame_id": step, "gripper_command": "close" if self.rb.grip_cmd > 0 else "open",
            "capabilities": self._capabilities()})
        if anchors:
            # IDs are arbitrary model-supplied strings. Project only the two public
            # fields so IDs like "reward" cannot be mistaken for evaluator fields.
            current["capabilities"]["active_anchors"] = {
                key: {"xyz_m": list(entry["xyz_m"]), "frame_id": int(entry["frame_id"])}
                for key, entry in self.active_anchors.items() if not entry.get("stale")}
        fields = {"request": "harness", "task": self.h.instruction, "step": step, "frame_id": step,
            "robot_pose_wxyz": self.measured_pose(head.q), "finger_joints_m": head.q[7:9].tolist(),
            "joint_position_rad": head.q[:7].tolist(), "joint_velocity_rad_s": self.rb.joint_vel()[:7].tolist(),
            "geometry": self._calibration(head, wrist), "context": current}
        content = [text_part(json.dumps(fields, ensure_ascii=False, allow_nan=False, separators=(",", ":")))]
        for label, frame in (("External", head), ("Wrist", wrist)):
            content.extend((text_part(f"{label} upright RGB, frame {step}, observation step {step}"),
                            image_part(frame.rgb)))
            if depth_vis:
                depth_image, stats = render_aligned_depth_validity(frame)
                legend = (f"{label} aligned depth & anchor-validity map, frame {step} "
                          f"(same 512x512 (u,v) as {label} RGB: colored=valid scene depth "
                          f"[{stats['d_min_m']:.2f}m near .. {stats['d_max_m']:.2f}m far], black=invalid depth, "
                          "dark-gray=robot/held occlusion; pick colored pixels only for point measurements)")
                content.extend((text_part(legend), image_part(depth_image, detail="high")))
        self.h.log("v3_request", frame_id=step, history_contracts=len(self.history),
                   calibration=v3.geometry.GEOMETRY_VERSION,
                   wrist_pose_source=fields["geometry"]["cameras"]["wrist"]["pose_source"],
                   robot_pose_wxyz=fields["robot_pose_wxyz"])
        raw, _ = self.h.astra.call(v3.FORMAT_NAME, INSTRUCTIONS if anchors else v3.INSTRUCTIONS,
                                   content, harness_schema(anchors=anchors), effort="high",
                                   history=list(self.history))
        answer = validate_contract(raw, frame_id=step, image_shape=head.rgb.shape[:2],
                                   active_anchors=self.active_anchors, anchors=anchors)
        summary = {"historical_contract_frame": step, "status": answer["status"], "why": answer["why"][:240],
            "segments": [{k: s[k] for k in ("id", "object", "checkpoint")} |
                         {"skill": s["candidates"][0]["skill"], "candidate_count": len(s["candidates"])}
                         for s in answer["segments"]],
            "measurement_intents": [{k: m[k] for k in ("id", "kind", "query", "view", "frame_id")}
                                    for m in answer["measurements"]]}
        self.history.append({"role": "assistant", "content": json.dumps(summary, ensure_ascii=False)})
        return answer
