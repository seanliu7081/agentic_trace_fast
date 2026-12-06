"""Compile Astra's compact, frame-bound action language into the native V3 contract."""
from __future__ import annotations

import json
import math
import re

import numpy as np

from . import v3_fast_protocol as fast
from . import v3_protocol as v3
from .geometry import mat_to_quat_wxyz, quat_wxyz_to_mat, rot_z, rotvec_to_mat, top_down_rotation
from .llm import image_part, text_part
from .v3_fast_depth import render_aligned_depth_validity

ProtocolRepairError = v3.ProtocolRepairError
DEFAULT_TURBO_PARTS = "dsl,anchors,local_grasp,dedup_ends,seed_cap,no_trace_io,gpu_esdf,contact_fast,fast_grip"
GPU_TURBO_PARTS = DEFAULT_TURBO_PARTS + ",tilt_dsl,gpu_trace"
P22_GPU_PARTS = "p22_instructions,dsl,anchors,dedup_ends,no_trace_io,gpu_esdf,gpu_trace"
TURBO_PRESETS = {
    "v3_turbo": DEFAULT_TURBO_PARTS,
    "v3_turbo_gpu": GPU_TURBO_PARTS,
    "v3_p22_gpu": P22_GPU_PARTS,
}
_DEFAULTS = frozenset(DEFAULT_TURBO_PARTS.split(","))
_PARTS = _DEFAULTS | {"depth_vis", "backoff", "gpu_trace", "tilt_dsl", "p22_instructions"}
_STATUS = {"exec": "execute", "meas": "measure", "done": "finish", "block": "blocked"}
_CHECKPOINT = {"@obs": "observe", "@held": "held", "@rel": "released"}
_ID = r"[^\s:+@|,=\[\]]{1,64}"
_SUFFIX = re.compile(r"(?<!\S)(obj=|@(?:obs|held|rel)(?=\s|$))")
_NUM = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?\Z")

_DSL = """Control the Panda using current upright External/Wrist RGB, public geometry, proprioception and execution feedback. You select the contact strategy. Output only the compact schema. Use a few decisive words for why. Use short IDs and concise object names.

s=exec: 1..24 ops. s=meas: 1..8 measurements and no ops/boxes; use it when geometry will change your choice. done/block: both arrays empty, boxes null. Use done after the visible task relations and required release; block when no useful recovery remains. boxes=null keeps previous additional transit obstacles; {"c":margin,"b":[[x0,y0,z0,x1,y1,z1],...]} replaces them (max four, WORLD metres). TRACE uses observed RGB-D voxels for whole-arm/payload transit; contact monitors the arm/palm. Plan for occluded obstacles.

Each meas line is "id: ext|wrist u,v" to backproject a current material pixel (upright integer centers in 512x512, ext=External). For region/mask geometry use "id: point|surface|segment ext|wrist [u,v] [box=x0,y0,x1,y1] [q=text]". Omit brackets and optional tokens you don't need. q= requests SAM; otherwise use measured depth. Segment requires q= and no pixel; point needs a pixel. Region right/bottom exclusive.

Each ops line is ONE segment. T/C = transit/contact. "T x,y,z" and "C x,y,z" are absolute WORLD grip_site targets in metres. "T d dx,dy,dz" or "C d dx,dy,dz" displace from measured entry in world axes; "C a dx,dy,dz" is a contact approach. Optional orientation: omit or keep to hold orientation; down0 is vertical with initial jaw heading, down90 turns it +90 degrees about WORLD Z; q=w,x,y,z is an absolute unit right_hand quaternion. Transit envelope 1m/3.15rad; contact .08m/.5rad. Other ops: "close", "open", "wait N" (1..120).
Separate 1..3 alternatives for the same local action with " | ". At line end use obj=name for the interacting object/fixture and optional @obs, @held or @rel to pause for visual review. These suffixes apply to the entire line. Stop on a physical interruption; the next batch can revise pending actions. Local arrival alone cannot certify task success. Prefer concise batches to repeated single waypoints."""
_TILT = ('Use vertical downYaw by default for open tabletop grasps and placements; '
         'only when an overhead roof or frame blocks vertical entry, tiltAz,El or '
         'tiltAz,El,Yaw tilts downYaw (default Yaw=0) by El degrees (0..180, '
         '90=horizontal) toward WORLD azimuth Az (0=+X, 90=+Y).')
_ANCHORS = """Prefer s=exec to measure 0..8 current image points and execute bound motions in the SAME response. Read each material pixel from the current view. Unknown world coordinates alone call for an inline anchor. Use a separate s=meas only when the resulting evidence changes which action to take. For an absolute move, write "T @id+dx,dy,dz" or "C @id+dx,dy,dz". The target is the selected surface point plus this WORLD offset (each axis within 0.50m); choose grip_site offsets explicitly. Active anchors remain available throughout the batch. Reuse static destinations in capabilities.active_anchors directly and do not repeat them in meas. At handoff only anchors near successful nonempty closures expire. Unavailable dependent motions pause for a new pixel."""
_LOCAL = """Stable close uses a local gap>2mm check (close gap>2 is explicit). Empty grasps interrupt immediately; a nonempty close can continue. Batch regular rigid transfers: pregrasp T, descend C, close gap>2, lift C, transfer T, lower C, open, retreat C @rel. Omit a routine @held after close; reserve @held/@obs for uncertain orientation or occlusion. Slip and obstacle guards still interrupt; review the release."""
_JSON_LOCAL = """A settled close with a gap of at most 2mm interrupts as empty_grasp. A nonempty close can continue through lift, transfer, placement, open and retreat in the same batch. Reserve held/observe checkpoints for visual uncertainty."""

_P22_DSL_ADDENDUM = """Compact wire format. Return a JSON object with all five keys {s, why, meas, ops, boxes} in place of {status, why, measurements, segments, obstacle_map}. Encode execute, measure, finish, blocked as s=exec, meas, done, block respectively. why is the same string. boxes is null or {"c": clearance_m, "b": [[x0,y0,z0,x1,y1,z1], ...]}, with each row giving the lower and upper WORLD corners of an avoid_box.

Each meas string is "id: ext|wrist u,v" (short for a point) or "id: point|surface|segment ext|wrist [u,v] [box=x0,y0,x1,y1] [q=text]". Choose one kind and one view; ext means external. Brackets mark optional fields. box encodes region and q encodes query. Omitted fields are null.

Each ops string encodes one segment. A motion candidate is "T|C [a|d] target [rot]". T is transit and C is contact. A bare x,y,z target is an absolute WORLD grip_site position. With d (move_relative) or a (approach, C only), the numbers are a WORLD displacement from segment entry. Omit rot or use keep to hold entry orientation. down0 is the exact vertical jaw heading in capabilities.down0_hand_wxyz. downYaw rotates that reference by +Yaw degrees about WORLD Z; replace Yaw with a number, as in down90. q=w,x,y,z gives the absolute unit right_hand quaternion. Other candidates are "open", "close", and "wait N" (1..120 steps). Separate 1..3 candidates for the same local action with " | ". Line-end obj=name sets the segment object. An optional line-end @obs, @held or @rel sets checkpoint.state to observe, held or released, with the same object (null if omitted). Without a checkpoint suffix, checkpoint is null.

With inline anchors enabled, s=exec can supply 0..8 meas lines from the current RGB-D pair before 1..24 ops lines execute in the same turn. For an absolute move, "T @id+dx,dy,dz" or "C @id+dx,dy,dz" sets the WORLD grip_site target to point_world_m + [dx,dy,dz], with each offset axis within 0.50 m. Reference a point in this response or reuse a static point in capabilities.active_anchors. Anchors near nonempty closures expire at handoff. A separate s=meas turn is only needed when the measurement results change which action to take."""


def parse_turbo_parts(value=None):
    if value is None:
        return _DEFAULTS
    if isinstance(value, str):
        if value.strip() in ("", "none"):
            return frozenset()
        value = value.split(",")
    parts = frozenset(x.strip() for x in value)
    if parts - _PARTS:
        raise ValueError(f"unknown turbo parts {sorted(parts - _PARTS)}")
    return parts | {"dsl"} if "tilt_dsl" in parts else parts


def harness_schema(*, p22=False):
    obj, nullable, vec = fast._wire._object, fast._wire._nullable, fast._wire._vector
    line = {"type": "string", "minLength": 1}
    boxes = obj({"c": {"type": "number", "minimum": 0, "maximum": .2},
                 "b": {"type": "array", "items": vec(6), "maxItems": 4}})
    why = v3.harness_schema()["properties"]["why"] if p22 else fast._wire._string(140)
    return obj({"s": {"type": "string", "enum": list(_STATUS)}, "why": why,
                "meas": {"type": "array", "items": line, "maxItems": 8},
                "ops": {"type": "array", "items": line, "maxItems": 24}, "boxes": nullable(boxes)})


def down_reference(initial_hand_wxyz, hand_to_site):
    """Level the measured site's jaw heading, then transform the exact downward pose to hand space."""
    initial_site = quat_wxyz_to_mat(initial_hand_wxyz) @ hand_to_site
    jaw_xy = initial_site[:2, 0]
    if np.linalg.norm(jaw_xy) < 1e-8:
        # In a side-on reset the jaw can be vertical; the orthogonal site axis fixes the yaw.
        jaw_xy = [-initial_site[1, 1], initial_site[0, 1]]
    site = top_down_rotation(math.atan2(jaw_xy[1], jaw_xy[0]))
    q = mat_to_quat_wxyz(site @ hand_to_site.T)
    return -q if np.dot(q, initial_hand_wxyz) < 0 else q


def _number(token):
    if not _NUM.fullmatch(token) or not math.isfinite(value := float(token)):
        raise ValueError(f"invalid finite number {token!r}")
    return value


def _vector(token, size):
    if token.startswith("[") and token.endswith("]"):
        token = token[1:-1]
    axes = token.split(",")
    if len(axes) != size:
        raise ValueError(f"expected {size} comma-separated numbers")
    return [_number(v) for v in axes]


def _rotation(token, down0, *, allow_tilt=True):
    if token == "keep":
        return None
    if token.startswith("down"):
        angle = math.radians(math.remainder(_number(token[4:]), 360)) / 2.
        c, s = math.cos(angle), math.sin(angle)
        w, x, y, z = map(float, down0)
        return [c*w-s*z, c*x-s*y, c*y+s*x, c*z+s*w]
    if allow_tilt and token.startswith("tilt"):
        angles = token[4:]
        if angles.startswith("(") and angles.endswith(")"):
            angles = angles[1:-1]
        fields = angles.split(",")
        if len(fields) not in (2, 3):
            raise ValueError("expected tiltAz,El or tiltAz,El,Yaw")
        az_deg, el_deg, *jaw = map(_number, fields)
        if not 0. <= el_deg <= 180.:
            raise ValueError("tilt elevation must be in [0, 180] degrees")
        az = math.radians(math.remainder(az_deg, 360.))
        yaw = math.radians(math.remainder(jaw[0], 360.)) if jaw else 0.
        axis = np.array([math.sin(az), -math.cos(az), 0.])
        rotation = rotvec_to_mat(math.radians(el_deg) * axis) @ rot_z(yaw) @ quat_wxyz_to_mat(down0)
        q = mat_to_quat_wxyz(rotation)
        return (-q if np.dot(q, down0) < 0 else q).tolist()
    if token.startswith("q="):
        q = _vector(token[2:], 4)
        n = math.hypot(*q)
        if abs(n - 1.) > .05 + 1e-12:
            raise ValueError("q= norm must be within 0.05 of one")
        return [axis / n for axis in q]
    raise ValueError(f"unknown rotation {token!r}")


def _measurement(line):
    name, colon, detail = line.partition(":")
    name = name.strip()
    if not colon or not re.fullmatch(_ID, name):
        raise ValueError("expected 'id: view pixel' or 'id: kind view ...'")
    query_start = re.search(r"(?<!\S)q=", detail)
    body = detail[:query_start.start()] if query_start else detail
    query = detail[query_start.end():].strip() if query_start else None
    terms = re.sub(r"\s*,\s*", ",", body.strip()).split()
    kind = terms.pop(0) if terms and terms[0] in {"point", "surface", "segment"} else "point"
    if not terms or (view := terms.pop(0)) not in {"ext", "wrist"}:
        raise ValueError("expected ext or wrist view")
    pixel = region = None
    for term in terms:
        if term.startswith("box="):
            if region is not None:
                raise ValueError("duplicate box")
            region = _vector(term[4:], 4)
        else:
            if pixel is not None:
                raise ValueError("duplicate pixel or unexpected measurement option")
            pixel = _vector(term, 2)
    return dict(id=name, kind=kind, view="external" if view == "ext" else "wrist", pixel=pixel,
                region=region, query=query)


def _candidate(text, parts, down0):
    words = re.sub(r"\s*,\s*", ",", text.strip()).split()
    if not words:
        raise ValueError("empty candidate")
    cmd, *args = words
    if cmd in {"open", "close"}:
        if args and not (cmd == "close" and args == ["gap>2"] and "local_grasp" in parts):
            raise ValueError(f"unexpected {cmd} option")
        return {"skill": cmd}
    if cmd == "wait":
        if len(args) != 1 or not re.fullmatch(r"[0-9]+", args[0]):
            raise ValueError("wait requires one integer step count")
        return {"skill": cmd, "steps": int(args[0])}
    if cmd not in {"T", "C"}:
        raise ValueError(f"unknown operation {cmd!r}")
    skill = "move_to_pose"
    if args and args[0] in {"a", "d"}:
        skill = "approach" if args.pop(0) == "a" else "move_relative"
    if len(args) not in (1, 2):
        raise ValueError("motion needs a position and optional rotation")
    target, *rot = args
    anchor = offset = xyz = None
    if target.startswith("@"):
        if "anchors" not in parts or skill != "move_to_pose":
            raise ValueError("anchor targets require enabled anchors and an absolute move")
        anchor, plus, delta = target[1:].partition("+")
        if not plus or not re.fullmatch(_ID, anchor):
            raise ValueError("expected @id+dx,dy,dz")
        offset = _vector(delta, 3)
    else:
        xyz = _vector(target, 3)
    allow_tilt = "dsl" in parts and "p22_instructions" not in parts
    candidate = dict(skill=skill, profile="transit" if cmd == "T" else "contact", xyz_m=xyz,
                     quaternion_wxyz=_rotation(rot[0], down0, allow_tilt=allow_tilt) if rot else None)
    if "anchors" in parts:
        candidate.update(anchor_id=anchor, offset_xyz_m=offset)
    return candidate


def _segment(line, parts, down0):
    tokens = _SUFFIX.split(line)
    alternatives = tokens[0].split("|")
    if not 1 <= len(alternatives) <= 3:
        raise ValueError("expected 1..3 alternatives")
    obj = checkpoint = None
    for tag, value in zip(tokens[1::2], tokens[2::2]):
        value = value.strip()
        if tag == "obj=" and obj is None and value and "|" not in value and not re.search(r"(?<!\S)@", value):
            obj = value
        elif tag in _CHECKPOINT and checkpoint is None and not value:
            checkpoint = _CHECKPOINT[tag]
        else:
            raise ValueError("invalid or duplicate obj/checkpoint suffix; place once at end of line")
    candidates = []
    for n, text in enumerate(alternatives):
        try:
            candidates.append(_candidate(text, parts, down0))
        except ValueError as exc:
            raise ValueError(f"candidate {n+1}: {exc}") from None
    return {"object": obj, "checkpoint": {"state": checkpoint, "object": obj} if checkpoint else None,
            "candidates": candidates}


def _rows(label, values, parse):
    parsed = []
    for i, line in enumerate(values):
        try:
            parsed.append(parse(line))
        except ValueError as exc:
            raise ValueError(f"{label}[{i}]: {exc}") from None
    return parsed


def compile_dsl(raw, *, frame_id, image_shape=(512, 512), active_anchors=None, parts=None,
                down0_hand_wxyz=(0., 1., 0., 0.)):
    """Resolve syntax and validate all semantics before any measurement or action can execute."""
    try:
        parts = parse_turbo_parts(parts)
        fast._wire._conform(raw, harness_schema(p22="p22_instructions" in parts))
        measurements = _rows("meas", raw["meas"], _measurement)
        segments = _rows("ops", raw["ops"], lambda line: _segment(line, parts, down0_hand_wxyz))
        box = raw["boxes"]
        route = None if box is None else {"clearance_m": box["c"], "avoid_boxes": [
            {"lower_xyz_m": v[:3], "upper_xyz_m": v[3:]} for v in box["b"]]}
        data = {"status": _STATUS[raw["s"]], "why": raw["why"], "obstacle_map": route,
                "segments": segments, "measurements": measurements}
        kw = dict(frame_id=frame_id, image_shape=image_shape, active_anchors=active_anchors,
                  anchors="anchors" in parts)
        try:
            return fast.validate_contract(data, **kw)
        except ProtocolRepairError as exc:
            # Locate semantic errors from the native validators without duplicating their rules.
            for i, m in enumerate(measurements):
                try:
                    fast.validate_contract(dict(data, status="measure", obstacle_map=None,
                                                segments=[], measurements=[m]), **kw)
                except ProtocolRepairError as row_error:
                    raise ValueError(f"meas[{i}]: {row_error}") from None
            if data["status"] == "execute":
                for i, segment in enumerate(segments):
                    try:
                        fast.validate_contract(dict(data, segments=[segment], obstacle_map=None), **kw)
                    except ProtocolRepairError as row_error:
                        raise ValueError(f"ops[{i}]: {row_error}") from None
            raise ValueError(str(exc)) from None
    except (TypeError, KeyError, ValueError, OverflowError) as exc:
        raise ProtocolRepairError(f"DSL: {exc}", raw) from None


class V3TurboProtocol(v3.V3Protocol):
    def __init__(self, harness):
        super().__init__(harness)
        self.parts = parse_turbo_parts(getattr(harness, "turbo_parts", None))
        self.active_anchors = {}
        initial_q = self.measured_pose()[3:7]
        self.down0 = down_reference(initial_q, self.hand_to_site)
        self.h.log("v3_turbo_down_reference", initial_hand_wxyz=initial_q,
                   down0_hand_wxyz=self.down0.tolist(), down0_approach_world=self.site_rotation(self.down0)[:, 2].tolist())

    def _instructions(self):
        anchors = "anchors" in self.parts
        if "dsl" in self.parts:
            if "p22_instructions" in self.parts:
                text = v3.INSTRUCTIONS + "\n" + _P22_DSL_ADDENDUM
                return text if anchors else text + "\nWith anchors disabled, use s=meas for all measurements and use metric motion targets."
            text = _DSL + ("\n" + _ANCHORS if anchors else "\nWith anchors disabled use s=meas for all measurements.")
            if "tilt_dsl" in self.parts:
                text = text.replace(" Transit envelope", " " + _TILT + " Transit envelope")
            if "local_grasp" in self.parts:
                text += "\n" + _LOCAL
            return text
        text = fast.INSTRUCTIONS if anchors else v3.INSTRUCTIONS
        if anchors:
            text = text.replace("Nearby anchors expire after gripper changes or contact.",
                "Static targets in capabilities.active_anchors must be reused without remeasurement. "
                "Anchors stay valid throughout a batch; at handoff only points near a successful nonempty close expire.")
        return text + ("\n" + _JSON_LOCAL if "local_grasp" in self.parts and "p22_instructions" not in self.parts else "")

    def request(self, head, wrist, context):
        if head.step != wrist.step or head.step != self.rb.steps or not np.array_equal(head.q, wrist.q):
            raise ValueError("turbo views and proprioception must refer to the same robot state")
        if set(context) - v3.native.CONTEXT_KEYS:
            raise ValueError("unexpected V3 context keys")
        step = int(head.step)
        dsl, anchors = "dsl" in self.parts, "anchors" in self.parts
        current = v3.native._public({**context, "task_prompt": self.h.instruction, "step": step, "frame_id": step,
            "gripper_command": "close" if self.rb.grip_cmd > 0 else "open", "capabilities": self._capabilities()})
        caps = current["capabilities"]
        if anchors:
            caps["active_anchors"] = {key: {"xyz_m": list(v["xyz_m"]), "frame_id": int(v["frame_id"])}
                                      for key, v in self.active_anchors.items() if not v.get("stale")}
        if dsl:
            caps["down0_hand_wxyz"] = self.down0.round(6).tolist()
        if "local_grasp" in self.parts:
            caps["grasp_evidence"] = "stable gap > 2mm continues a rigid transfer; inspect RGB if a grasp is uncertain"
        fields = {"request": "harness", "task": self.h.instruction, "step": step, "frame_id": step,
                  "robot_pose_wxyz": self.measured_pose(head.q), "finger_joints_m": head.q[7:9].tolist(),
                  "joint_position_rad": head.q[:7].tolist(), "joint_velocity_rad_s": self.rb.joint_vel()[:7].tolist(),
                  "geometry": self._calibration(head, wrist), "context": current}
        content = [text_part(json.dumps(fields, allow_nan=False, ensure_ascii=False, separators=(",", ":")))]
        for label, frame in (("External", head), ("Wrist", wrist)):
            content.extend((text_part(f"{label} upright RGB, frame {step}, observation step {step}"), image_part(frame.rgb)))
            if "depth_vis" in self.parts:
                img, st = render_aligned_depth_validity(frame)
                content.extend((text_part(f"{label} aligned depth & anchor-validity map, frame {step} "
                    f"(same pixels as RGB, colored valid {st['d_min_m']:.2f}–{st['d_max_m']:.2f} m near to far; "
                    "black invalid; dark gray robot/held; select colored pixels)"), image_part(img)))
        self.h.log("v3_request", frame_id=step, history_contracts=len(self.history), calibration=v3.geometry.GEOMETRY_VERSION,
                   wrist_pose_source=fields["geometry"]["cameras"]["wrist"]["pose_source"], robot_pose_wxyz=fields["robot_pose_wxyz"])
        p22 = "p22_instructions" in self.parts
        schema = harness_schema(p22=p22) if dsl else fast.harness_schema(anchors=anchors)
        raw, _ = self.h.astra.call(v3.FORMAT_NAME, self._instructions(), content, schema,
                                   effort="high", history=list(self.history))
        kw = dict(frame_id=step, image_shape=head.rgb.shape[:2], active_anchors=self.active_anchors)
        answer = (compile_dsl(raw, parts=self.parts, down0_hand_wxyz=self.down0, **kw) if dsl
                  else fast.validate_contract(raw, anchors=anchors, **kw))
        if p22:
            self._remember_contract(step, answer)
            return answer
        ids = ",".join(m["id"] for m in answer["measurements"])
        why = " ".join(answer["why"].split())[:140]
        self.history.append({"role": "assistant", "content":
            f"f{step} {answer['status']} {len(answer['segments'])} ops; meas={ids or '-'}; {why}"})
        return answer
