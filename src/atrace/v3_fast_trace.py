"""Frame-bound depth anchors for native V3 action batches."""
from collections import deque
from itertools import groupby
from time import monotonic

import numpy as np

from . import v3_measure
from .geometry import rot_err
from .llm import AstraError
from .sim_iface import HEAD_CAMERA, WRIST_CAMERA
from .v3_fast_protocol import V3FastProtocol
from .v3_protocol import ProtocolRepairError, TransitObstacleMap
from .v3_trace import V3Motion, _V3Transit, run_v3_trace


class _FastTransit(_V3Transit):
    last_resp = None

    def plan(self, req, snap, finger):
        self.last_resp = super().plan(req, snap, finger)
        return self.last_resp


class V3FastMotion(V3Motion):
    """Carry an executed TRACE standoff into one adjacent absolute contact move."""

    def __init__(self, harness, bridge):
        super().__init__(harness, bridge)
        tm = harness.tm
        harness.tm = _FastTransit(harness, tm.mode, tm.svc_cfg["device"], tm.budget_ms, tm.log_dir, tm.cfg)
        harness.tm.true_scene_hook = tm.true_scene_hook
        self.reset_backoff()

    def reset_backoff(self):
        self._backoff_handoff = None

    def _transit(self, goals, name):
        self.reset_backoff()
        result = super()._transit(goals, name)
        if result[:2] == (True, "arrived"):
            tm = self.h.tm
            standoff = float(getattr(tm.last_resp, "standoff", 0.0) or 0.0)
            if standoff > 0:
                self._backoff_handoff = {
                    "nominal_xyz_m": tm.last_end.p.copy(),
                    "realized_xyz_m": self.rb.eef_pose()[1].copy(),
                    "standoff_m": standoff,
                    "step": self.rb.steps,
                }
        return result

    def execute(self, segment):
        handoff = self._backoff_handoff
        self.reset_backoff()
        start = self.rb.steps
        if handoff is None or start != handoff["step"]:
            return super().execute(segment)

        R0, p0 = self.rb.eef_pose()
        nominal = handoff["nominal_xyz_m"]
        slack = min(.045, max(handoff["standoff_m"], np.linalg.norm(nominal - p0)) + .008)
        valid = []
        for i, c in enumerate(segment["candidates"]):
            p = p0 if c["xyz_m"] is None else np.asarray(c["xyz_m"], float)
            if c["skill"] in ("move_relative", "approach"):
                p = p0 + p
            R = R0 if c["quaternion_wxyz"] is None else self.bridge.site_rotation(c["quaternion_wxyz"])
            translation, rotation = (1., 3.15) if c["profile"] == "transit" else (.08, .5)
            if not np.linalg.norm(rot_err(R, R0)) <= rotation + 1e-9:
                continue
            realized_span = float(np.linalg.norm(p - p0))
            relaxation = {}
            if not realized_span <= translation + 1e-9:
                if c["profile"] != "contact" or c["skill"] != "move_to_pose":
                    continue
                nominal_span = float(np.linalg.norm(p - nominal))
                if not (nominal_span <= .08 + 1e-9 and realized_span <= .08 + slack + 1e-9):
                    continue
                relaxation = dict(backoff_envelope_relaxed=True, nominal_span_m=round(nominal_span, 4),
                                  realized_span_m=round(realized_span, 4))
            valid.append((i, c, R, p, relaxation))

        # Preserve V3 candidate order, grouped TRACE end planning and zero-step retry behavior.
        ok, why, detail = False, "target_exceeds_profile_envelope", {}
        saved_stop, first_stop = self._obstacle_stop, None
        for profile, alternatives in groupby(valid, key=lambda row: row[1]["profile"]):
            if profile == "transit":
                goals = [(i, R, p) for i, c, R, p, relaxation in alternatives]
                ok, why, detail = self._transit(goals, segment["object"])
            else:
                for i, c, R, p, relaxation in alternatives:
                    self._obstacle_stop = saved_stop
                    if relaxation:
                        index = segment["_candidate_indices"][i] if "_candidate_indices" in segment else i
                        self.h.log("v3_backoff_envelope_relaxed", segment_id=segment["id"], candidate=index, **relaxation)
                    ok, why, detail = self._contact(c, R, p, segment["object"])
                    detail.update(candidate=i, **relaxation)
                    if not ok and self.rb.steps == start and self._obstacle_stop is not None and first_stop is None:
                        first_stop = self._obstacle_stop
                    if ok or self.rb.steps != start or why == "robot_self_collision":
                        break
            if ok or self.rb.steps != start or why == "robot_self_collision":
                break
        if not ok and self.rb.steps == start and self._obstacle_stop is None and first_stop is not None:
            self._obstacle_stop = first_stop
        return dict(ok=ok, reason=why, actions=self.rb.steps - start, **detail)


def _center_rejection(frame, u, v):
    held = frame.meta.get("held_mask")
    if held is not None and held[v, u]:
        return "selected_pixel_held_occluded"
    if frame.robot_mask[v, u]:
        return "selected_pixel_robot_occluded"
    if not .02 < frame.depth[v, u] < 5.:
        return "selected_pixel_depth_unavailable"


def _surface_tolerance(frame, depth):
    return .003 + 4 * depth / frame.K[0, 0]


def _point_rejection(frame, request, item):
    u, v = np.floor(np.asarray(request["pixel"]) + .5).astype(int)
    reason = _center_rejection(frame, u, v)
    if reason is not None:
        return reason
    if item["status"] != "ok":
        return item["reason"]
    if item["crossview"]["status"] == "conflicting":
        return "crossview_conflicting"
    if item["observed_samples"] < 4:
        return "insufficient_local_surface_samples"
    # Native point fitting counts all measured rays in the patch. Count support
    # on the scene side of the silhouette as well, so an arm edge cannot supply it.
    h, w = frame.depth.shape
    x0, y0, x1, y1 = max(u - 2, 0), max(v - 2, 0), min(u + 3, w), min(v + 3, h)
    if request["region"] is not None:
        rx0, ry0 = np.floor(request["region"][:2]).astype(int)
        rx1, ry1 = np.ceil(request["region"][2:]).astype(int)
        x0, y0, x1, y1 = max(x0, rx0), max(y0, ry0), min(x1, rx1), min(y1, ry1)
    patch = np.s_[y0:y1, x0:x1]
    depths = frame.depth[patch]
    center = frame.depth[v, u]
    scene = ((depths > .02) & (depths < 5.) &
             (np.abs(depths - center) <= _surface_tolerance(frame, center)) & ~frame.robot_mask[patch])
    held = frame.meta.get("held_mask")
    if held is not None:
        scene &= ~held[patch]
    if np.count_nonzero(scene) < 4:
        return "insufficient_local_scene_samples"


def _point_result(frames, frame, request, item, frame_id, segmenter, captured):
    reason = _point_rejection(frame, request, item)
    if reason is None:
        return item
    pixel = request["pixel"]
    failure = {"id": item["id"], "frame_id": frame_id, "kind": "point", "view": request["view"],
               "query": request["query"], "pixel": pixel, "status": "unavailable", "reason": reason}
    if "crossview" in item:
        failure["crossview"] = item["crossview"]
    if "observed_samples" in item:
        failure["observed_samples"] = item["observed_samples"]
    # Never relocate a valid conflicting direct observation, a held-object
    # selection, or a query tied to a particular material mask.
    u, v = np.floor(np.asarray(pixel) + .5).astype(int)
    h, w = frame.depth.shape
    xs = range(max(u - 2, 0), min(u + 3, w))
    ys = range(max(v - 2, 0), min(v + 3, h))
    clipped_support = (reason in ("insufficient_local_surface_samples", "insufficient_local_scene_samples")
                       and frame.robot_mask[ys.start:ys.stop, xs.start:xs.stop].any())
    if request["query"] is not None or not (
            clipped_support or reason in ("selected_pixel_robot_occluded", "selected_pixel_depth_unavailable")):
        return failure
    region = request["region"]
    center = frame.depth[v, u]
    tolerance = _surface_tolerance(frame, center) if clipped_support else None
    candidates = sorted(((x, y) for y in ys for x in xs if (x, y) != (u, v)),
                        key=lambda xy: ((xy[0] - pixel[0])**2 + (xy[1] - pixel[1])**2, xy[1], xy[0]))
    for x, y in candidates:
        if region is not None and not (region[0] <= x < region[2] and region[1] <= y < region[3]):
            continue
        if _center_rejection(frame, x, y):
            continue
        if tolerance is not None and abs(frame.depth[y, x] - center) > tolerance:
            continue
        alt = dict(request, pixel=[x, y])
        result = v3_measure.measure(frames, [alt], frame_id, segmenter, captured_at_s=captured)["results"][0]
        if _point_rejection(frame, alt, result) is None:
            return dict(result, pixel_adjusted_from=pixel)
    failure["neighborhood"] = "no_eligible_scene_pixel_in_5x5"
    return failure


def measure_and_register(frames, requests, frame_id, segmenter, active_anchors, *, captured_at_s=None):
    """Refresh each declared id on this frame, including removal on failed refresh."""
    started = monotonic()
    head, wrist = frames
    named = {"external": head, "wrist": wrist}
    result = v3_measure.measure(frames, requests, frame_id, segmenter, captured_at_s=captured_at_s)
    for index, (request, item) in enumerate(zip(requests, result["results"])):
        ident = request["id"]
        active_anchors.pop(ident, None)
        if request["kind"] != "point":
            continue
        frame = named[request["view"]]
        if head.step == wrist.step == frame_id == request["frame_id"]:
            item = _point_result(frames, frame, request, item, frame_id, segmenter, captured_at_s)
        else:
            item = {**request, "status": "unavailable", "reason": "measurement_source_frame_mismatch"}
        if item["status"] == "ok":
            active_anchors[ident] = {"xyz_m": item["point_world_m"], "frame_id": frame_id,
                                     "view": request["view"], "pixel": item["pixel"]}
        result["results"][index] = item
    now = monotonic()
    available = sum(item["status"] == "ok" for item in result["results"])
    age = None if captured_at_s is None else now - captured_at_s
    for item in result["results"]:
        item.setdefault("measured_at_s", now)
        item.update(captured_at_s=captured_at_s, generated_at_s=item["measured_at_s"], served_at_s=now, age_s=age)
    result.update(status="ok" if available and available == len(requests) else "partial" if available else "unavailable",
                  generated_at_s=now, elapsed_s=now - started, age_s=age)
    return result


def execute_anchored_segment(motion, segment, active_anchors, measurement_results):
    """Resolve only this segment's live anchors and preserve model candidate indices."""
    candidates, indices, bindings, missing = [], [], [], []
    for index, candidate in enumerate(segment["candidates"]):
        ident = candidate.get("anchor_id")
        if ident is not None:
            if ident not in active_anchors:
                failed_measure = next((m for m in measurement_results if m["id"] == ident and m["status"] != "ok"), {})
                missing.append({"candidate": index, "anchor_id": ident,
                                "reason": failed_measure.get("reason", "anchor_stale")})
                continue
            xyz = np.add(active_anchors[ident]["xyz_m"], candidate["offset_xyz_m"]).tolist()
            bindings.append({"candidate": index, "anchor_id": ident, "offset_xyz_m": candidate["offset_xyz_m"],
                             "resolved_xyz_m": xyz})
            candidate = dict(candidate, xyz_m=xyz)
        candidates.append(candidate)
        indices.append(index)
    if not candidates:
        return {"ok": False, "reason": "anchor_measurement_unavailable", "actions": 0,
                "unavailable_anchors": missing, "measurement_results": measurement_results}
    result = motion.execute(dict(segment, candidates=candidates, _candidate_indices=indices))
    if "candidate" in result:
        result["candidate"] = indices[result["candidate"]]
    if missing:
        result["unavailable_anchors"] = missing
        result["eligible_candidate_indices"] = indices
    if bindings:
        result["anchor_bindings"] = bindings
    if result.get("candidate") is not None and (result["ok"] or result["actions"]):
        action = segment["candidates"][result["candidate"]]
        if action["profile"] == "contact" or action["gripper"] in ("close", "open"):
            position = motion.rb.eef_pose()[1]
            stale = [key for key, anchor in active_anchors.items()
                     if np.linalg.norm(np.subtract(anchor["xyz_m"], position)) < .06]
            for key in stale:
                del active_anchors[key]
            if stale:
                result["stale_anchors"] = stale
    return result


def run_v3_fast(h, head, wrist):
    """Run frame-bound measurements before the first segment of each submitted queue."""
    if not h.fast_parts:
        return run_v3_trace(h, head, wrist)
    protocol = V3FastProtocol(h)
    anchors = "anchors" in h.fast_parts
    backoff = "backoff" in h.fast_parts
    motion = (V3FastMotion if backoff else V3Motion)(h, protocol)
    obstacles = TransitObstacleMap()
    history, tools = deque(maxlen=6), deque(maxlen=2)
    pending = []
    feedback = {"kind": "initial", "reason": "initial_observation"}
    prior_error = last_grasp = last_release = None
    while h.elapsed() < h.max_wall_s:
        if backoff:
            motion.reset_backoff()
        if h.astra.calls:
            head, wrist = h.capture(HEAD_CAMERA), h.capture(WRIST_CAMERA)
        captured = monotonic()
        motion.observe(head, wrist)
        for item in tools:
            item["age_at_model_request_s"] = captured - item["captured_at_s"]
        context = dict(feedback=feedback, current_segment=None, queue_remaining=pending,
                       segment_history=list(history), gripper_command=motion.gripper_command,
                       obstacle_map=obstacles.snapshot(), tool_results=list(tools),
                       timing={"wall_s": h.elapsed(), "model_s": h.timing.get("model", 0.),
                               "tool_s": h.timing.get("measure", 0.)})
        started = monotonic()
        try:
            answer = protocol.request(head, wrist, context)
        except ProtocolRepairError as exc:
            feedback = {"kind": "protocol_error", "reason": str(exc), "repair": exc.evidence}
            h.log("v3_protocol_repair", feedback=feedback)
            if prior_error == str(exc):
                return "blocked"
            prior_error = str(exc)
            continue
        except AstraError as exc:
            h.log("v3_model_error", reason=str(exc), code=exc.code)
            return "call_budget" if exc.code == "budget" else "model_error"
        finally:
            h.timing["model"] = h.timing.get("model", 0.) + monotonic() - started
        prior_error = None
        queue = len(h.astra.calls)
        status = answer["status"]
        h.program = answer
        h.log("v3_contract", queue=queue, answer=answer)
        if status in ("finish", "blocked"):
            h.finished = status == "finish"
            return "finished" if h.finished else "blocked"
        measurements = []
        if answer["measurements"]:
            if anchors:
                result = measure_and_register((head, wrist), answer["measurements"], head.step, h.seg,
                                              protocol.active_anchors, captured_at_s=captured)
            else:
                result = v3_measure.measure((head, wrist), answer["measurements"], head.step, h.seg,
                                            captured_at_s=captured)
            measurements = result["results"]
            tools.append(result)
            h.timing["measure"] = h.timing.get("measure", 0.) + result["elapsed_s"]
            h.log("v3_measure", queue=queue, result=result, inline=status == "execute")
            if status == "measure":
                feedback = {"kind": "measurement_result", "reason": "requested_measurements_returned",
                            "frame_id": head.step, "status": result["status"],
                            "request_ids": [m["id"] for m in measurements]}
                continue
        obstacles.update(answer["obstacle_map"], head.step)
        motion.set_obstacles(obstacles.snapshot())
        pending = []
        for i, segment in enumerate(answer["segments"]):
            meta = {"queue": queue, "index": i, "segment": segment}
            h.log("v3_segment_start", **meta)
            if anchors:
                result = execute_anchored_segment(motion, segment, protocol.active_anchors, measurements)
            else:
                result = motion.execute(segment)
            pose = protocol.measured_pose()
            gap = round(1000 * h.rb.finger_opening(), 2)
            h.log("v3_segment_end", **meta, result=result, gap_mm=gap,
                  gripper_command=motion.gripper_command, robot_pose_wxyz=pose)
            index = result.get("candidate", result.get("eligible_candidate_indices", [0])[0])
            action = segment["candidates"][index]
            if action["gripper"] == "close":
                last_grasp = segment["object"]
            if action["gripper"] == "open":
                last_release, last_grasp = last_grasp, None
            evidence = dict(result, measured_pose_wxyz=pose, measured_gap_mm=gap)
            entry = {"step": h.rb.steps, "queue": queue, "segment_id": segment["id"],
                     "object": segment["object"], "skill": action["skill"], "profile": action["profile"],
                     "status": "succeeded" if result["ok"] else "interrupted", "reason": result["reason"],
                     "actions": result["actions"], "measured_gap_mm": gap}
            history.append(entry)
            h.ledger.append(entry)
            checkpoint = segment["checkpoint"]
            if not result["ok"] or checkpoint != "none":
                reason = result["reason"] if not result["ok"] else "visual_checkpoint"
                if reason == "visual_checkpoint":
                    obj = last_release if checkpoint == "released" else last_grasp
                    evidence.update(state=checkpoint, object=segment["checkpoint_object"] or obj,
                                    semantic_verdict="awaiting_Astra_RGB_review")
                keys = ("skill", "xyz_m", "quaternion_wxyz", "profile", "gripper", "anchor_id", "offset_xyz_m")
                pending = [{**{k: s[k] for k in ("id", "object", "checkpoint", "checkpoint_object")},
                            "candidates": [{k: c[k] for k in keys if k in c} for c in s["candidates"]]}
                           for s in answer["segments"][i + 1:]]
                break
        else:
            reason = "batch_complete"
        feedback = {"kind": "execution_feedback", "reason": reason, "segment_id": segment["id"],
                    "evidence": evidence, "remaining_segment_ids": [s["id"] for s in pending]}
        h.log("v3_handoff", queue=queue, feedback=feedback)
    return "timeout"
