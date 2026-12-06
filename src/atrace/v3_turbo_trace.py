"""Turbo act/measure batches on the frozen V3 motion and sensor interfaces."""
from collections import deque
from time import monotonic

import numpy as np

from . import v3_measure
from .llm import AstraError
from .sim_iface import HEAD_CAMERA, WRIST_CAMERA
from .v3_fast_trace import V3FastMotion, measure_and_register
from .v3_protocol import ProtocolRepairError, TransitObstacleMap
from .v3_trace import V3Motion, run_v3_trace
from .v3_turbo_contact import TurboContactMixin


class V3TurboMotion(TurboContactMixin, V3FastMotion):
    def __init__(self, harness, bridge):
        from .v3_turbo_planning import setup_turbo_planning
        if "backoff" in harness.turbo_parts:
            super().__init__(harness, bridge)
        else:
            V3Motion.__init__(self, harness, bridge)
        if "dedup_ends" in harness.turbo_parts:
            from .v3_turbo_kinematics import install_kinematics
            install_kinematics(harness.rm)
        setup_turbo_planning(harness, self)

    def _transit(self, goals, name):
        if "dedup_ends" in self.h.turbo_parts:
            from .v3_turbo_planning import deduplicate_goals
            goals = deduplicate_goals(goals, exact="p22_instructions" in self.h.turbo_parts)
        if "backoff" in self.h.turbo_parts:
            return super()._transit(goals, name)
        return V3Motion._transit(self, goals, name)

    def execute(self, segment):
        if "backoff" in self.h.turbo_parts:
            return super().execute(segment)
        return V3Motion.execute(self, segment)


def execute_turbo_segment(motion, segment, active_anchors, measurement_results):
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
    return result


def _object_name(name):
    return " ".join((name or "").casefold().replace("_", " ").replace("-", " ").split())


class BatchGrasps:
    """Attribute a measured close to nearby targets; defer removals to the handoff."""
    def __init__(self):
        self.pending = set()
        self.last_target = None
        self.carrying = False

    def observe(self, result, segment, active_anchors, gap, position, local_grasp):
        if not result["ok"] or "candidate" not in result:
            if result.get("reason") in ("grip_lost", "gap_rise"):
                self.carrying = False
                self.last_target = None
            return
        action = segment["candidates"][result["candidate"]]
        ident = action.get("anchor_id")
        name = _object_name(segment["object"])
        if ident is not None:
            self.last_target = ident
            if name and not self.carrying:
                active_anchors[ident]["target_object"] = name
        if action["skill"] != "set_gripper":
            return
        if action["gripper"] == "open":
            if self.carrying and self.last_target in active_anchors and self.last_target not in self.pending:
                active_anchors[self.last_target]["release_target"] = True
            self.carrying = False
            self.last_target = None
            return
        if gap <= .002:
            if local_grasp:
                result.update(ok=False, reason="empty_grasp", measured_opening_m=float(gap))
            self.carrying = False
            self.last_target = None
            return
        self.carrying = True
        if local_grasp:
            result["local_nonempty_grasp"] = True
        near = {key for key, anchor in active_anchors.items()
                if np.linalg.norm(np.asarray(anchor["xyz_m"]) - position) < .05
                and (not anchor.get("release_target") or name and
                     name in (_object_name(key), _object_name(anchor.get("query"))))}
        if not name and self.last_target in near:
            target = active_anchors[self.last_target]
            name = target.get("target_object") or _object_name(target.get("query"))
        matched = {key for key in near if name and name in {
            _object_name(key), _object_name(active_anchors[key].get("query")), active_anchors[key].get("target_object")}}
        if matched:
            self.pending.update(matched)
        elif self.last_target in near:
            anchor = active_anchors[self.last_target]
            source_name = _object_name(anchor.get("query")) or anchor.get("target_object")
            if not name or not source_name or name == source_name:
                self.pending.add(self.last_target)
        elif len(near) == 1:
            # An isolated unlabelled point can be associated by the measured grasp site.
            key = next(iter(near))
            source_name = _object_name(active_anchors[key].get("query")) or active_anchors[key].get("target_object")
            if not name or not source_name or name == source_name:
                self.pending.add(key)
        self.last_target = None

    def handoff(self, active_anchors):
        removed = sorted(self.pending.intersection(active_anchors))
        for ident in removed:
            del active_anchors[ident]
        self.pending.clear()
        return removed


def run_v3_turbo(h, head, wrist):
    """Run frame-bound measurements before the first segment of each submitted queue."""
    from .v3_turbo_protocol import V3TurboProtocol
    if not h.turbo_parts:
        return run_v3_trace(h, head, wrist)
    protocol = V3TurboProtocol(h)
    anchors = "anchors" in h.turbo_parts
    backoff = "backoff" in h.turbo_parts
    local_grasp = "local_grasp" in h.turbo_parts
    motion = V3TurboMotion(h, protocol)
    grasps = BatchGrasps()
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
            if anchors:
                for item in measurements:
                    if item["kind"] == "point" and item["status"] == "ok" and item["query"]:
                        protocol.active_anchors[item["id"]]["query"] = item["query"]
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
                result = execute_turbo_segment(motion, segment, protocol.active_anchors, measurements)
            else:
                result = motion.execute(segment)
            pose = protocol.measured_pose()
            opening = h.rb.finger_opening()
            grasps.observe(result, segment, protocol.active_anchors, opening, np.asarray(pose[:3]), local_grasp)
            gap = round(1000 * opening, 2)
            h.log("v3_segment_end", **meta, result=result, gap_mm=gap,
                  gripper_command=motion.gripper_command, robot_pose_wxyz=pose)
            index = result.get("candidate", result.get("eligible_candidate_indices", [0])[0])
            action = segment["candidates"][index]
            if action["gripper"] == "close" and result["ok"]:
                last_grasp = segment["object"]
            if action["gripper"] == "open" and result["ok"]:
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
        removed = grasps.handoff(protocol.active_anchors)
        if removed:
            evidence["stale_grasp_anchors"] = removed
        feedback = {"kind": "execution_feedback", "reason": reason, "segment_id": segment["id"],
                    "evidence": evidence, "remaining_segment_ids": [s["id"] for s in pending]}
        h.log("v3_handoff", queue=queue, feedback=feedback)
    return "timeout"
