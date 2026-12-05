"""Turbo OSC contact tracking; all per-step P2.2 predictions and guards remain active."""
from collections import deque

import numpy as np

from .geometry import rot_err, rotvec_to_mat


class TurboContactMixin:
    def _grip_converged(self, closing, n):
        if n < (6 if closing else 4):
            return False
        if not closing and self.rb.finger_opening() >= .072:
            return True
        if len(self.gaps) < 4:
            return False
        recent = list(self.gaps)[-4:]
        return np.ptp(recent) <= .0005 if closing else np.all(np.abs(np.diff(recent)) <= .0005)

    def _surface_distance(self, checker, exclude, arm_palm, q, R, p):
        # Measured arm/palm surface and table clearances were computed by the
        # frozen guard at this step. Only query fingers/payload if the arm is clear.
        clearance = min(row[0] for row in arm_palm.values())
        if not clearance > .022:
            return clearance
        if self.gripper_command == "close" and self.rb.finger_opening() > .002 and checker.attached is None:
            # A possible load without measured extents cannot certify a fast lift.
            return 0.
        rm = self._contact_model
        fingers = rm.points_world(q, groups=(2,))[0]
        radii = rm.points.radius[rm.points.group == 2]
        points = fingers
        if checker.attached is not None:
            payload = p + checker.attached.pts_site @ R.T
            points = np.concatenate((fingers, payload))
            radii = np.r_[radii, np.full(len(payload), .004)]
        if not len(points):
            return 0.
        distances = checker.point_clearance(points, exclude, unknown=False) - radii
        clearance = np.minimum(clearance, np.min(distances))
        if self.h.scene.table_z is not None:
            clearance = np.minimum(clearance, np.min(points[:, 2] - self.h.scene.table_z - radii))
        return float(clearance)

    def _contact(self, candidate, Rg, pg, name):
        rb, skill = self.rb, candidate["skill"]
        contact_fast = "contact_fast" in self.h.turbo_parts and skill not in ("wait", "set_gripper")
        fast_grip = "fast_grip" in self.h.turbo_parts and skill == "set_gripper"
        if not (contact_fast or fast_grip):
            return super()._contact(candidate, Rg, pg, name)
        if skill == "set_gripper":
            self.gripper_command = candidate["gripper"]
            self.gaps.clear()
            if self.gripper_command == "open":
                self._detach()
                self.grasp_name = self.close_pose = None
            elif self.gap_floor is None:
                self.grasp_name, self.close_pose = name, rb.eef_pose()
        grip = 1. if self.gripper_command == "close" else -1.
        start, errors, stable = rb.steps, deque(maxlen=18), 0
        entry_R, entry_p = rb.eef_pose()
        chord = pg - entry_p
        chord_len = float(np.linalg.norm(chord))
        direction = chord / max(chord_len, 1e-12)
        p_set = entry_p.copy()
        reversing = False
        contact_steps = 0
        force, _ = rb.wrench()
        force0 = force.copy()
        limits = self.h.rm.limits[:7]
        moving = skill not in ("wait", "set_gripper")
        last_stop, self._obstacle_stop = self._obstacle_stop, None
        emergency_braking = False
        nearing_pinned = 0

        def joint_preview(predict, q_zero, zero_gap):
            scale = nominal_fraction
            q_pred = predict(scale * displacement)
            pred_gap = np.minimum(q_pred - limits[:, 0], limits[:, 1] - q_pred)
            nearing = (prev_gap >= .010) & (pred_gap < .008)
            pinned_joint = None
            if nearing.any():
                # Inertia can move a joint even when the Cartesian command is scaled to zero.
                dq = q_pred - q_zero
                bound = np.where(dq < 0, limits[:, 0] + .010, limits[:, 1] - .010)
                ratio = np.divide(bound - q_zero, dq, out=np.zeros(7), where=np.abs(dq) > 1e-12)
                scale *= np.clip(ratio[nearing].min(), 0., 1.)
                q_pred = predict(scale * displacement)
                pred_gap = np.minimum(q_pred - limits[:, 0], limits[:, 1] - q_pred)
                if moving and scale * (ep + .05 * er) < .0002:
                    pinned_joint = int(np.flatnonzero(nearing)[np.argmin(ratio[nearing])])
            joint_baseline = np.where(pred_gap > zero_gap + 1e-5, np.minimum(prev_gap, zero_gap), prev_gap)
            blocked = (pred_gap < .010) & (pred_gap < joint_baseline - 1e-5)
            return scale, q_pred, pred_gap, blocked, pinned_joint

        def joint_stop(j, pred_gap):
            return False, "joint_limit", {"joint": j + 1, "q": round(float(q_before[j]), 4),
                                          "margin_rad": round(float(prev_gap[j]), 4),
                                          "predicted_margin_rad": round(float(pred_gap[j]), 4)}
        if moving:
            def remaining(R, p):
                return np.r_[(pg - p) / .005, rot_err(Rg, R) / .1]

            reversing = last_stop is not None and last_stop[0] == start and remaining(entry_R, entry_p) @ last_stop[1] < 0
            checker = self._contact_checker()
            exclude = (self.h.held,) if self.h.held is not None else ()
            q = rb.q()
            finger = float(np.clip((q[7] - q[8]) / 2, 0., .04))
            initial = previous = self._contact_clearances(checker, exclude, q[:7], finger)

            def check_obstacle(at, q_pred, q_zero, q_measured=None, baseline=None):
                nonlocal checker, initial, previous
                while True:
                    if baseline is None:
                        predicted = self._contact_clearances(checker, exclude, q_pred, finger)
                        coast = self._contact_clearances(checker, exclude, q_zero, finger)
                        baseline = self._coast_baseline(predicted, coast, previous)
                    observed = (predicted if q_measured is None else
                                self._contact_clearances(checker, exclude, q_measured, finger))
                    detail = self._contact_obstacle(checker, exclude, observed, initial, baseline, at)
                    if not detail or (self.frames and self.frames[0].step == rb.steps):
                        return detail, observed, baseline
                    # A moving surface may have vacated its last observed position.
                    self._refresh()
                    checker = self._contact_checker()
                    previous = self._contact_clearances(checker, exclude, q_before, finger)
                    initial = {body: min(initial[body], row, key=lambda r: r[0]) for body, row in previous.items()}
                    baseline = None
        if why := self._self_collision():
            return False, why, {}
        while True:
            R, p = rb.eef_pose()
            dp, dr = pg - p, rot_err(Rg, R)
            ep, er = np.linalg.norm(dp), np.linalg.norm(dr)
            q_full = rb.q()
            pose_singular = False
            coupling_sv, jac_sv = 1., 1.
            vr_norm, g_p = 0., 0.
            er_par, er_perp = float(er), float(er)
            if moving and hasattr(self.h.cm, "coupling"):
                A_cur, J_cur = self.h.cm.coupling(q_full)
                self._coupling_cache = (q_full.copy(), (A_cur, J_cur))
                M_pos = np.eye(3) - A_cur[:3, 3:] @ A_cur[3:, :3]
                _, s_m, vt_m = np.linalg.svd(M_pos)
                coupling_sv, w_p = float(s_m[-1]), vt_m[-1]
                pos_sv = float(np.linalg.svd(J_cur[:3], compute_uv=False)[-1])
                jac_sv = float(np.linalg.svd(J_cur, compute_uv=False)[-1])
                pose_singular = (not reversing) and coupling_sv < .05 and pos_sv > .05
                if pose_singular:
                    v_r = A_cur[3:, :3] @ w_p
                    vr_norm = float(np.linalg.norm(v_r))
                    g_p = float(w_p @ (A_cur[:3, 3:] @ v_r))
                    if vr_norm > 1e-6:
                        v_r_hat = v_r / vr_norm
                        er_par = abs(float(dr @ v_r_hat))
                        er_perp = float(np.linalg.norm(dr - (dr @ v_r_hat) * v_r_hat))
            df = force - force0
            f_ext = float(np.linalg.norm(df))
            if moving and chord_len >= .010 and 1.5 <= f_ext <= 18.:
                contact_steps += 1
            else:
                contact_steps = 0
            e_along = float(dp @ direction)
            e_lat = float(np.linalg.norm(dp - e_along * direction))
            constrained = contact_steps >= 2
            free_arrived = ep <= .002 and er <= .04
            singular_free_arrived = (pose_singular and vr_norm > 1e-6 and ep <= .002
                                     and er_perp <= .04 and er_par <= .65)
            constrained_arrived = (constrained and abs(e_along) <= .002
                                   and e_lat <= min(.020, .35 * chord_len)
                                   and (er <= .08 or (pose_singular and vr_norm > 1e-6
                                                      and er_perp <= .08 and er_par <= .75)))
            n = rb.steps - start
            stable = stable + 1 if free_arrived or singular_free_arrived or constrained_arrived else 0
            if skill == "wait" and n >= candidate["max_steps"]:
                return True, "wait_elapsed", {}
            if fast_grip and stable >= 1 and self._grip_converged(grip > 0, n):
                if grip > 0 and rb.finger_opening() > .002:
                    self.gap_floor = rb.finger_opening()
                return True, "stable_gap", {"fast_grip": True}
            if skill == "set_gripper" and n >= (12 if grip > 0 else 8):
                gap_stable = len(self.gaps) == 5 and np.ptp(self.gaps) <= .0006
                if gap_stable and stable >= 2:
                    if grip > 0 and min(self.gaps) > .002:
                        self.gap_floor = min(self.gaps)
                    return True, "stable_gap", {}
                # A slow but still opening/closing servo keeps the queue; an obstructed hold can stall.
                if gap_stable and stable == 0:
                    errors.append(ep + .05 * er)
                    if len(errors) == errors.maxlen and errors[0] - min(errors) < .0008:
                        return False, "segment_stall", {"position_error_m": ep, "orientation_error_rad": er}
                else:
                    errors.clear()
            if moving:
                info = {"position_error_m": float(ep), "orientation_error_rad": float(er)}
                if stable >= 2:
                    if constrained_arrived and not (free_arrived or singular_free_arrived):
                        info["lateral_deflection_m"] = round(e_lat, 4)
                    if er > (.08 if constrained else .04):
                        info["singularity_relaxed_rad"] = round(er_par, 4)
                    return True, "arrived", info
                er_stall = er_perp if (pose_singular and vr_norm > 1e-6) else er
                errors.append((max(0., e_along) + .25 * e_lat if constrained else ep) + .05 * er_stall)
                if len(errors) == errors.maxlen and errors[0] - min(errors) < .0008:
                    self._obstacle_stop = rb.steps, remaining(R, p)
                    reason = "segment_stall"
                    if coupling_sv < .02 or jac_sv < .015:
                        reason = "kinematic_reach_limit"
                        info.update(jacobian_sigma_min=round(jac_sv, 5), coupling_min_sv=round(coupling_sv, 5))
                    return False, reason, dict(info, entry_xyz_m=entry_p.tolist(),
                        target_xyz_m=pg.tolist(), actual_xyz_m=p.tolist(),
                        progress_along_target_m=float((p - entry_p) @ direction),
                        force_change_world_N=df.tolist())
            q_before = q_full[:7]
            prev_gap = np.minimum(q_before - limits[:, 0], limits[:, 1] - q_before)
            posture_base = np.clip(rb.posture, limits[:, 0] + .15, limits[:, 1] - .15)
            posture_step = posture_base
            predict = self._contact_predictor(q_full, posture_base)
            q_zero = predict(np.zeros(6))
            zero_gap = np.minimum(q_zero - limits[:, 0], limits[:, 1] - q_zero)
            brake = (prev_gap < .04) | (zero_gap < .015)
            if brake.any():
                emergency_braking |= bool(((prev_gap < .010) & (zero_gap < 0.)).any())
                base_predict, base_zero = predict, q_zero
                posture_step = self._brake_posture(q_before, limits, posture_base, brake, base_predict, base_zero,
                                                   moving=moving)
                predict = self._contact_predictor(q_full, posture_step)
                q_zero = predict(np.zeros(6))
                zero_gap = np.minimum(q_zero - limits[:, 0], limits[:, 1] - q_zero)
            rot_cap = .025 if prev_gap.min() < .04 else .1
            if constrained:
                dp_rem = pg - p_set
                step_scale = min(1., .005 / max(np.linalg.norm(dp_rem), 1e-10))
                p_set = p_set + step_scale * dp_rem
                lead = p_set - p
                lead_along = (lead @ direction) * direction
                lead_perp = lead - lead_along
                lead = lead_along + lead_perp * min(1., .004 / max(np.linalg.norm(lead_perp), 1e-10))
                # Limit the setpoint relative to the actual site, even if the
                # commanded equilibrium moved ahead of a lagging compliant arm.
                disp_p = lead * min(1., .005 / max(np.linalg.norm(lead), 1e-10))
                p_set = p + disp_p
                rot_lim = .04 if f_ext >= 3.0 else rot_cap
                rot_scale = min(1., .005 / max(ep, 1e-10), rot_lim / max(er, 1e-10))
                disp_r = rot_scale * dr
                displacement = np.r_[disp_p, disp_r]
                fraction = 1.
            else:
                pos_cap = .005
                if contact_fast and ep > .018 and f_ext < 1.2 and prev_gap.min() >= .04:
                    d_surface = self._surface_distance(checker, exclude, previous, q_full, R, p)
                    if d_surface > .022:
                        pos_cap = min(.018, .45 * (d_surface - .012), .6 * ep)
                        if pos_cap > .005 and errors.maxlen == 18:
                            # Allow six additional observed steps for settling after fast travel.
                            errors = deque(errors, maxlen=24)
                fraction = min(1., pos_cap / max(ep, 1e-10), rot_cap / max(er, 1e-10))
                displacement = np.r_[dp, dr]
                p_set = p.copy()
            if pose_singular and g_p > .2:
                cmd_0 = fraction * displacement
                cmd_p, cmd_r = cmd_0[:3], cmd_0[3:]
                opposing = float(w_p @ (A_cur[:3, 3:] @ cmd_r))
                if ep <= .003 or (w_p @ cmd_p) * opposing < 0:
                    alpha = np.clip(1. - coupling_sv / .05, 0., 1.)
                    cmd_r = cmd_r - alpha * (opposing / g_p) * v_r
                    displacement = np.r_[cmd_p, cmd_r]
                    fraction = 1.
            nominal_fraction = fraction
            fraction, q_pred, pred_gap, blocked, pinned = joint_preview(predict, q_zero, zero_gap)
            if moving and blocked.any():
                j = int(np.argmin(np.where(blocked, pred_gap, np.inf)))
                return joint_stop(j, pred_gap)
            command = fraction * displacement
            if moving:
                finger = float(np.clip((q_full[7] - q_full[8]) / 2, 0., .04))
                detail, _, baseline = check_obstacle(p, q_pred, q_zero)
                if detail and brake.any():
                    legacy_step = self._brake_posture(q_before, limits, posture_base, brake, base_predict, base_zero)
                    if not np.array_equal(posture_step, legacy_step):
                        legacy_predict = self._contact_predictor(q_full, legacy_step)
                        legacy_zero = legacy_predict(np.zeros(6))
                        legacy_gap = np.minimum(legacy_zero - limits[:, 0], limits[:, 1] - legacy_zero)
                        scale, q_trial, trial_gap, blocked, trial_pin = joint_preview(legacy_predict, legacy_zero, legacy_gap)
                        if not blocked.any() and trial_gap.min() > 0.:
                            trial_hit, _, trial_baseline = check_obstacle(p, q_trial, legacy_zero)
                            if not trial_hit:
                                posture_step, predict, q_zero, zero_gap = legacy_step, legacy_predict, legacy_zero, legacy_gap
                                fraction, q_pred, pred_gap, pinned = scale, q_trial, trial_gap, trial_pin
                                command, detail, baseline = fraction * displacement, trial_hit, trial_baseline
                if detail and (reversing or (emergency_braking and brake.any())) and fraction > 0:
                    alternative = self._recovery_step(command, detail["body"], predict, q_zero, finger, checker, exclude,
                                                      limits, prev_gap, zero_gap, initial, previous, p)
                    if alternative is not None:
                        command, q_pred = alternative
                        detail, _, baseline = check_obstacle(p, q_pred, q_zero)
                        pinned = None
                if detail:
                    self._obstacle_stop = rb.steps, remaining(R, p)
                    return False, "obstacle_clearance", detail
                nearing_pinned = nearing_pinned + 1 if pinned is not None else 0
                if nearing_pinned >= 4:
                    return joint_stop(pinned, pred_gap)
                if constrained:
                    # Carry forward the equilibrium actually sent after joint scaling or recovery.
                    p_set = p + command[:3]
            try:
                rb.step(rotvec_to_mat(command[3:]) @ R, p + command[:3], grip=grip, posture=posture_step)
            finally:
                if brake.any():
                    # The OSC retains its posture reference between commands, including across skills.
                    rb.posture = posture_base
                    rb.ctrl.update_initial_joints(posture_base)
            if why := self._self_collision():
                return False, why, {}
            q_after = rb.q()[:7]
            gap = np.minimum(q_after - limits[:, 0], limits[:, 1] - q_after)
            if moving:
                blocked = (gap <= .001) | ((gap < .01) & (gap < prev_gap - 1e-5))
            else:
                blocked = (gap < 0.) | ((gap < .01) & (gap < np.minimum(prev_gap, zero_gap) - 1e-5))
            if blocked.any():
                j = int(np.argmin(np.where(blocked, gap, np.inf)))
                return False, "joint_limit", {"joint": j + 1, "q": round(float(q_after[j]), 4),
                                              "margin_rad": round(float(gap[j]), 4)}
            if moving:
                detail, measured, _ = check_obstacle(rb.eef_pose()[1], q_pred, q_zero, q_after, baseline)
                if detail:
                    self._obstacle_stop = rb.steps, remaining(*rb.eef_pose())
                    return False, "obstacle_clearance", detail
                previous = measured
            new_force, _ = rb.wrench()
            jump = np.linalg.norm(new_force - force)
            if jump > 25.:
                return False, "wrist_force_jump", {"delta_force_N": float(jump)}
            force = new_force
            if why := self._gap_event(rb.finger_opening()):
                return False, why, {}
