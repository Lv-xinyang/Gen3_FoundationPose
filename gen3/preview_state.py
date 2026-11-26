"""Read-only preview math/state, with approximate host-time feedback matching.

No robot client or send function exists here. Receipt time is NOT exposure time;
the preview is restricted to a stationary arm and nominal mounting geometry.
"""
from collections import deque
import math

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from follow_core import (VelocityPreview, camera_geometry, follow_target, inverse,
                         part_in_base, pose_error, rigid, teach_offset)


def sdk_pose(raw, prefix="tool_pose_"):
    result = np.eye(4)
    result[:3, 3] = [raw[prefix + axis] for axis in "xyz"]
    # x-y-z fixed-axis rotations: Rz(theta_z) Ry(theta_y) Rx(theta_x).
    result[:3, :3] = Rotation.from_euler(
        "xyz", [raw[prefix + "theta_" + axis] for axis in "xyz"], degrees=True).as_matrix()
    return rigid(result)


class FeedbackHistory:
    def __init__(self):
        self.samples = deque(maxlen=400)

    def add(self, request_ns, receive_ns, transform):
        if receive_ns < request_ns or request_ns < 0:
            raise ValueError("Invalid feedback read times")
        stamp = (request_ns + receive_ns) / 2e9
        value = (stamp, rigid(transform), (receive_ns - request_ns) / 1e9)
        if self.samples and stamp < self.samples[-1][0]:
            raise ValueError("Feedback clock regressed")
        if self.samples and stamp == self.samples[-1][0]:
            self.samples[-1] = value
        else:
            self.samples.append(value)

    def at(self, stamp):
        """No extrapolation; midpoint times only approximate the feedback time."""
        for left, right in zip(self.samples, list(self.samples)[1:]):
            if left[0] <= stamp <= right[0]:
                if right[0] - left[0] > .15 or max(left[2], right[2]) > .1:
                    raise ValueError("Feedback bracket too uncertain")
                weight = (stamp - left[0]) / (right[0] - left[0])
                result = np.eye(4)
                result[:3, 3] = (1 - weight) * left[1][:3, 3] + weight * right[1][:3, 3]
                rotations = Rotation.from_matrix(np.stack((left[1][:3, :3], right[1][:3, :3])))
                result[:3, :3] = Slerp([0, 1], rotations)(weight).as_matrix()
                return result
        raise ValueError("No feedback bracket for image receipt time")


class PreviewState:
    def __init__(self, T_G_C, start_ns):
        self.mount = rigid(T_G_C)
        self.start_ns = start_ns
        self.history = FeedbackHistory()
        self.center = np.eye(4)
        self.center[:3, 3] = [.09, .07, .019]
        self.bounds = [[0, 0, 0], [.18, .14, .038]]
        self.identity = None
        self.last_sequence = -1
        self.last_frame = -1
        self.last_source_ns = -1
        self.good_frames = 0
        self.offset = self.initial_tcp = self.initial_center_C = None
        self.robot_origin = None
        self.controller = VelocityPreview()
        self.arm_problem = None
        self.quiet_since = None
        self.last_feedback_receive_ns = None
        self.minimum_source_ns = start_ns

    def feedback(self, request_ns, receive_ns, raw):
        from read_state import fault_summary
        if len(raw.get("actuators", [])) != 7 or "base" not in raw:
            raise ValueError("Incomplete seven-joint feedback")
        base = raw["base"]
        pose = sdk_pose(base)
        self.history.add(request_ns, receive_ns, pose)
        if self.robot_origin is None:
            self.robot_origin = pose.copy()
        position, angle = pose_error(pose, self.robot_origin)
        alerts = fault_summary(raw)
        velocity = [joint["velocity"] for joint in raw["actuators"]]
        quiet = (np.isfinite(velocity).all() and max(abs(x) for x in velocity) <= .1
                 and base.get("active_state") == "ARMSTATE_SERVOING_READY"
                 and not alerts["nonzero_faults"] and not alerts["nonzero_warnings"])
        # A gap in observation cannot establish continuous stationary feedback.
        if (not quiet or self.quiet_since is None or self.last_feedback_receive_ns is None or
                receive_ns - self.last_feedback_receive_ns > 150_000_000):
            self.quiet_since = receive_ns / 1e9 if quiet else None
        self.last_feedback_receive_ns = receive_ns
        problem = None
        if not np.isfinite(velocity).all():
            problem = "INVALID_ROBOT_FEEDBACK"
        elif (np.linalg.norm(position) > .002 or np.linalg.norm(angle) > math.radians(1)
              or max(abs(x) for x in velocity) > .1):
            problem = "ARM_MOVED_RESTART_PREVIEW"
        elif base.get("active_state") != "ARMSTATE_SERVOING_READY":
            problem = "ARM_NOT_IDLE_RESTART_PREVIEW"
        elif alerts["nonzero_faults"] or alerts["nonzero_warnings"]:
            problem = "ROBOT_ALERT_RESTART_PREVIEW"
        if problem and self.arm_problem is None:
            self.arm_problem = problem

    def rebaseline(self, now):
        """Explicit local R key only; no robot reset, warning clear or motion RPC.

        Require fresh, quiet, ready, alert-free feedback for at least 0.5 s.
        A changed camera/inference session still requires restarting the reader.
        Previously taught offsets are discarded and old images cannot be reused.
        """
        if self.arm_problem == 'SOURCE_RESTARTED_RESTART_PREVIEW':
            return self.pause(self.arm_problem)
        if (not math.isfinite(now) or self.last_feedback_receive_ns is None or
                not 0 <= now - self.last_feedback_receive_ns / 1e9 < .1 or
                self.quiet_since is None or now - self.quiet_since < .5):
            return self.pause('R_REJECTED_WAIT_FOR_FRESH_IDLE_ALERT_FREE_FEEDBACK_0.5S')
        self.robot_origin = self.history.samples[-1][1].copy()
        self.arm_problem = None
        self.minimum_source_ns = max(self.start_ns, round(now * 1e9))
        return self.pause('ROBOT_REFERENCE_RESET_WAIT_FOR_NEW_POSES_THEN_T')

    def pause(self, reason):
        self.offset = self.initial_tcp = self.initial_center_C = None
        self.good_frames = 0
        return dict(state="PREVIEW_PAUSED", reason=reason, motion_enabled=False)

    def evaluate(self, packet, now, teach=False):
        if self.arm_problem:
            return self.pause(self.arm_problem)
        if not packet:
            return self.pause("WAITING_FOR_POSE")
        if packet.get("status") == "closed":
            return self.pause("POSE_PROCESS_CLOSED")
        if packet.get("stage") != "track":
            return self.pause("INITIALIZING_HOLD_OBJECT_STILL")
        try:
            if packet["schema"] != "foundationpose-preview-v1" or packet["convention"] != "object_to_camera; OpenCV axes; translation in metres":
                return self.pause("POSE_SCHEMA_MISMATCH")
            source = packet["source"]
            if source["clock"] != "host_monotonic" or source["pairing"] != "host_receive_times_only":
                return self.pause("UNKNOWN_SOURCE_CLOCK")
            identity = (packet["pose_session"], source["source_session"])
            if any(not isinstance(item, str) or not item for item in identity):
                return self.pause("MISSING_SOURCE_SESSION")
            if self.identity is None:
                self.identity = identity
            elif self.identity != identity:
                self.arm_problem = "SOURCE_RESTARTED_RESTART_PREVIEW"
                return self.pause(self.arm_problem)
            frame, sequence = int(packet["frame"]), int(packet["sequence"])
            color_ns = source["color"]["host_receive_monotonic_ns"]
            depth_ns = source["depth"]["host_receive_monotonic_ns"]
            oldest_ns = source["older_host_receive_ns"]
            if (any(type(value) is not int for value in (color_ns, depth_ns, oldest_ns)) or
                    oldest_ns != min(color_ns, depth_ns) or int(source["frame"]) != frame):
                return self.pause("SOURCE_FRAME_MISMATCH")
            if (min(color_ns, depth_ns) < self.start_ns or max(color_ns, depth_ns) / 1e9 > now):
                return self.pause("OLD_SESSION_OR_FUTURE_IMAGE")
            if min(color_ns, depth_ns) < self.minimum_source_ns:
                return self.pause("WAITING_FOR_POST_RESET_IMAGE")
            if abs(color_ns - depth_ns) > 50_000_000:
                return self.pause("RGBD_RECEIPT_SKEW")
            if frame < self.last_frame or sequence < self.last_sequence or oldest_ns < self.last_source_ns:
                return self.pause("FRAME_OR_CLOCK_REGRESSION")
            if frame == self.last_frame and sequence != self.last_sequence:
                return self.pause("REUSED_FRAME")
            if frame > self.last_frame and sequence <= self.last_sequence:
                return self.pause("REUSED_SEQUENCE")
            if now - oldest_ns / 1e9 >= .3:
                return self.pause("IMAGE_RECEIPT_AGE_OVER_300MS")
            if not self.history.samples or now - self.history.samples[-1][0] >= .1:
                return self.pause("FEEDBACK_OVER_100MS")
            geometry = camera_geometry(packet["T_C_O"], self.center, self.bounds,
                                       packet["K"], packet["image_size"], margin_px=5)
            if not geometry["passed"]:
                return self.pause("GEOMETRY: " + ",".join(geometry["reasons"]))
            at_image = self.history.at(color_ns / 1e9)
            part = part_in_base(at_image, self.mount, packet["T_C_O"], self.center)
            if frame != self.last_frame:
                self.good_frames += 1
            self.last_frame, self.last_sequence, self.last_source_ns = frame, sequence, oldest_ns
            current = self.history.samples[-1][1]
            result = dict(motion_enabled=False, frame=frame,
                          receipt_age_ms=(now - oldest_ns / 1e9) * 1000,
                          center_C_m=geometry["center_C_m"], T_B_P_nominal=part.tolist())
            if self.offset is None:
                if self.good_frames < 3:
                    return dict(result, state="WAITING", reason="WAIT_FOR_3_NEW_GEOMETRICALLY_VALID_POSES")
                if not teach:
                    return dict(result, state="READY_TO_TEACH", reason="CHECK_BOX_THEN_PRESS_T_IN_THIS_TERMINAL")
                self.offset = teach_offset(part, current)
                self.initial_tcp = current.copy()
                self.initial_center_C = np.array(geometry["center_C_m"])
                self.controller.reset(now)
                return dict(result, state="REFERENCE_SET", reason="MOVE_OBJECT_SLOWLY_KEEP_ARM_STILL",
                            T_P_G_des=self.offset.tolist(),
                            reference_tcp_to_center_m=float(np.linalg.norm(self.offset[:3, 3])),
                            reference_camera_to_center_m=float(np.linalg.norm(self.initial_center_C)),
                            reference_camera_center_z_m=float(self.initial_center_C[2]))
            target = follow_target(part, self.offset)
            decision = self.controller.step(target, current, observation_at=oldest_ns / 1e9,
                feedback_at=self.history.samples[-1][0], now=now, observation_valid=True)
            if decision.stop_requested:
                return self.pause(decision.reason)
            _, angle = pose_error(target, self.initial_tcp)
            return dict(result, state="PREVIEW_ONLY", reason="NOMINAL_GEOMETRY_NOT_VALIDATED_FOR_MOTION",
                        T_B_G_target_nominal=target.tolist(),
                        target_delta_B_mm=((target[:3, 3] - self.initial_tcp[:3, 3]) * 1000).tolist(),
                        center_delta_C_mm=((np.array(geometry["center_C_m"]) - self.initial_center_C) * 1000).tolist(),
                        target_rotation_delta_deg=float(np.rad2deg(np.linalg.norm(angle))),
                        preview_linear_m_s=decision.linear_m_s.tolist(),
                        preview_angular_rad_s=decision.angular_rad_s.tolist())
        except (ValueError, KeyError, TypeError, IndexError):
            return self.pause("INVALID_OR_UNMATCHED_INPUT")
