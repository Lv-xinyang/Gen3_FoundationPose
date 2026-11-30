"""Read-only preview math/state and feedback timestamp interpolation."""
from collections import deque
import math

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from config import FollowConfig
from geometry_control import (ControlLimits, VelocityController,
                              compute_6dof_target, compute_relative_offset,
                              object_pose_in_base, pose_error, validate_se3)


def sdk_pose(raw, prefix='tool_pose_'):
    result = np.eye(4)
    result[:3, 3] = [raw[prefix + axis] for axis in 'xyz']
    # x-y-z fixed-axis rotations: Rz(theta_z) Ry(theta_y) Rx(theta_x).
    result[:3, :3] = Rotation.from_euler(
        'xyz', [raw[prefix + 'theta_' + axis] for axis in 'xyz'], degrees=True).as_matrix()
    return validate_se3(result)


class FeedbackHistory:
    def __init__(self):
        self.samples = deque(maxlen=400)

    def add(self, request_ns, receive_ns, transform):
        if receive_ns < request_ns or request_ns < 0:
            raise ValueError('Invalid feedback read times')
        stamp = (request_ns + receive_ns) / 2e9
        value = (stamp, validate_se3(transform), (receive_ns - request_ns) / 1e9)
        if self.samples and stamp < self.samples[-1][0]:
            raise ValueError('Feedback clock regressed')
        if self.samples and stamp == self.samples[-1][0]:
            self.samples[-1] = value
        else:
            self.samples.append(value)

    def at(self, stamp, *, max_gap_s=0.2):
        """Interpolate TCP pose at `stamp` between two bracketing feedback samples."""
        for left, right in zip(self.samples, list(self.samples)[1:]):
            if left[0] <= stamp <= right[0]:
                if right[0] - left[0] > max_gap_s or max(left[2], right[2]) > max_gap_s:
                    raise ValueError('Feedback bracket gap exceeded max_gap_s')
                span = right[0] - left[0]
                weight = 0.0 if span == 0 else (stamp - left[0]) / span
                result = np.eye(4)
                result[:3, 3] = (1 - weight) * left[1][:3, 3] + weight * right[1][:3, 3]
                rotations = Rotation.from_matrix(np.stack((left[1][:3, :3], right[1][:3, :3])))
                result[:3, :3] = Slerp([0, 1], rotations)(weight).as_matrix()
                return result
        raise ValueError('No feedback bracket for image receipt time')


class PreviewState:
    """Read-only target preview state without hardcoded object dimensions or latches."""
    def __init__(self, T_G_C, start_ns, config=None, control_limits=None, *,
                 bounds_m=None, center_m=None):
        self.mount = validate_se3(T_G_C)
        self.start_ns = start_ns
        self.config = config or FollowConfig()
        self.control_limits = control_limits or ControlLimits(
            position_gain=self.config.control.position_gain,
            rotation_gain=self.config.control.rotation_gain,
            position_deadband_m=self.config.control.position_deadband_m,
            rotation_deadband_rad=math.radians(self.config.control.rotation_deadband_deg),
            observation_timeout_s=self.config.control.observation_timeout_s,
            feedback_timeout_s=self.config.control.feedback_timeout_s,
            max_step_s=self.config.control.max_step_s,
            continuous_deadband=self.config.control.continuous_deadband,
        )
        self.history = FeedbackHistory()
        self.bounds = bounds_m
        self.center = np.eye(4)
        if center_m is not None:
            self.center[:3, 3] = center_m
        elif bounds_m is not None:
            self.center[:3, 3] = np.asarray(bounds_m, dtype=float).mean(axis=0)
        self.identity = None
        self.last_sequence = -1
        self.offset = self.initial_tcp = self.initial_center_C = None
        self.controller = VelocityController(self.control_limits)
        self.faults = {}
        self.warnings = {}
        self.minimum_source_ns = start_ns

    def set_object_geometry(self, bounds_m, center_m=None):
        self.bounds = bounds_m
        if center_m is not None:
            self.center = np.eye(4)
            self.center[:3, 3] = center_m
        elif bounds_m is not None:
            self.center = np.eye(4)
            self.center[:3, 3] = np.asarray(bounds_m, dtype=float).mean(axis=0)

    def feedback(self, request_ns, receive_ns, raw):
        from read_state import fault_summary
        if len(raw.get('actuators', [])) != 7 or 'base' not in raw:
            raise ValueError('Incomplete seven-joint feedback')
        pose = sdk_pose(raw['base'])
        self.history.add(request_ns, receive_ns, pose)
        alerts = fault_summary(raw)
        self.faults = alerts['nonzero_faults']
        self.warnings = alerts['nonzero_warnings']

    def rebaseline(self, now):
        self.minimum_source_ns = max(self.start_ns, round(now * 1e9))
        self.identity = None
        self.last_sequence = -1
        return self.pause('PREVIEW_RESET_WAIT_FOR_NEW_POSES_THEN_T')

    def pause(self, reason):
        self.offset = self.initial_tcp = self.initial_center_C = None
        return dict(state='PREVIEW_PAUSED', reason=reason, motion_enabled=False)

    def evaluate(self, packet, now, teach=False):
        if self.faults:
            return self.pause(f'ROBOT_FAULT: {self.faults}')
        if not packet:
            return self.pause('WAITING_FOR_POSE')
        if packet.get('status') == 'closed':
            return self.pause('POSE_PROCESS_CLOSED')
        if packet.get('stage') != 'track':
            return self.pause('WAITING_FOR_TRACKING')
        try:
            source = packet['source']
            identity = (packet['pose_session'], source['source_session'])
            if any(not isinstance(item, str) or not item for item in identity):
                return self.pause('MISSING_SOURCE_SESSION')
            if self.identity is None:
                self.identity = identity
            elif self.identity != identity:
                return self.pause('SOURCE_RESTARTED_PRESS_R')
            frame, sequence = int(packet['frame']), int(packet['sequence'])
            color_ns = source['color']['host_receive_monotonic_ns']
            depth_ns = source['depth']['host_receive_monotonic_ns']
            oldest_ns = source['older_host_receive_ns']
            if any(type(value) is not int for value in (color_ns, depth_ns, oldest_ns)) or oldest_ns != min(color_ns, depth_ns):
                return self.pause('INVALID_SOURCE_TIMESTAMPS')
            if oldest_ns < self.minimum_source_ns or max(color_ns, depth_ns) / 1e9 > now:
                return self.pause('OLD_OR_FUTURE_IMAGE')
            skew_ms = self.config.observation.max_rgbd_skew_ms
            if skew_ms is not None and abs(color_ns - depth_ns) > skew_ms * 1e6:
                return self.pause('RGBD_RECEIPT_SKEW')
            if sequence < self.last_sequence:
                return self.pause('SEQUENCE_REGRESSION')
            if now - oldest_ns / 1e9 >= self.control_limits.observation_timeout_s:
                return self.pause('IMAGE_STALE')
            if not self.history.samples or now - self.history.samples[-1][0] >= self.control_limits.feedback_timeout_s:
                return self.pause('FEEDBACK_STALE')

            pose_mat = validate_se3(packet['T_C_O'], 'T_C_O')
            center_C = (pose_mat @ self.center)[:3, 3]
            if center_C[2] <= 0:
                return self.pause('OBJECT_BEHIND_CAMERA')
            at_image = self.history.at(color_ns / 1e9, max_gap_s=self.control_limits.feedback_timeout_s)
            part = object_pose_in_base(at_image, self.mount, pose_mat, self.center)
            self.last_sequence = sequence
            current = self.history.samples[-1][1]
            result = dict(
                motion_enabled=False,
                frame=frame,
                receipt_age_ms=(now - oldest_ns / 1e9) * 1000.0,
                center_C_m=center_C.tolist(),
                T_B_P_nominal=part.tolist(),
                warnings=self.warnings,
            )
            if self.offset is None:
                if not teach:
                    return dict(result, state='READY_TO_TEACH', reason='PRESS_T_TO_SET_REFERENCE')
                self.offset = compute_relative_offset(part, current)
                self.initial_tcp = current.copy()
                self.initial_center_C = center_C.copy()
                self.controller.reset(now)
                return dict(
                    result, state='REFERENCE_SET', reason='REFERENCE_RECORDED',
                    T_P_G_des=self.offset.tolist(),
                    reference_tcp_to_center_m=float(np.linalg.norm(self.offset[:3, 3])),
                    reference_camera_to_center_m=float(np.linalg.norm(self.initial_center_C)),
                    reference_camera_center_z_m=float(self.initial_center_C[2]),
                )
            target = compute_6dof_target(part, self.offset)
            decision = self.controller.step(
                target, current, observation_at=oldest_ns / 1e9,
                feedback_at=self.history.samples[-1][0], now=now, observation_valid=True,
            )
            if decision.stop_requested:
                return self.pause(decision.reason)
            _, angle = pose_error(target, self.initial_tcp)
            return dict(
                result, state='PREVIEW_ONLY', reason='OK',
                T_B_G_target_nominal=target.tolist(),
                target_delta_B_mm=((target[:3, 3] - self.initial_tcp[:3, 3]) * 1000.0).tolist(),
                center_delta_C_mm=((center_C - self.initial_center_C) * 1000.0).tolist(),
                target_rotation_delta_deg=float(np.rad2deg(np.linalg.norm(angle))),
                preview_linear_m_s=decision.linear_m_s.tolist(),
                preview_angular_rad_s=decision.angular_rad_s.tolist(),
            )
        except (ValueError, KeyError, TypeError, IndexError):
            return self.pause('INVALID_OR_UNMATCHED_INPUT')
