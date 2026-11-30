"""7-DOF follow state machine with SE(3) One-Euro filtering and constrained QP-IK.

Pipeline per tick:
1. Robot feedback -> TCP pose + 7 joint angles/speeds + fault check.
2. Vision pose -> exposure-latency-compensated base-frame `T_B_P` -> SE(3) One-Euro
   filter (removes high-frequency jitter at rest with zero deadband bias).
3. Desired TCP target -> smooth Cartesian velocity command (with optional
   feedforward and bumpless anti-windup ramp).
4. 7-DOF constrained QP differential IK -> smooth joint speeds (deg/s) with
   proactive nullspace limit avoidance and boundary sliding (never freezes the
   whole arm on a single joint limit).
"""
from dataclasses import dataclass
import numpy as np

from config import FollowConfig
from geometry_control import (ControlLimits, VelocityController, VelocityDecision,
                              camera_geometry, compute_6dof_target,
                              compute_position_target, compute_relative_offset,
                              object_pose_in_base, validate_se3)
from kinematics import Gen3Kinematics, QPIKConfig, QPIKResult, SafeQPIKSolver
from motion_trial import check_feedback
from pose_filter import SE3OneEuroFilter
from preview_state import FeedbackHistory
from read_state import DiagnosticError


class ObservationError(ValueError):
    """Recoverable per-tick observation issue (stale/missing/invalid pose)."""


class PoseLostError(ObservationError):
    """Vision reported that the object left the view / lost tracking and is searching."""


@dataclass
class ControlCommand:
    """Resolved 7-DOF joint-velocity command plus Cartesian diagnostics."""
    joint_speeds_deg_s: np.ndarray
    desired_linear_m_s: np.ndarray
    desired_angular_rad_s: np.ndarray
    qp: QPIKResult

    @property
    def linear_m_s(self):
        return self.qp.achieved_linear_m_s

    @property
    def angular_rad_s(self):
        return self.qp.achieved_angular_rad_s


class FollowController:
    def __init__(self, mount, start_ns, config=None, control_limits=None, *,
                 bounds_m=None, center_m=None, tool_transform=None):
        self.mount = validate_se3(mount)
        self.start_ns = start_ns
        self.config = config or FollowConfig()
        ctrl = self.config.control
        self.control_limits = control_limits or ControlLimits(
            position_gain=ctrl.position_gain,
            rotation_gain=ctrl.rotation_gain,
            linear_accel_m_s2=ctrl.linear_accel_limit_m_s2,
            angular_accel_rad_s2=(np.deg2rad(ctrl.angular_accel_limit_deg_s2)
                                  if ctrl.angular_accel_limit_deg_s2 is not None else None),
            position_deadband_m=ctrl.position_deadband_m,
            rotation_deadband_rad=np.deg2rad(ctrl.rotation_deadband_deg),
            observation_timeout_s=ctrl.observation_timeout_s,
            feedback_timeout_s=ctrl.feedback_timeout_s,
            max_step_s=ctrl.max_step_s,
            continuous_deadband=ctrl.continuous_deadband,
        )
        self.velocity = VelocityController(self.control_limits)
        self.pose_filter = SE3OneEuroFilter(
            min_cutoff_pos_hz=ctrl.filter_min_cutoff_pos_hz,
            beta_pos=ctrl.filter_beta_pos,
            min_cutoff_rot_hz=ctrl.filter_min_cutoff_rot_hz,
            beta_rot=ctrl.filter_beta_rot,
            max_pos_jump_m=ctrl.filter_max_pos_jump_m,
            max_rot_jump_deg=ctrl.filter_max_rot_jump_deg,
            jump_confirm_frames=ctrl.filter_jump_confirm_frames,
        )
        self.kinematics = Gen3Kinematics(tool_transform=tool_transform)
        self.qp_ik = SafeQPIKSolver(
            self.kinematics,
            QPIKConfig(
                nullspace_weight=ctrl.nullspace_weight,
                nullspace_gain=ctrl.nullspace_gain,
                singularity_damping=ctrl.singularity_damping,
                limit_stop_margin_deg=ctrl.limit_stop_margin_deg,
                limit_slow_margin_deg=ctrl.limit_slow_margin_deg,
                braking_accel_scale=ctrl.braking_accel_scale,
                reach_safety_margin_m=ctrl.reach_safety_margin_m,
                min_base_radius_m=ctrl.min_base_radius_m,
                min_z_m=ctrl.min_z_m,
            ),
        )
        self.history = FeedbackHistory()
        self.bounds = None
        self.center = np.eye(4)
        self.set_object_geometry(bounds_m, center_m)

        self.current = None
        self.joints_deg = None
        self.joint_speeds_deg_s = None
        self.measured_linear_m_s = np.zeros(3)
        self.measured_angular_rad_s = np.zeros(3)
        self.warnings = {}
        self.offset = None
        self.reference_part = None
        self.reference_tcp = None
        self.identity = None
        self.camera = None
        self.last_packet = None
        self.active = False
        self.reason = 'WAIT_FOR_TRACKING'
        self.input_status = 'WAIT_FOR_TRACKING'
        self.last_stop_reason = None
        self.observation = None
        self._last_step_s = None
        self.last_qp = None
        self.holding_unreachable = False
        self.last_reachability = None

    def set_object_geometry(self, bounds_m, center_m=None):
        """Set or update CAD bounding box and part center (in object frame, metres)."""
        if bounds_m is not None:
            arr = np.asarray(bounds_m, dtype=float)
            if arr.shape != (2, 3) or not np.isfinite(arr).all() or np.any(arr[1] <= arr[0]):
                raise ValueError('bounds_m must be finite 2×3 increasing min/max coordinates')
            self.bounds = arr.tolist()
            if center_m is None:
                center_m = arr.mean(axis=0).tolist()
        if center_m is not None:
            center_arr = np.asarray(center_m, dtype=float)
            if center_arr.shape != (3,) or not np.isfinite(center_arr).all():
                raise ValueError('center_m must be a finite 3-vector')
            self.center = np.eye(4)
            self.center[:3, 3] = center_arr

    def feedback(self, sample, now):
        pose, joints, speeds, linear, angular_deg, warnings = check_feedback(
            sample, now, feedback_timeout_s=self.control_limits.feedback_timeout_s)
        self.current = pose
        self.joints_deg = joints
        self.joint_speeds_deg_s = speeds
        self.measured_linear_m_s = linear
        self.measured_angular_rad_s = np.deg2rad(angular_deg)
        self.warnings = warnings
        self.history.add(round(sample['request_s'] * 1e9), round(sample['receive_s'] * 1e9), pose)

    def pause(self, reason):
        if self.active:
            self.last_stop_reason = reason
        self.active = False
        self.reason = reason
        self.observation = None
        self.pose_filter.reset()
        self.qp_ik.reset()
        self._last_step_s = None
        self.holding_unreachable = False
        self.last_reachability = None

    def reset_tracking(self, now):
        if self.active:
            raise ObservationError('PAUSE_BEFORE_RESETTING_TRACKING')
        self.pause('WAIT_FOR_NEW_POSE_SESSION')
        self.start_ns = round(now * 1e9)
        self.identity = self.camera = self.last_packet = None
        self.input_status = 'WAIT_FOR_NEW_POSE_SESSION'

    def process_observation(self, packet, now):
        """Validate latest pose snapshot and compute filtered base-frame part & target poses."""
        self.observation = None
        try:
            result = self._process_observation(packet, now)
            self.input_status = 'VALID_TRACKING'
            if self.offset is None:
                self.reason = 'READY_TO_TEACH'
            elif not self.active:
                self.reason = 'READY_TO_FOLLOW_PRESS_G'
            elif self.holding_unreachable and self.last_reachability is not None:
                self.reason = f'HOLDING_UNREACHABLE:{self.last_reachability.reason}'
            else:
                self.reason = 'BOUNDARY_SLIDING' if (self.last_qp and self.last_qp.boundary_sliding) else 'FOLLOWING'
            return result
        except (KeyError, TypeError, IndexError, ValueError) as exc:
            if isinstance(exc, ObservationError):
                self.input_status = str(exc)
                raise
            self.input_status = 'INVALID_POSE_INPUT: ' + str(exc)[:160]
            raise ObservationError(self.input_status) from exc

    def _process_observation(self, packet, now):
        if not packet:
            raise ObservationError('WAITING_FOR_LIVE_TRACKING')
        if packet.get('status') == 'lost':
            raise PoseLostError('TARGET_LOST:' + str(packet.get('reason', 'SEARCHING')))
        if packet.get('stage') != 'track' or packet.get('status') != 'pose':
            raise ObservationError('WAITING_FOR_LIVE_TRACKING')

        source = packet['source']
        identity = (packet['pose_session'], source['source_session'])
        if any(not isinstance(v, str) or not v for v in identity):
            raise ObservationError('SOURCE_IDENTITY_MISSING')
        if self.identity is not None and identity != self.identity:
            raise DiagnosticError('Camera/inference session changed; press R or restart.')

        color = source['color']['host_receive_monotonic_ns']
        depth = source['depth']['host_receive_monotonic_ns']
        oldest = source['older_host_receive_ns']
        if any(type(v) is not int for v in (color, depth, oldest)) or oldest != min(color, depth):
            raise ObservationError('INVALID_SOURCE_TIMESTAMPS')
        if oldest < self.start_ns or max(color, depth) > now * 1e9:
            raise ObservationError('OLD_SESSION_OR_FUTURE_IMAGE')

        obs_cfg = self.config.observation
        if obs_cfg.max_rgbd_skew_ms is not None and abs(color - depth) > obs_cfg.max_rgbd_skew_ms * 1e6:
            raise ObservationError(f'RGBD_RECEIPT_SKEW_OVER_{obs_cfg.max_rgbd_skew_ms:g}MS')
        if now - oldest / 1e9 >= self.control_limits.observation_timeout_s:
            raise ObservationError(f'IMAGE_AGE_OVER_{self.control_limits.observation_timeout_s * 1000:g}MS')
        if not self.history.samples or now - self.history.samples[-1][0] >= self.control_limits.feedback_timeout_s:
            raise ObservationError('FEEDBACK_STALE')

        frame, sequence = int(packet['frame']), packet['sequence']
        if type(sequence) is not int or frame < 0 or sequence < 1:
            raise ObservationError('FRAME_SEQUENCE_INVALID')
        if self.last_packet is not None:
            old = self.last_packet
            if sequence < old['sequence'] or (sequence > old['sequence'] and oldest < old['source']['older_host_receive_ns']):
                raise ObservationError('FRAME_OR_CLOCK_REGRESSION')

        camera = (packet['K'], packet['image_size'])
        if self.camera is not None and self.camera != camera:
            raise DiagnosticError('Published camera intrinsics changed.')

        control_pose = packet['T_C_O']
        quality = packet.get('quality')
        depth_source = 'POSE'
        if obs_cfg.use_depth_correction:
            key = 'position' if self.config.control.follow_mode == 'position' else 'surface_position'
            corrected = packet.get(key)
            if isinstance(corrected, dict) and corrected.get('valid') is True and 'T_C_O' in corrected:
                control_pose = corrected['T_C_O']
                quality = corrected.get('quality', quality)
                depth_source = 'RGBD' if self.config.control.follow_mode == 'position' else 'CAD_RGBD'

        pose_mat = validate_se3(control_pose, 'T_C_O')
        center_C = (pose_mat @ self.center)[:3, 3]
        if center_C[2] <= 0:
            raise ObservationError('OBJECT_BEHIND_CAMERA')

        visible_fraction = None
        if obs_cfg.min_visible_box_fraction is not None and self.bounds is not None:
            geom = camera_geometry(
                pose_mat, self.center, self.bounds, *camera,
                use_pixel_edges=True,
                min_visible_box_fraction=obs_cfg.min_visible_box_fraction,
            )
            visible_fraction = geom['visible_box_fraction']
            if not geom['passed']:
                raise ObservationError('OBJECT_OUTSIDE_VIEW')

        if obs_cfg.depth_range_m is not None:
            near, far = obs_cfg.depth_range_m
            if not near <= center_C[2] <= far:
                raise ObservationError(f'OBJECT_DEPTH_OUTSIDE_{near:g}_TO_{far:g}M')

        if obs_cfg.min_depth_support_samples is not None:
            if (not isinstance(quality, dict) or
                    quality.get('samples', 0) < obs_cfg.min_depth_support_samples):
                raise ObservationError('INSUFFICIENT_DEPTH_SUPPORT')

        # Compensate RTSP exposure-to-receive latency when bracketing TCP feedback
        exposure_s = color / 1e9 - obs_cfg.camera_latency_s
        try:
            tcp_at_image = self.history.at(exposure_s, max_gap_s=self.control_limits.feedback_timeout_s)
        except ValueError:
            # Fallback to raw receipt time during initial startup before history spans latency_s
            tcp_at_image = self.history.at(color / 1e9, max_gap_s=self.control_limits.feedback_timeout_s)

        raw_part = object_pose_in_base(tcp_at_image, self.mount, pose_mat, self.center)
        filtered = self.pose_filter.update(raw_part, color / 1e9)
        part = filtered.pose

        self.identity, self.camera = identity, camera
        if self.last_packet is None or sequence > self.last_packet['sequence']:
            self.last_packet = packet

        target = None
        if self.offset is not None:
            if self.config.control.follow_mode == 'position':
                target = compute_position_target(part, self.reference_part, self.reference_tcp)
            else:
                target = compute_6dof_target(part, self.offset)

        self.observation = dict(
            part=part,
            raw_part=raw_part,
            part_linear_vel_m_s=filtered.linear_vel_m_s,
            part_angular_vel_rad_s=filtered.angular_vel_rad_s,
            target=target,
            observation_at=oldest / 1e9,
            frame=frame,
            center_C_m=center_C.tolist(),
            visible_box_fraction=visible_fraction,
            depth_source=depth_source,
        )
        return self.observation

    def set_target_offset(self):
        if self.active:
            raise ObservationError('PAUSE_BEFORE_TEACHING')
        if self.observation is None or self.current is None:
            raise ObservationError('TEACH_REQUIRES_VALID_OBSERVATION')
        self.offset = compute_relative_offset(self.observation['part'], self.current)
        self.reference_part = self.observation['part'].copy()
        self.reference_tcp = self.current.copy()
        self.observation['target'] = self.current.copy()
        self.reason = 'REFERENCE_SET_PRESS_G'
        return dict(
            follow_mode=self.config.control.follow_mode,
            T_P_G_des=self.offset.tolist(),
            T_B_P_reference=self.reference_part.tolist(),
            T_B_G_reference=self.reference_tcp.tolist(),
            tcp_to_center_m=float(np.linalg.norm(self.offset[:3, 3])),
            camera_to_center_m=float(np.linalg.norm(self.observation['center_C_m'])),
        )

    def enable_blocker(self):
        if self.offset is None:
            return 'G_REQUIRES_T_FIRST'
        if self.observation is None or self.joints_deg is None:
            return 'G_REQUIRES_VALID_OBSERVATION'
        return None

    def enable(self, now):
        if self.active:
            return
        blocker = self.enable_blocker()
        if blocker:
            raise ObservationError(blocker)
        self.active = True
        self.reason = 'FOLLOWING'
        self.last_stop_reason = None
        self.holding_unreachable = False
        self.last_reachability = None
        # Bumpless start anchored to current measured robot velocity
        self.velocity.reset(
            now,
            initial_linear_m_s=self.measured_linear_m_s,
            initial_angular_rad_s=self.measured_angular_rad_s,
        )
        self.qp_ik.reset(self.joint_speeds_deg_s)
        self._last_step_s = now

    def compute_command(self, now):
        if not self.active or self.observation is None or self.joints_deg is None:
            raise ObservationError('FOLLOWING_NOT_ENABLED')

        dt = self.config.robot.loop_period_s if self._last_step_s is None else max(1e-3, now - self._last_step_s)
        self._last_step_s = now

        # Optional rigid-body velocity feedforward (off by default: feedforward_gain=0.0)
        ff_lin = None
        ff_ang = None
        ff_gain = self.config.control.feedforward_gain
        if ff_gain > 0.0:
            v_p = self.observation['part_linear_vel_m_s']
            w_p = self.observation['part_angular_vel_rad_s']
            if self.config.control.follow_mode == 'position':
                ff_lin = ff_gain * v_p
                ff_ang = np.zeros(3)
            else:
                lever = self.observation['target'][:3, 3] - self.observation['part'][:3, 3]
                ff_lin = ff_gain * (v_p + np.cross(w_p, lever))
                ff_ang = ff_gain * w_p

        decision = self.velocity.step(
            self.observation['target'],
            self.current,
            observation_at=self.observation['observation_at'],
            feedback_at=self.history.samples[-1][0],
            now=now,
            observation_valid=True,
            feedforward_linear_m_s=ff_lin,
            feedforward_angular_rad_s=ff_ang,
        )
        if decision.stop_requested:
            raise ObservationError(decision.reason)

        ctrl = self.config.control
        reach = None
        hold_stop = False
        if ctrl.enable_reachability_guard:
            reach = self.kinematics.check_target_reachability(
                self.joints_deg,
                self.observation['target'],
                limit_stop_margin_deg=ctrl.limit_stop_margin_deg,
                reach_safety_margin_m=ctrl.reach_safety_margin_m,
                min_base_radius_m=ctrl.min_base_radius_m,
                min_z_m=ctrl.min_z_m,
                unreachable_pos_threshold_m=ctrl.unreachable_pos_threshold_m,
                unreachable_rot_threshold_deg=ctrl.unreachable_rot_threshold_deg,
                position_only=(ctrl.follow_mode == 'position'),
                currently_holding=self.holding_unreachable,
            )
            self.last_reachability = reach
            hold_stop = (reach.status == 'UNREACHABLE')
        self.holding_unreachable = hold_stop

        if hold_stop:
            # Smoothly decelerate current velocity toward zero (bumpless, zero jerk)
            cmd_lin, cmd_ang = self.velocity.decelerate_to_zero(dt)
        else:
            cmd_lin, cmd_ang = decision.linear_m_s, decision.angular_rad_s

        qp_res = self.qp_ik.solve(
            self.joints_deg,
            cmd_lin,
            cmd_ang,
            joint_speed_limits_deg_s=self.control_limits.joint_speed_limits_deg_s,
            joint_accel_limits_deg_s2=self.control_limits.joint_accel_limits_deg_s2,
            dt=dt,
            measured_tcp_pos=self.current[:3, 3],
            measured_joint_speeds_deg_s=self.joint_speeds_deg_s,
            linear_accel_m_s2=self.control_limits.linear_accel_m_s2,
            hold_stop=hold_stop,
        )
        qp_res.reachability_reason = reach.reason if reach is not None else 'OK'
        self.last_qp = qp_res

        # Anti-windup: anchor Cartesian velocity shaper when holding or sliding so
        # returning to the safe zone ramps smoothly from actual velocity with zero jump.
        if hold_stop:
            self.velocity.anchor_velocity(qp_res.achieved_linear_m_s, qp_res.achieved_angular_rad_s)
            self.reason = f'HOLDING_UNREACHABLE:{qp_res.reachability_reason}'
        elif qp_res.boundary_sliding:
            self.velocity.anchor_velocity(qp_res.achieved_linear_m_s, qp_res.achieved_angular_rad_s)
            self.reason = 'BOUNDARY_SLIDING'
        else:
            self.reason = 'FOLLOWING'

        return ControlCommand(
            joint_speeds_deg_s=qp_res.joint_speeds_deg_s,
            desired_linear_m_s=cmd_lin,
            desired_angular_rad_s=cmd_ang,
            qp=qp_res,
        )
