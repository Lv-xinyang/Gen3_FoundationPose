"""Minimal, transparent follow state machine (no network I/O).

Stripped of hidden filters, stationary holds, joint governors, boundary
braking machines, and hardcoded object/workspace cages. Every active rule
comes directly from FollowConfig + ControlLimits.
"""
import numpy as np

from config import FollowConfig
from follow_core import (ControlLimits, VelocityController, camera_geometry,
                         follow_target, part_in_base, position_follow_target,
                         rigid, teach_offset)
from motion_trial import check_feedback
from preview_state import FeedbackHistory
from read_state import DiagnosticError


class ObservationError(ValueError):
    """Recoverable per-tick observation issue (stale/missing/invalid pose)."""


class PoseLostError(ObservationError):
    """Vision reported that the object left the view / lost tracking and is searching."""


class FollowState:
    def __init__(self, mount, start_ns, config=None, control_limits=None, *,
                 bounds_m=None, center_m=None):
        self.mount = rigid(mount)
        self.start_ns = start_ns
        self.config = config or FollowConfig()
        self.control_limits = control_limits or ControlLimits(
            position_gain=self.config.control.position_gain,
            rotation_gain=self.config.control.rotation_gain,
            position_deadband_m=self.config.control.position_deadband_m,
            rotation_deadband_rad=np.deg2rad(self.config.control.rotation_deadband_deg),
            observation_timeout_s=self.config.control.observation_timeout_s,
            feedback_timeout_s=self.config.control.feedback_timeout_s,
            max_step_s=self.config.control.max_step_s,
            continuous_deadband=self.config.control.continuous_deadband,
        )
        self.velocity = VelocityController(self.control_limits)
        self.history = FeedbackHistory()
        self.bounds = None
        self.center = np.eye(4)
        self.set_object_geometry(bounds_m, center_m)

        self.current = None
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
        pose, _, _, _, _, warnings = check_feedback(
            sample, now, feedback_timeout_s=self.control_limits.feedback_timeout_s)
        self.current = pose
        self.warnings = warnings
        self.history.add(round(sample['request_s'] * 1e9), round(sample['receive_s'] * 1e9), pose)

    def pause(self, reason):
        if self.active:
            self.last_stop_reason = reason
        self.active = False
        self.reason = reason
        self.observation = None

    def reset_tracking(self, now):
        if self.active:
            raise ObservationError('PAUSE_BEFORE_RESETTING_TRACKING')
        self.pause('WAIT_FOR_NEW_POSE_SESSION')
        self.start_ns = round(now * 1e9)
        self.identity = self.camera = self.last_packet = None
        self.input_status = 'WAIT_FOR_NEW_POSE_SESSION'

    def inspect(self, packet, now):
        """Validate latest pose snapshot and compute base-frame part & target poses."""
        self.observation = None
        try:
            result = self._inspect(packet, now)
            self.input_status = 'VALID_TRACKING'
            if self.offset is None:
                self.reason = 'READY_TO_TEACH'
            elif not self.active:
                self.reason = 'READY_TO_FOLLOW_PRESS_G'
            else:
                self.reason = 'FOLLOWING'
            return result
        except (KeyError, TypeError, IndexError, ValueError) as exc:
            if isinstance(exc, ObservationError):
                self.input_status = str(exc)
                raise
            self.input_status = 'INVALID_POSE_INPUT: ' + str(exc)[:160]
            raise ObservationError(self.input_status) from exc

    def _inspect(self, packet, now):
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

        # Depth correction: use it when enabled & valid, otherwise fall back cleanly to raw T_C_O.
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

        pose_mat = rigid(control_pose, 'T_C_O')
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

        tcp_at_image = self.history.at(color / 1e9, max_gap_s=self.control_limits.feedback_timeout_s)
        part = part_in_base(tcp_at_image, self.mount, pose_mat, self.center)

        self.identity, self.camera = identity, camera
        if self.last_packet is None or sequence > self.last_packet['sequence']:
            self.last_packet = packet

        target = None
        if self.offset is not None:
            if self.config.control.follow_mode == 'position':
                target = position_follow_target(part, self.reference_part, self.reference_tcp)
            else:
                target = follow_target(part, self.offset)

        self.observation = dict(
            part=part,
            target=target,
            observation_at=oldest / 1e9,
            frame=frame,
            center_C_m=center_C.tolist(),
            visible_box_fraction=visible_fraction,
            depth_source=depth_source,
        )
        return self.observation

    def teach(self):
        if self.active:
            raise ObservationError('PAUSE_BEFORE_TEACHING')
        if self.observation is None or self.current is None:
            raise ObservationError('TEACH_REQUIRES_VALID_OBSERVATION')
        self.offset = teach_offset(self.observation['part'], self.current)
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
        if self.observation is None:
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
        self.velocity.reset(now)

    def step(self, now):
        if not self.active or self.observation is None:
            raise ObservationError('FOLLOWING_NOT_ENABLED')
        decision = self.velocity.step(
            self.observation['target'],
            self.current,
            observation_at=self.observation['observation_at'],
            feedback_at=self.history.samples[-1][0],
            now=now,
            observation_valid=True,
        )
        if decision.stop_requested:
            raise ObservationError(decision.reason)
        return decision
