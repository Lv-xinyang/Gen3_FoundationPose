"""Position-follow demo, with optional full-pose mode. No network operations."""
from dataclasses import dataclass
import math

import numpy as np

from follow_core import (PreviewLimits, VelocityPreview, camera_geometry, follow_target, limit_position_target,
                         part_in_base, pose_error, position_follow_target, rigid, teach_offset)
from motion_trial import check_feedback
from preview_state import FeedbackHistory
from read_state import DiagnosticError
from orientation_filter import OrientationFilter
from target_hold import TargetHold
from joint_governor import JointGovernor


@dataclass(frozen=True)
class DemoLimits:
    speed_mm_s: float = 100.
    angular_deg_s: float | None = None
    radius_mm: float = 0.  # Zero disables the optional start-relative translation radius.
    rotation_deg: float | None = None
    seconds: float = 0.  # Optional session timer; zero disables it.
    image_age_ms: float = 400.  # Measured low-speed demo latency budget.
    follow_mode: str = 'position'
    workspace_policy: str = 'limit'
    position_gain: float | None = None
    accel_mm_s2: float | None = None
    rotation_gain: float | None = None
    angular_accel_deg_s2: float | None = None
    rotation_deadband_deg: float | None = None
    rotation_filter_ms: float = 80.
    target_hold_mm: float = 3.
    target_hold_deg: float = 1.2

    def __post_init__(self):
        position_only = self.follow_mode == 'position'
        defaults = dict(angular_deg_s=2. if position_only else 10.,
                        rotation_deg=12. if position_only else 0.,
                        rotation_gain=.5 if position_only else 2.,
                        angular_accel_deg_s2=5. if position_only else 30.,
                        rotation_deadband_deg=2. if position_only else 1.)
        for name, value in defaults.items():
            if getattr(self, name) is None:
                object.__setattr__(self, name, value)
        if self.follow_mode not in ('position', 'pose'):
            raise ValueError('follow_mode must be position or pose')
        if self.workspace_policy not in ('limit', 'stop'):
            raise ValueError('workspace_policy must be limit or stop')
        ranges = dict(speed_mm_s=(1, 150), angular_deg_s=(.2, 20),
                      rotation_deg=(0, 180), image_age_ms=(100, 500),
                      rotation_gain=(.1, 6), angular_accel_deg_s2=(1, 90),
                      rotation_deadband_deg=(0, 5), rotation_filter_ms=(0, 500),
                      target_hold_mm=(0, 10), target_hold_deg=(0, 5))
        for name, (low, high) in ranges.items():
            value = getattr(self, name)
            if not math.isfinite(value) or not low <= value <= high:
                raise ValueError(f'{name} must be in {low}..{high}')
        if not math.isfinite(self.radius_mm) or not (self.radius_mm == 0 or 10 <= self.radius_mm <= 300):
            raise ValueError('radius_mm must be 0 (disabled) or in 10..300')
        if not math.isfinite(self.seconds) or self.seconds < 0:
            raise ValueError('seconds must be finite and nonnegative; 0 disables the timer')
        for name, low, high in (('position_gain', .1, 6), ('accel_mm_s2', 10, 600)):
            value = getattr(self, name)
            if value is not None and (not math.isfinite(value) or not low <= value <= high):
                raise ValueError(f'{name} must be in {low}..{high}')

    def joint_speed_reference_deg_s(self):
        # The governor starts slowing at 75% of this reference.
        return max(20., min(60., self.speed_mm_s * .4))

    def velocity_limits(self):
        position_only = self.follow_mode == 'position'
        gain = self.position_gain if self.position_gain is not None else 3.
        accel = self.accel_mm_s2 if self.accel_mm_s2 is not None else 300.
        return PreviewLimits(position_gain=gain,
                             rotation_gain=self.rotation_gain,
                             linear_speed_m_s=self.speed_mm_s / 1000,
                             angular_speed_rad_s=math.radians(self.angular_deg_s),
                             observation_timeout_s=self.image_age_ms / 1000,
                             linear_accel_m_s2=accel / 1000,
                             position_deadband_m=.002 if position_only else .003,
                             rotation_deadband_rad=math.radians(self.rotation_deadband_deg),
                             angular_accel_rad_s2=math.radians(self.angular_accel_deg_s2),
                             continuous_deadband=True)


class ObservationError(ValueError):
    pass


class BoundaryObservationError(ObservationError):
    """Only the taught, depth-supported target distance or visible area failed."""


def demo_feedback(sample, now, *, stationary, connection_id=None):
    # MANUALLY_CONTROLLED can persist after Stop on this firmware. The label
    # alone is not evidence of movement or exclusive ownership. Before our
    # initial Stop, require measured stillness; afterwards check our known ID.
    result = check_feedback(sample, now, command_connection_id=connection_id)
    _, _, speeds, linear, angular = result
    if stationary and (np.max(np.abs(speeds)) > .05 or np.linalg.norm(linear) > .0002 or
                       np.linalg.norm(angular) > .1):
        raise DiagnosticError('Robot is moving; stationary feedback required before enable.')
    return result


class FollowState:
    DEPTH_RANGE_M = (.30, .90)
    FOLLOW_VISIBLE_FRACTION = .85
    BOUNDARY_FRAMES = 3
    BOUNDARY_SECONDS = .30

    def __init__(self, mount, start_ns, limits=None):
        self.mount, self.start_ns = rigid(mount), start_ns
        self.limits = limits or DemoLimits()
        self.velocity = VelocityPreview(self.limits.velocity_limits())
        self.orientation_filter = OrientationFilter(self.limits.rotation_filter_ms / 1000)
        self.target_hold = TargetHold(self.limits.target_hold_mm/1000,
                                     math.radians(self.limits.target_hold_deg))
        self.joint_governor = JointGovernor(self.limits.joint_speed_reference_deg_s())
        self.held_part = self.hold_status = None
        self.filtered_part = None
        self.history = FeedbackHistory()
        self.center = np.eye(4)
        self.center[:3, 3] = [.09, .07, .019]
        self.bounds = [[0, 0, 0], [.18, .14, .038]]
        self.connection_id = None
        self.origin = self.current = None
        self.offset = None
        self.reference_part = self.reference_tcp = None
        self.identity = self.camera = None
        self.last_packet = self.last_part = None
        self.good_frames = 0
        self.teach_frames = 0
        self.boundary_since = None
        self.boundary_reason = None
        self.boundary_frames = 0
        self.active = False
        self.reason = 'WAIT_FOR_TRACKING'
        self.started_at = None
        self.observation = None
        self.input_status = 'WAIT_FOR_TRACKING'
        self.last_stop_reason = None
        self.progress_pose = self.progress_at = None

    def feedback(self, sample, now):
        pose, joints, speeds, linear, angular = demo_feedback(
            sample, now, stationary=not self.active, connection_id=self.connection_id)
        if self.origin is None:
            self.origin = pose.copy()
        self.in_workspace(pose, 'MEASURED_TCP')
        # Joint speeds feed the governor below. Check measured TCP motion independently.
        violations = []
        linear_limit = self.limits.speed_mm_s * 2 + 5
        angular_limit = self.limits.angular_deg_s * 2 + 1
        if np.linalg.norm(linear)*1000 > linear_limit:
            violations.append(f'TCP linear speed {np.linalg.norm(linear)*1000:.3f} mm/s (limit {linear_limit:g})')
        if np.linalg.norm(angular) > angular_limit:
            violations.append(f'TCP angular speed {np.linalg.norm(angular):.3f} deg/s (limit {angular_limit:g})')
        if violations:
            raise DiagnosticError('Measured motion exceeded the demo limits: ' + '; '.join(violations))
        joint_status = self.joint_governor.update(joints, speeds, now)
        if self.active and joint_status['stop_reason']:
            raise ObservationError(joint_status['stop_reason'])
        self.current = pose
        self.history.add(round(sample['request_s'] * 1e9), round(sample['receive_s'] * 1e9), pose)

    def in_workspace(self, pose, label):
        if self.origin is None:
            return
        dp, dr = pose_error(pose, self.origin)
        if ((self.limits.radius_mm > 0 and np.linalg.norm(dp) > self.limits.radius_mm / 1000) or
                (self.limits.rotation_deg > 0 and np.linalg.norm(dr) > math.radians(self.limits.rotation_deg))):
            raise ObservationError(label + '_OUTSIDE_START_WORKSPACE')

    def pause(self, reason):
        if self.active:
            self.last_stop_reason = reason
        self.active = False
        self.reason = reason
        self.good_frames = 0
        self.teach_frames = 0
        self.boundary_since = None
        self.boundary_reason = None
        self.boundary_frames = 0
        self.observation = None
        self.orientation_filter.reset()
        self.filtered_part = None
        self.target_hold.reset()
        self.held_part = self.hold_status = None
        self.joint_governor.reset()
        # Preserve the taught offset and the original workspace. Resuming or
        # reteaching never silently moves the permitted workspace.

    def inspect(self, packet, now, *, recovering_boundary=False):
        """Validate each tick, including repeated packets; age is never refreshed."""
        self.observation = None
        try:
            result = self._inspect(packet, now, recovering_boundary)
            self.input_status = 'BOUNDARY_BRAKING' if result['boundary_pending'] else 'VALID_TRACKING'
            if self.offset is None:
                self.reason = 'READY_TO_TEACH' if self.good_frames >= 3 else 'WAIT_FOR_3_VALID_FRAMES'
            elif not self.active:
                self.reason = self.enable_blocker() or 'READY_TO_RESUME_PRESS_G'
            else:
                self.reason = 'BOUNDARY_BRAKING' if result['boundary_pending'] else 'FOLLOWING'
            return result
        except (KeyError, TypeError, IndexError, ValueError) as exc:
            self.good_frames = 0
            self.teach_frames = 0
            if isinstance(exc, ObservationError):
                self.input_status = str(exc)
                raise
            self.input_status = 'INVALID_POSE_INPUT: ' + str(exc)[:160]
            raise ObservationError(self.input_status) from exc

    def reset_tracking(self, now):
        if self.active:
            raise ObservationError('PAUSE_BEFORE_RESETTING_TRACKING')
        self.pause('WAIT_FOR_NEW_POSE_SESSION')
        self.start_ns = round(now * 1e9)
        self.identity = self.camera = self.last_packet = self.last_part = None
        self.input_status = 'WAIT_FOR_NEW_POSE_SESSION'

    def _inspect(self, packet, now, recovering_boundary):
        if not packet or packet.get('stage') != 'track' or packet.get('status') != 'pose':
            raise ObservationError('WAITING_FOR_LIVE_TRACKING')
        if (packet['schema'] != 'foundationpose-preview-v1' or
                packet['convention'] != 'object_to_camera; OpenCV axes; translation in metres'):
            raise ObservationError('POSE_SCHEMA_MISMATCH')
        source = packet['source']
        if source['clock'] != 'host_monotonic' or source['pairing'] != 'host_receive_times_only':
            raise ObservationError('SOURCE_CLOCK_MISMATCH')
        identity = (packet['pose_session'], source['source_session'])
        if any(not isinstance(v, str) or not v for v in identity):
            raise ObservationError('SOURCE_IDENTITY_MISSING')
        if self.identity is not None and identity != self.identity:
            raise DiagnosticError('Camera/inference session changed; restart both demo terminals.')
        color, depth, oldest = (source['color']['host_receive_monotonic_ns'],
                                source['depth']['host_receive_monotonic_ns'], source['older_host_receive_ns'])
        if any(type(v) is not int for v in (color, depth, oldest)) or oldest != min(color, depth):
            raise ObservationError('INVALID_SOURCE_TIMESTAMPS')
        if oldest < self.start_ns or max(color, depth) > now * 1e9:
            raise ObservationError('OLD_SESSION_OR_FUTURE_IMAGE')
        if abs(color - depth) > 50_000_000:
            raise ObservationError('RGBD_RECEIPT_SKEW_OVER_50MS')
        if now - oldest / 1e9 >= self.limits.image_age_ms / 1000:
            raise ObservationError(f'IMAGE_AGE_OVER_{self.limits.image_age_ms:g}MS')
        if not self.history.samples or now - self.history.samples[-1][0] >= .1:
            raise ObservationError('FEEDBACK_AGE_OVER_100MS')
        frame, sequence = int(packet['frame']), packet['sequence']
        if type(sequence) is not int or frame < 0 or sequence < 1 or int(source['frame']) != frame:
            raise ObservationError('FRAME_SEQUENCE_MISMATCH')
        new = True
        if self.last_packet is not None:
            old = self.last_packet
            new = sequence > old['sequence']
            if sequence == old['sequence']:
                if packet != old:
                    raise ObservationError('REPEATED_PACKET_CHANGED')
            elif (sequence < old['sequence'] or frame <= int(old['frame']) or
                  oldest <= old['source']['older_host_receive_ns'] or
                  color <= old['source']['color']['host_receive_monotonic_ns']):
                raise ObservationError('FRAME_OR_CLOCK_REGRESSION')
        camera = (packet['K'], packet['image_size'])
        if self.camera is not None and self.camera != camera:
            raise DiagnosticError('Published camera intrinsics changed; restart the demo.')
        control_pose, quality = packet['T_C_O'], packet['quality']
        depth_source = 'POSE'
        position = packet.get('position' if self.limits.follow_mode == 'position' else 'surface_position')
        if position is None and (recovering_boundary or self.boundary_since is not None):
            raise ObservationError('INVALID_INTERIOR_DEPTH: missing boundary recovery measurement')
        if recovering_boundary and self.joint_governor.status.get('stop_reason'):
            raise ObservationError(self.joint_governor.status['stop_reason'])
        if position is not None:
            if not isinstance(position, dict):
                raise ObservationError('INVALID_INTERIOR_DEPTH: malformed measurement')
            method = ('interior_depth_position_v1' if self.limits.follow_mode == 'position'
                      else 'cad_surface_depth_position_v1')
            if (position.get('method') != method or position.get('valid') is not True):
                raise ObservationError('INVALID_INTERIOR_DEPTH: ' + str(position.get('reason', 'missing')))
            control_pose, quality = position['T_C_O'], position['quality']
            depth_source = 'RGBD' if self.limits.follow_mode == 'position' else 'CAD_RGBD'
        # A taught reference can resume under the same view and distance
        # conditions as active following, with a fresh depth-supported pose.
        depth_assisted_follow = self.offset is not None and position is not None
        min_visible = self.FOLLOW_VISIBLE_FRACTION if depth_assisted_follow else 1.
        near, far = self.DEPTH_RANGE_M
        geometry = camera_geometry(control_pose, self.center, self.bounds, *camera,
                                   use_pixel_edges=True, min_visible_box_fraction=min_visible)
        z = geometry['center_C_m'][2]
        boundary_reason = None
        if not geometry['passed']:
            boundary_reason = 'OBJECT_BOX_OUTSIDE_VIEW'
            if geometry['reasons'] != ['box_outside_image_margin']:
                raise ObservationError(boundary_reason)
        elif not near <= z <= far:
            boundary_reason = f'OBJECT_DEPTH_OUTSIDE_{near:g}_TO_{far:g}M'
        if boundary_reason and not depth_assisted_follow:
            raise ObservationError(boundary_reason)
        values = [quality['valid_fraction'], quality['support_fraction']]
        if (quality['method'] != 'cad_box_depth_band_v1' or quality['tolerance_m'] != .02 or
                type(quality['samples']) is not int or quality['samples'] < 40 or
                not np.isfinite(values).all() or any(not 0 <= v <= 1 for v in values) or
                values[0] < .6 or values[1] < .5):
            raise ObservationError('INSUFFICIENT_CAD_BOX_DEPTH_SUPPORT')
        # Interpolate at color HOST RECEIPT time. This is an explicit demo
        # approximation, not an exposure timestamp or calibrated hand-eye pose.
        part = part_in_base(self.history.at(color / 1e9), self.mount, control_pose, self.center)
        if new and self.last_part is not None:
            dt = (color - self.last_packet['source']['color']['host_receive_monotonic_ns']) / 1e9
            dp, dr = pose_error(part, self.last_part)
            # Noise allowance plus bounded apparent BASE-frame object speed.
            max_speed = .3
            if (np.linalg.norm(dp) > .004 + max_speed * dt or
                    self.limits.follow_mode == 'pose' and np.linalg.norm(dr) > math.radians(3 + 60 * dt)):
                raise ObservationError('OBJECT_POSE_JUMP')
        self.identity, self.camera = identity, camera
        if new:
            self.last_packet, self.last_part = packet, part
        if boundary_reason:
            if not self.active:
                raise BoundaryObservationError(boundary_reason)
            if self.boundary_since is None:
                self.boundary_since = now
            self.boundary_reason = boundary_reason
            self.boundary_frames += int(new)
            self.good_frames = self.teach_frames = 0
        else:
            self.boundary_frames = 0
            if new:
                self.good_frames += 1
                if geometry['visible_box_fraction'] == 1.:
                    self.teach_frames += 1
                else:
                    self.teach_frames = 0
        if self.boundary_since is not None:
            if self.boundary_frames >= self.BOUNDARY_FRAMES or now >= self.boundary_since + self.BOUNDARY_SECONDS:
                raise BoundaryObservationError(self.boundary_reason)
            if self.good_frames >= self.BOUNDARY_FRAMES:
                self.boundary_since = self.boundary_reason = None
        pending = self.boundary_since is not None
        raw_part = part
        if self.limits.follow_mode == 'pose':
            if not pending and (new or self.filtered_part is None):
                self.filtered_part = part.copy()
                self.filtered_part[:3, :3] = self.orientation_filter.update(part[:3, :3], color / 1e9)
            part = self.filtered_part.copy()
        filter_error_deg = float(np.rad2deg(np.linalg.norm(pose_error(raw_part, part)[1])))
        if not pending and (new or self.held_part is None):
            self.held_part = self.target_hold.update(part, color / 1e9)
            self.hold_status = self.target_hold.describe(part)
        part = self.held_part.copy()
        target = None
        if self.offset is not None and not pending:
            target = (position_follow_target(part, self.reference_part, self.reference_tcp)
                      if self.limits.follow_mode == 'position' else follow_target(part, self.offset))
        raw_target = None if target is None else target.copy()
        workspace_limited = False
        if (target is not None and self.limits.radius_mm > 0 and self.limits.follow_mode == 'position'
                and self.limits.workspace_policy == 'limit'):
            # Keep the original absolute workspace. Leave braking/tracking
            # margin rather than latch a pause when the object crosses it.
            radius = self.limits.radius_mm / 1000
            usable_radius = radius - min(.005, radius * .2)
            target, workspace_limited = limit_position_target(target, self.current, self.origin, usable_radius)
        if target is not None and (self.active or recovering_boundary):
            self.in_workspace(target, 'TARGET_TCP')
        self.observation = dict(part=part, target=target, observation_at=oldest / 1e9,
                                frame=frame, center_C_m=geometry['center_C_m'], raw_target=raw_target,
                                visible_box_fraction=geometry['visible_box_fraction'],
                                boundary_pending=pending, boundary_reason=self.boundary_reason,
                                boundary_frames=self.boundary_frames,
                                workspace_limited=workspace_limited, depth_source=depth_source,
                                raw_part=raw_part,
                                rotation_filter_error_deg=filter_error_deg,
                                target_hold=dict(self.hold_status))
        return self.observation

    def teach(self):
        if self.active:
            raise ObservationError('PAUSE_BEFORE_TEACHING')
        if self.observation is None or self.good_frames < 3:
            raise ObservationError('TEACH_REQUIRES_3_NEW_VALID_FRAMES')
        if self.observation['visible_box_fraction'] < 1.:
            raise ObservationError('OBJECT_BOX_OUTSIDE_VIEW')
        near, far = self.DEPTH_RANGE_M
        if not near <= self.observation['center_C_m'][2] <= far:
            raise ObservationError(f'OBJECT_DEPTH_OUTSIDE_{near:g}_TO_{far:g}M')
        if self.teach_frames < 3:
            raise ObservationError('TEACH_REQUIRES_3_NEW_VALID_FRAMES')
        self.offset = teach_offset(self.observation['part'], self.current)
        self.reference_part = self.observation['part'].copy()
        self.reference_tcp = self.current.copy()
        self.observation['target'] = self.current.copy()
        self.reason = 'REFERENCE_SET_PRESS_G'
        return dict(follow_mode=self.limits.follow_mode, T_P_G_des=self.offset.tolist(),
                    T_B_P_reference=self.reference_part.tolist(), T_B_G_reference=self.reference_tcp.tolist(),
                    tcp_to_center_m=float(np.linalg.norm(self.offset[:3, 3])),
                    camera_to_center_m=float(np.linalg.norm(self.observation['center_C_m'])))

    def enable_blocker(self):
        """Same readiness decision for G and its displayed hint; never queues G."""
        if self.offset is None:
            return 'G_REQUIRES_T_FIRST'
        if self.observation is None or self.good_frames < 3:
            return 'G_REQUIRES_3_NEW_VALID_FRAMES'
        joint_reason = self.joint_governor.status.get('stop_reason')
        if joint_reason:
            return joint_reason
        try:
            self.in_workspace(self.observation['target'], 'TARGET_TCP')
        except ObservationError as exc:
            return str(exc)
        return None

    def enable(self, now):
        if self.active:
            return
        blocker = self.enable_blocker()
        if blocker:
            raise ObservationError(blocker)
        # A valid target anywhere inside the original workspace can be caught
        # up to at bounded speed. Every enable ramps again from zero.
        self.active, self.started_at, self.reason = True, now, 'FOLLOWING'
        self.last_stop_reason = None
        self.velocity.reset(now)
        self.progress_pose, self.progress_at = self.current.copy(), now
        self.progress_command_m = self.progress_command_rad = 0.
        self.command_at = now

    def step(self, now):
        if not self.active or self.observation is None:
            raise ObservationError('FOLLOWING_NOT_ENABLED')
        if self.limits.seconds > 0 and now - self.started_at >= self.limits.seconds:
            raise ObservationError('RUN_TIME_LIMIT_PRESS_G_TO_RESUME')
        target = self.observation['target']
        if self.observation['boundary_pending']:
            if now >= self.boundary_since + self.BOUNDARY_SECONDS:
                raise BoundaryObservationError(self.observation['boundary_reason'])
            # Zero pose error ramps both previous velocity vectors toward rest.
            target = self.current
        decision = self.velocity.step(target, self.current,
            observation_at=self.observation['observation_at'], feedback_at=self.history.samples[-1][0],
            now=now, observation_valid=True, speed_scale=self.joint_governor.scale)
        if decision.stop_requested:
            raise ObservationError(decision.reason)
        commanded = (np.linalg.norm(decision.linear_m_s) > .0001 or
                     np.linalg.norm(decision.angular_rad_s) > math.radians(.1))
        dt = now-self.command_at
        self.command_at = now
        self.progress_command_m += float(np.linalg.norm(decision.linear_m_s))*dt
        self.progress_command_rad += float(np.linalg.norm(decision.angular_rad_s))*dt
        moved, turned = pose_error(self.current, self.progress_pose)
        if not commanded or np.linalg.norm(moved) >= .0005 or np.linalg.norm(turned) >= math.radians(.2):
            self.progress_pose, self.progress_at = self.current.copy(), now
            self.progress_command_m = self.progress_command_rad = 0.
        elif (now - self.progress_at >= 2. and
              (self.progress_command_m >= .002 or self.progress_command_rad >= math.radians(.6))):
            raise ObservationError('NO_MEASURED_PROGRESS_FOR_2S')
        return decision
