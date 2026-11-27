"""Follow geometry and Cartesian velocity controller (no network or robot I/O).

Conventions:
- T_A_B maps column vectors from frame B into frame A.
- Internal units are metres and radians.
- Kortex TwistCommand angular velocities are converted to degrees/second only
  at message-encoding time (CARTESIAN_REFERENCE_FRAME_BASE).
"""
from dataclasses import dataclass
from itertools import product
import math

import numpy as np
from scipy.spatial.transform import Rotation

from third_party.moveit_pose_tracking import pose_error


def rigid(value, name='transform'):
    matrix = np.array(value, dtype=np.float64, copy=True)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError(f'{name}: expected finite 4x4 matrix')
    if not np.allclose(matrix[3], [0, 0, 0, 1], rtol=0, atol=1e-8):
        raise ValueError(f'{name}: invalid homogeneous row')
    rotation = matrix[:3, :3]
    if (not np.allclose(rotation.T @ rotation, np.eye(3), rtol=0, atol=1e-4)
            or abs(np.linalg.det(rotation) - 1) > 1e-4):
        raise ValueError(f'{name}: rotation is not in SO(3)')
    matrix[:3, :3] = Rotation.from_matrix(rotation).as_matrix()
    matrix[3] = [0, 0, 0, 1]
    return matrix


def inverse(transform):
    matrix = rigid(transform)
    result = np.eye(4)
    result[:3, :3] = matrix[:3, :3].T
    result[:3, 3] = -result[:3, :3] @ matrix[:3, 3]
    return result


def part_in_base(T_B_G_at_image, T_G_C, T_C_O, T_O_P):
    """Map part center P into robot base frame B using TCP pose at image time."""
    return (rigid(T_B_G_at_image, 'T_B_G_at_image') @ rigid(T_G_C, 'T_G_C') @
            rigid(T_C_O, 'T_C_O') @ rigid(T_O_P, 'T_O_P'))


def teach_offset(T_B_P_initial, T_B_G_initial):
    """Record fixed relative transform from part center P to TCP G."""
    return inverse(T_B_P_initial) @ rigid(T_B_G_initial)


def follow_target(T_B_P, T_P_G_des):
    """Desired 6D TCP pose preserving taught relative pose to part center."""
    return rigid(T_B_P, 'T_B_P') @ rigid(T_P_G_des, 'T_P_G_des')


def position_follow_target(T_B_P, T_B_P_reference, T_B_G_reference):
    """Follow only part center translation in base frame; keep taught TCP orientation."""
    part, reference = rigid(T_B_P), rigid(T_B_P_reference)
    target = rigid(T_B_G_reference)
    target[:3, 3] += part[:3, 3] - reference[:3, 3]
    return target


def box_corners(bounds):
    bounds = np.asarray(bounds, dtype=float)
    if (bounds.shape != (2, 3) or not np.isfinite(bounds).all()
            or np.any(bounds[1] <= bounds[0])):
        raise ValueError('bounds: expected increasing min/max xyz in metres')
    return np.array(list(product(*zip(bounds[0], bounds[1]))))


def camera_geometry(T_C_O, T_O_P, bounds, K, image_size, margin_px=0, *,
                    use_pixel_edges=False, min_visible_box_fraction=1.0):
    """Project CAD bounding box and center into camera image coordinates."""
    pose, center_transform = rigid(T_C_O), rigid(T_O_P)
    corners = box_corners(bounds) @ pose[:3, :3].T + pose[:3, 3]
    center = (pose @ center_transform)[:3, 3]
    K = np.asarray(K, dtype=float)
    size = np.asarray(image_size, dtype=float)
    if (K.shape != (3, 3) or not np.isfinite(K).all() or
            K[0, 0] <= 0 or K[1, 1] <= 0 or
            not np.allclose(K[2], [0, 0, 1], rtol=0, atol=1e-8) or
            size.shape != (2,) or not np.isfinite(size).all() or
            not math.isfinite(margin_px) or margin_px < 0 or
            np.any(size <= 2 * margin_px + 1)):
        raise ValueError('Invalid camera intrinsics, image size or margin')
    if not 0 < min_visible_box_fraction <= 1:
        raise ValueError('Minimum visible box fraction must be in (0, 1]')
    reasons = []
    if center[2] <= 0:
        reasons.append('center_behind_camera')
    if np.min(corners[:, 2]) <= 0:
        reasons.append('box_crosses_camera_plane')
        return dict(passed=False, reasons=reasons, center_C_m=center.tolist(),
                    projected_box_px=None, visible_box_fraction=0.)
    projected = corners @ K.T
    pixels = projected[:, :2] / projected[:, 2:3]
    lower, upper = pixels.min(axis=0), pixels.max(axis=0)
    inset = margin_px - 0.5 if use_pixel_edges else margin_px
    last = size - 1 - inset
    visible_fraction = 1.
    if np.any(lower < inset) or np.any(upper > last):
        span = upper - lower
        overlap = np.maximum(0., np.minimum(upper, last) - np.maximum(lower, inset))
        visible_fraction = float(np.prod(np.divide(overlap, span, out=np.zeros(2), where=span > 0)))
        if min_visible_box_fraction == 1. or visible_fraction < min_visible_box_fraction:
            reasons.append('box_outside_image_margin')
    if center[2] > 0:
        center_px = (K @ center)[:2] / center[2]
        if np.any(center_px < inset) or np.any(center_px > last):
            reasons.append('center_outside_image_margin')
    return dict(passed=not reasons, reasons=reasons, center_C_m=center.tolist(),
                projected_box_px=[lower.tolist(), upper.tolist()], visible_box_fraction=visible_fraction)


@dataclass(frozen=True)
class ControlLimits:
    """Resolved runtime parameters for VelocityController.

    Speed and acceleration fields accept None (no software cap applied).
    When connected to a real Gen3 robot, `resolve_control_limits()` populates
    speed caps from the robot's firmware soft_limits unless the user explicitly
    configured a lower software limit.
    """
    position_gain: float = 3.0
    rotation_gain: float = 2.0
    linear_speed_m_s: float | None = None
    angular_speed_rad_s: float | None = None
    linear_accel_m_s2: float | None = None
    angular_accel_rad_s2: float | None = None
    position_deadband_m: float = 0.0
    rotation_deadband_rad: float = 0.0
    observation_timeout_s: float = 0.5
    feedback_timeout_s: float = 0.2
    max_step_s: float = 0.2
    continuous_deadband: bool = True

    def __post_init__(self):
        if type(self.continuous_deadband) is not bool:
            raise ValueError('continuous_deadband must be boolean')
        for name in ('position_gain', 'rotation_gain', 'observation_timeout_s',
                     'feedback_timeout_s', 'max_step_s'):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f'Invalid control setting {name}: {value!r}')
        for name in ('position_deadband_m', 'rotation_deadband_rad'):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f'Invalid control setting {name}: {value!r}')
        for name in ('linear_speed_m_s', 'angular_speed_rad_s',
                     'linear_accel_m_s2', 'angular_accel_rad_s2'):
            value = getattr(self, name)
            if value is not None and (not math.isfinite(value) or value <= 0):
                raise ValueError(f'Invalid control setting {name}: {value!r}')


def _cap(vector, maximum):
    if maximum is None:
        return vector.copy()
    scale = float(np.max(np.abs(vector)))
    if scale == 0:
        return vector.copy()
    unit_scaled = vector / scale
    norm_scaled = float(np.linalg.norm(unit_scaled))
    if scale <= maximum / norm_scaled:
        return vector.copy()
    return unit_scaled * (maximum / norm_scaled)


@dataclass
class VelocityDecision:
    linear_m_s: np.ndarray
    angular_rad_s: np.ndarray
    stop_requested: bool
    reason: str


class VelocityController:
    """Minimal proportional Cartesian velocity controller.

    Computes BASE-frame linear and angular velocities from pose error, with
    optional deadband, optional speed cap, and optional acceleration ramp.
    """
    def __init__(self, limits=None):
        self.limits = limits or ControlLimits()
        self._blocked = 'not_reset'
        self._last_tick = None
        self._last_observation = None
        self._last_feedback = None
        self._linear = np.zeros(3)
        self._angular = np.zeros(3)

    def reset(self, now):
        if not math.isfinite(now) or now < 0:
            raise ValueError('reset requires a nonnegative monotonic time')
        self._last_tick = now
        self._last_observation = self._last_feedback = None
        self._linear = np.zeros(3)
        self._angular = np.zeros(3)
        self._blocked = None

    def _stop(self, reason):
        self._blocked = reason
        self._linear = np.zeros(3)
        self._angular = np.zeros(3)
        return VelocityDecision(self._linear.copy(), self._angular.copy(), True, reason)

    def step(self, desired, current, *, observation_at, feedback_at, now, observation_valid=True):
        if self._blocked:
            return self._stop(self._blocked)
        if observation_valid is not True:
            return self._stop('invalid_observation')
        if any(not math.isfinite(t) or t < 0 for t in (observation_at, feedback_at, now)):
            return self._stop('invalid_timestamp')
        if observation_at > now or feedback_at > now:
            return self._stop('future_timestamp')
        if (self._last_observation is not None and observation_at < self._last_observation or
                self._last_feedback is not None and feedback_at < self._last_feedback):
            return self._stop('timestamp_regression')
        if now - observation_at >= self.limits.observation_timeout_s:
            return self._stop('stale_observation')
        if now - feedback_at >= self.limits.feedback_timeout_s:
            return self._stop('stale_feedback')
        dt = now - self._last_tick
        if dt <= 0 or dt > self.limits.max_step_s:
            return self._stop('invalid_loop_interval')
        try:
            position_error, rotation_error = pose_error(rigid(desired), rigid(current))
            with np.errstate(over='raise', invalid='raise'):
                linear = position_error * self.limits.position_gain
                angular = rotation_error * self.limits.rotation_gain
            if not np.isfinite(linear).all() or not np.isfinite(angular).all():
                return self._stop('invalid_pose')
        except (ValueError, FloatingPointError):
            return self._stop('invalid_pose')

        if self.limits.position_deadband_m > 0:
            norm = float(np.linalg.norm(position_error))
            if norm <= self.limits.position_deadband_m:
                linear[:] = 0
            elif self.limits.continuous_deadband:
                linear *= (norm - self.limits.position_deadband_m) / norm

        if self.limits.rotation_deadband_rad > 0:
            norm = float(np.linalg.norm(rotation_error))
            if norm <= self.limits.rotation_deadband_rad:
                angular[:] = 0
            elif self.limits.continuous_deadband:
                angular *= (norm - self.limits.rotation_deadband_rad) / norm

        linear = _cap(linear, self.limits.linear_speed_m_s)
        angular = _cap(angular, self.limits.angular_speed_rad_s)

        if self.limits.linear_accel_m_s2 is not None:
            self._linear += _cap(linear - self._linear, self.limits.linear_accel_m_s2 * dt)
        else:
            self._linear = linear

        if self.limits.angular_accel_rad_s2 is not None:
            self._angular += _cap(angular - self._angular, self.limits.angular_accel_rad_s2 * dt)
        else:
            self._angular = angular

        self._last_tick, self._last_observation, self._last_feedback = now, observation_at, feedback_at
        return VelocityDecision(self._linear.copy(), self._angular.copy(), False, 'ok')


def kortex_twist_message(decision, limits=None):
    """Encode a VelocityDecision into a Kortex Base_pb2.TwistCommand (BASE frame).

    Kortex angular velocity units are degrees/second (internal math uses rad/s).
    """
    from kortex_api.autogen.messages import Base_pb2
    if decision.stop_requested:
        raise ValueError('Stop requests cannot be encoded as twist motion commands')
    linear = np.asarray(decision.linear_m_s, dtype=float)
    angular = np.asarray(decision.angular_rad_s, dtype=float)
    if linear.shape != (3,) or angular.shape != (3,) or not np.isfinite(linear).all() or not np.isfinite(angular).all():
        raise ValueError('Invalid non-finite velocity vector')
    if limits is not None:
        if limits.linear_speed_m_s is not None and np.linalg.norm(linear) > limits.linear_speed_m_s + 1e-12:
            raise ValueError('Linear velocity exceeds effective limit')
        if limits.angular_speed_rad_s is not None and np.linalg.norm(angular) > limits.angular_speed_rad_s + 1e-12:
            raise ValueError('Angular velocity exceeds effective limit')
    command = Base_pb2.TwistCommand()
    command.reference_frame = Base_pb2.CARTESIAN_REFERENCE_FRAME_BASE
    for axis, value in zip('xyz', linear):
        setattr(command.twist, f'linear_{axis}', float(value))
    for axis, value in zip('xyz', np.rad2deg(angular)):
        setattr(command.twist, f'angular_{axis}', float(value))
    return command
