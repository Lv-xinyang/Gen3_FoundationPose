"""Offline follow geometry and velocity preview. No network or motion RPCs.

T_A_B maps B coordinates into A, column vectors, metres; rotations are radians.
Velocity preview uses the configured TCP G, expressed in base frame B.
This module does not validate mounting calibration, image/feedback synchronization,
tracking correctness, workspace, joint feasibility, collisions or physical stopping.
"""
from dataclasses import dataclass
from itertools import product
import math

import numpy as np
from scipy.spatial.transform import Rotation

from third_party.moveit_pose_tracking import pose_error


def rigid(value, name="transform"):
    matrix = np.array(value, dtype=np.float64, copy=True)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError(f"{name}: expected finite 4x4 matrix")
    if not np.allclose(matrix[3], [0, 0, 0, 1], rtol=0, atol=1e-8):
        raise ValueError(f"{name}: invalid homogeneous row")
    rotation = matrix[:3, :3]
    # Permit float32 estimation roundoff, not scale, reflection or large shear.
    if (not np.allclose(rotation.T @ rotation, np.eye(3), rtol=0, atol=1e-4)
            or abs(np.linalg.det(rotation) - 1) > 1e-4):
        raise ValueError(f"{name}: rotation is not in SO(3)")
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
    """Use TCP feedback corresponding to the IMAGE time, not control-loop time."""
    return (rigid(T_B_G_at_image, "T_B_G_at_image") @ rigid(T_G_C, "T_G_C") @
            rigid(T_C_O, "T_C_O") @ rigid(T_O_P, "T_O_P"))


def teach_offset(T_B_P_initial, T_B_G_initial):
    """Capture a fixed part-to-TCP offset once, after reviewing the initial pose."""
    return inverse(T_B_P_initial) @ rigid(T_B_G_initial)


def follow_target(T_B_P, T_P_G_des):
    return rigid(T_B_P, "T_B_P") @ rigid(T_P_G_des, "T_P_G_des")


def position_follow_target(T_B_P, T_B_P_reference, T_B_G_reference):
    """Follow only the part center's BASE-frame translation; hold TCP attitude.

    Object rotation does not rotate the long part-to-tool offset. Camera motion
    compensation is still required when computing T_B_P before calling here.
    """
    part, reference = rigid(T_B_P), rigid(T_B_P_reference)
    target = rigid(T_B_G_reference)
    target[:3, 3] += part[:3, 3] - reference[:3, 3]
    return target


def limit_position_target(target, current, origin, radius_m):
    """Intersect the current-to-goal segment with the fixed workspace sphere.

    A radial projection from the workspace origin can reverse a component of
    the requested motion. Segment clipping preserves its XYZ direction while
    the TCP is inside the usable sphere. Outside the inset, hold unless that
    same segment enters the sphere; never recenter the absolute workspace.
    """
    result, current, origin = rigid(target), rigid(current), rigid(origin)
    if not math.isfinite(radius_m) or radius_m <= 0:
        raise ValueError('Workspace radius must be finite and positive')
    goal = result[:3, 3] - origin[:3, 3]
    if np.linalg.norm(goal) <= radius_m:
        return result, False
    start = current[:3, 3] - origin[:3, 3]
    delta = goal - start
    a, b = float(delta @ delta), float(start @ delta)
    c = float(start @ start - radius_m**2)
    discriminant = b*b - a*c
    fraction = 0.
    if a > 1e-20 and discriminant >= 0:
        fraction = float(np.clip((-b + math.sqrt(discriminant)) / a, 0, 1))
        if c > 0 and b >= 0:
            fraction = 0.
    result[:3, 3] = current[:3, 3] + delta * fraction
    return result, True


def box_corners(bounds):
    bounds = np.asarray(bounds, dtype=float)
    if (bounds.shape != (2, 3) or not np.isfinite(bounds).all()
            or np.any(bounds[1] <= bounds[0])):
        raise ValueError("bounds: expected increasing min/max xyz in metres")
    return np.array(list(product(*zip(bounds[0], bounds[1]))))


def camera_geometry(T_C_O, T_O_P, bounds, K, image_size, margin_px=0, *,
                    use_pixel_edges=False, min_visible_box_fraction=1.0):
    """Conservative CAD-box visibility screen, NOT a tracking-confidence test.

    All corners must be in front of the camera. A cropped box is accepted only
    when explicitly enabled, its center is in the image and enough of its 2D
    bounding rectangle is inside. This area fraction does not measure occlusion.
    K describes the rectified color image. Live follow measures from the pixel
    edges, half a pixel beyond the outer centers used by the offline screens.
    """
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
        raise ValueError("Invalid camera intrinsics, image size or margin")
    if not 0 < min_visible_box_fraction <= 1:
        raise ValueError("Minimum visible box fraction must be in (0, 1]")
    reasons = []
    if center[2] <= 0:
        reasons.append("center_behind_camera")
    if np.min(corners[:, 2]) <= 0:
        reasons.append("box_crosses_camera_plane")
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
            reasons.append("box_outside_image_margin")
    if center[2] > 0:
        center_px = (K @ center)[:2] / center[2]
        if np.any(center_px < inset) or np.any(center_px > last):
            reasons.append("center_outside_image_margin")
    return dict(passed=not reasons, reasons=reasons, center_C_m=center.tolist(),
                projected_box_px=[lower.tolist(), upper.tolist()], visible_box_fraction=visible_fraction)


@dataclass(frozen=True)
class PreviewLimits:
    # Initial offline settings, not tuned or validated on this arm.
    position_gain: float = 0.5
    rotation_gain: float = 0.5
    linear_speed_m_s: float = 0.02
    angular_speed_rad_s: float = math.radians(5)
    linear_accel_m_s2: float = 0.05
    angular_accel_rad_s2: float = math.radians(10)
    position_deadband_m: float = 0.003
    rotation_deadband_rad: float = math.radians(2)
    observation_timeout_s: float = 0.3
    feedback_timeout_s: float = 0.1
    max_step_s: float = 0.1
    continuous_deadband: bool = False

    def __post_init__(self):
        for name, value in vars(self).items():
            if name == 'continuous_deadband':
                if type(value) is not bool:
                    raise ValueError('continuous_deadband must be boolean')
                continue
            if not math.isfinite(value) or value < 0 or (value == 0 and "deadband" not in name):
                raise ValueError(f"Invalid preview setting {name}")


def _cap(vector, maximum):
    # Scaling by the largest component avoids overflow for extreme finite inputs.
    scale = float(np.max(np.abs(vector)))
    if scale == 0:
        return vector.copy()
    unit_scaled = vector / scale
    norm_scaled = float(np.linalg.norm(unit_scaled))
    if scale <= maximum / norm_scaled:
        return vector.copy()
    return unit_scaled * (maximum / norm_scaled)


@dataclass
class PreviewDecision:
    linear_m_s: np.ndarray
    angular_rad_s: np.ndarray
    stop_requested: bool
    reason: str


class VelocityPreview:
    """Stateful OFFLINE calculation; reset is explicit, and failures stay latched.

    All times must share one monotonic clock/session. observation_at is the
    original image time; repeated observations keep their timestamp. The caller
    must supply the current observation validity on EVERY tick. Stop requests
    yield zero immediately, bypass the preview ramp and do not assert the real
    robot has stopped. An eventual robot driver needs its own Stop/feedback path.
    """
    def __init__(self, limits=None):
        self.limits = limits or PreviewLimits()
        self._blocked = "not_reset"
        self._last_tick = None
        self._last_observation = None
        self._last_feedback = None
        self._linear = np.zeros(3)
        self._angular = np.zeros(3)

    def reset(self, now):
        if not math.isfinite(now) or now < 0:
            raise ValueError("reset requires a nonnegative monotonic time")
        self._last_tick = now
        self._last_observation = self._last_feedback = None
        self._linear = np.zeros(3)
        self._angular = np.zeros(3)
        self._blocked = None

    def _stop(self, reason):
        self._blocked = reason
        self._linear = np.zeros(3)
        self._angular = np.zeros(3)
        return PreviewDecision(self._linear.copy(), self._angular.copy(), True, reason)

    def step(self, desired, current, *, observation_at, feedback_at, now, observation_valid, speed_scale=1.):
        if self._blocked:
            return self._stop(self._blocked)
        if observation_valid is not True:
            return self._stop("invalid_observation")
        if not math.isfinite(speed_scale) or not 0 <= speed_scale <= 1:
            return self._stop('invalid_speed_scale')
        if any(not math.isfinite(t) or t < 0 for t in (observation_at, feedback_at, now)):
            return self._stop("invalid_timestamp")
        if observation_at > now or feedback_at > now:
            return self._stop("future_timestamp")
        if (self._last_observation is not None and observation_at < self._last_observation or
                self._last_feedback is not None and feedback_at < self._last_feedback):
            return self._stop("timestamp_regression")
        if now - observation_at >= self.limits.observation_timeout_s:
            return self._stop("stale_observation")
        if now - feedback_at >= self.limits.feedback_timeout_s:
            return self._stop("stale_feedback")
        dt = now - self._last_tick
        if dt <= 0 or dt > self.limits.max_step_s:
            return self._stop("invalid_loop_interval")
        try:
            position_error, rotation_error = pose_error(rigid(desired), rigid(current))
            with np.errstate(over="raise", invalid="raise"):
                linear = position_error * self.limits.position_gain
                angular = rotation_error * self.limits.rotation_gain
            if not np.isfinite(linear).all() or not np.isfinite(angular).all():
                return self._stop("invalid_pose")
        except (ValueError, FloatingPointError):
            return self._stop("invalid_pose")
        if np.linalg.norm(position_error) <= self.limits.position_deadband_m:
            linear[:] = 0
        if np.linalg.norm(rotation_error) <= self.limits.rotation_deadband_rad:
            angular[:] = 0
        if self.limits.continuous_deadband:
            # Subtract the band along the error direction: crossing the edge
            # starts at zero speed rather than full_error * gain.
            for output, error, width in ((linear, position_error, self.limits.position_deadband_m),
                                         (angular, rotation_error, self.limits.rotation_deadband_rad)):
                norm = float(np.linalg.norm(error))
                if norm > width:
                    output *= (norm-width)/norm
        linear = _cap(linear, self.limits.linear_speed_m_s)
        angular = _cap(angular, self.limits.angular_speed_rad_s)
        linear *= speed_scale
        angular *= speed_scale
        self._linear += _cap(linear - self._linear, self.limits.linear_accel_m_s2 * dt)
        self._angular += _cap(angular - self._angular, self.limits.angular_accel_rad_s2 * dt)
        # A falling joint budget takes precedence over the comfort ramp. Keep
        # the actually emitted velocity as ramp history for smooth recovery.
        self._linear = _cap(self._linear, self.limits.linear_speed_m_s * speed_scale)
        self._angular = _cap(self._angular, self.limits.angular_speed_rad_s * speed_scale)
        self._last_tick, self._last_observation, self._last_feedback = now, observation_at, feedback_at
        return PreviewDecision(self._linear.copy(), self._angular.copy(), False, "preview_only")


def kortex_preview_message(decision, limits=None):
    """Build a message for inspection only; no client, connection or send exists.

    Kortex angular units are deg/s (internal math uses rad/s). The installed
    SDK 2.8.0.post5 has no duration field. A stop decision must go to a future driver's
    explicit stop path and is deliberately not encoded here as a motion command.
    Message-field pattern: Kinova 03-twist_command.py, BSD-3-Clause.
    Copyright (c) 2018, Kinova inc. All rights reserved. See the
    source snapshot and complete Kinova license in third_party/references.
    """
    from kortex_api.autogen.messages import Base_pb2
    limits = limits or PreviewLimits()
    if decision.stop_requested:
        raise ValueError("Stop requests cannot be encoded as follow commands")
    linear = np.asarray(decision.linear_m_s, dtype=float)
    angular = np.asarray(decision.angular_rad_s, dtype=float)
    for value, maximum in ((linear, limits.linear_speed_m_s), (angular, limits.angular_speed_rad_s)):
        if (value.shape != (3,) or not np.isfinite(value).all() or
                np.linalg.norm(value) > maximum + 1e-12):
            raise ValueError("Invalid or excessive preview velocity")
    command = Base_pb2.TwistCommand()
    command.reference_frame = Base_pb2.CARTESIAN_REFERENCE_FRAME_BASE
    for axis, value in zip("xyz", linear):
        setattr(command.twist, f"linear_{axis}", float(value))
    for axis, value in zip("xyz", np.rad2deg(angular)):
        setattr(command.twist, f"angular_{axis}", float(value))
    return command
