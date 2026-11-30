"""Speed-adaptive SE(3) One-Euro Filter with innovation jump gating.

Features:
1. Speed-adaptive low-pass filtering on R^3 x SO(3) (geodesic rotation updates,
   zero Euler wrap, zero steady-state deadband bias):
   - At rest / very low speed: cutoff drops to `min_cutoff_*_hz`, strongly
     attenuating high-frequency visual jitter and lever-arm amplification.
   - During genuine fast motion: cutoff rises linearly with speed
     (`f_c = f_min + beta * |v|`), keeping tracking phase lag minimal.
2. Partial-occlusion & symmetry-flip innovation jump gate:
   - Single-frame or 2-frame unphysical teleports / 90°-180° flips (exceeding
     `max_pos_jump_m` or `max_rot_jump_deg`) are rejected immediately instead of
     spiking the adaptive cutoff and jerking the arm.
   - If a large jump persists and stays self-consistent for `jump_confirm_frames`
     consecutive frames (e.g. genuine rapid move after brief dropout), it is
     cleanly adopted with zero derivative velocity spike.
"""
from dataclasses import dataclass
import math

import numpy as np
from scipy.spatial.transform import Rotation

from geometry_control import validate_se3


def _alpha(cutoff_hz, dt):
    tau = 1.0 / (2.0 * math.pi * cutoff_hz)
    return 1.0 / (1.0 + tau / dt)


@dataclass
class FilteredPose:
    pose: np.ndarray              # (4, 4) filtered SE(3) matrix
    linear_vel_m_s: np.ndarray    # (3,) filtered object linear velocity
    angular_vel_rad_s: np.ndarray # (3,) filtered object angular velocity
    cutoff_pos_hz: float
    cutoff_rot_hz: float
    outlier_rejected: bool = False


class SE3OneEuroFilter:
    """One-Euro Filter on R^3 x SO(3) with multi-frame jump/outlier gating."""

    def __init__(
        self,
        *,
        min_cutoff_pos_hz=1.0,
        beta_pos=20.0,
        min_cutoff_rot_hz=0.5,
        beta_rot=8.0,
        d_cutoff_hz=1.0,
        max_pos_jump_m=0.12,
        max_rot_jump_deg=45.0,
        jump_confirm_frames=3,
    ):
        self.min_cutoff_pos_hz = None if min_cutoff_pos_hz is None else float(min_cutoff_pos_hz)
        self.beta_pos = float(beta_pos)
        self.min_cutoff_rot_hz = None if min_cutoff_rot_hz is None else float(min_cutoff_rot_hz)
        self.beta_rot = float(beta_rot)
        self.d_cutoff_hz = float(d_cutoff_hz)
        self.max_pos_jump_m = None if max_pos_jump_m is None else float(max_pos_jump_m)
        self.max_rot_jump_deg = None if max_rot_jump_deg is None else float(max_rot_jump_deg)
        self.jump_confirm_frames = max(1, int(jump_confirm_frames))
        self.reset()

    def reset(self):
        self._stamp = None
        self._clean_stamp = None
        self._pos = None
        self._rot = None
        self._vel_pos = np.zeros(3, dtype=np.float64)
        self._vel_rot = np.zeros(3, dtype=np.float64)
        self._last_result = None
        self._pending_pos = None
        self._pending_rot = None
        self._pending_count = 0

    def _is_jump_outlier(self, pos, rot, dt):
        if self.min_cutoff_pos_hz is None and self.min_cutoff_rot_hz is None:
            return False
        if self.max_pos_jump_m is not None:
            pos_gate = max(self.max_pos_jump_m, 1.5 * dt)
            if float(np.linalg.norm(pos - self._pos)) > pos_gate:
                return True
        if self.max_rot_jump_deg is not None:
            rot_gate_deg = max(self.max_rot_jump_deg, 360.0 * dt)
            rot_jump_deg = float(np.rad2deg((rot * self._rot.inv()).magnitude()))
            if rot_jump_deg > rot_gate_deg:
                return True
        return False

    def update(self, pose_matrix, stamp_s):
        """Filter a new SE(3) pose observation at monotonic timestamp `stamp_s`."""
        T = validate_se3(pose_matrix, 'pose_matrix')
        if not math.isfinite(stamp_s):
            raise ValueError('Timestamp must be finite')

        pos = T[:3, 3].copy()
        rot = Rotation.from_matrix(T[:3, :3])

        if self._stamp is None:
            self._stamp = float(stamp_s)
            self._clean_stamp = float(stamp_s)
            self._pos = pos
            self._rot = rot
            self._vel_pos = np.zeros(3, dtype=np.float64)
            self._vel_rot = np.zeros(3, dtype=np.float64)
            self._pending_pos = None
            self._pending_rot = None
            self._pending_count = 0
            self._last_result = FilteredPose(
                pose=T.copy(),
                linear_vel_m_s=self._vel_pos.copy(),
                angular_vel_rad_s=self._vel_rot.copy(),
                cutoff_pos_hz=self.min_cutoff_pos_hz or 0.0,
                cutoff_rot_hz=self.min_cutoff_rot_hz or 0.0,
                outlier_rejected=False,
            )
            return self._last_result

        dt_packet = float(stamp_s) - self._stamp
        if dt_packet <= 1e-6:
            return self._last_result

        dt = float(stamp_s) - self._clean_stamp
        if dt > 1.0:
            self.reset()
            return self.update(T, stamp_s)

        # Innovation jump gate: reject transient partial-occlusion / symmetry-flip glitches.
        # Keep gate anchored to single-packet dt while a jump is pending confirmation so
        # growing elapsed time never leaks a large derivative velocity spike into the filter.
        dt_gate = dt_packet if self._pending_count > 0 else dt
        if self._is_jump_outlier(pos, rot, dt_gate):
            self._stamp = float(stamp_s)
            consistent = (
                self._pending_pos is not None
                and float(np.linalg.norm(pos - self._pending_pos)) <= 0.05
                and float(np.rad2deg((rot * self._pending_rot.inv()).magnitude())) <= 20.0
            )
            if consistent:
                self._pending_count += 1
            else:
                self._pending_count = 1
            self._pending_pos = pos.copy()
            self._pending_rot = rot

            if self._pending_count >= self.jump_confirm_frames:
                # Sustained consistent pose shift -> adopt cleanly without velocity spike
                self._pos = pos
                self._rot = rot
                self._vel_pos[:] = 0.0
                self._vel_rot[:] = 0.0
                self._clean_stamp = float(stamp_s)
                self._pending_pos = None
                self._pending_rot = None
                self._pending_count = 0
                out = np.eye(4, dtype=np.float64)
                out[:3, :3] = self._rot.as_matrix()
                out[:3, 3] = self._pos
                self._last_result = FilteredPose(
                    pose=out,
                    linear_vel_m_s=self._vel_pos.copy(),
                    angular_vel_rad_s=self._vel_rot.copy(),
                    cutoff_pos_hz=self.min_cutoff_pos_hz or 0.0,
                    cutoff_rot_hz=self.min_cutoff_rot_hz or 0.0,
                    outlier_rejected=False,
                )
                return self._last_result

            # Hold clean filtered pose and gently decay velocity instead of spiking
            self._vel_pos *= 0.5
            self._vel_rot *= 0.5
            out = np.eye(4, dtype=np.float64)
            out[:3, :3] = self._rot.as_matrix()
            out[:3, 3] = self._pos
            self._last_result = FilteredPose(
                pose=out,
                linear_vel_m_s=self._vel_pos.copy(),
                angular_vel_rad_s=self._vel_rot.copy(),
                cutoff_pos_hz=self.min_cutoff_pos_hz or 0.0,
                cutoff_rot_hz=self.min_cutoff_rot_hz or 0.0,
                outlier_rejected=True,
            )
            return self._last_result

        # Clean inlier observation: clear pending jump state
        self._pending_pos = None
        self._pending_rot = None
        self._pending_count = 0

        a_d = _alpha(self.d_cutoff_hz, dt)

        # Position channel
        raw_v = (pos - self._pos) / dt
        self._vel_pos = self._vel_pos + a_d * (raw_v - self._vel_pos)
        if self.min_cutoff_pos_hz is None:
            self._pos = pos
            fc_pos = 0.0
        else:
            speed_pos = float(np.linalg.norm(self._vel_pos))
            fc_pos = self.min_cutoff_pos_hz + self.beta_pos * speed_pos
            a_pos = _alpha(fc_pos, dt)
            self._pos = self._pos + a_pos * (pos - self._pos)

        # Orientation channel (geodesic SO(3))
        delta_rotvec = (rot * self._rot.inv()).as_rotvec()
        raw_w = delta_rotvec / dt
        self._vel_rot = self._vel_rot + a_d * (raw_w - self._vel_rot)
        if self.min_cutoff_rot_hz is None:
            self._rot = rot
            fc_rot = 0.0
        else:
            speed_rot = float(np.linalg.norm(self._vel_rot))
            fc_rot = self.min_cutoff_rot_hz + self.beta_rot * speed_rot
            a_rot = _alpha(fc_rot, dt)
            self._rot = Rotation.from_rotvec(a_rot * delta_rotvec) * self._rot

        out = np.eye(4, dtype=np.float64)
        out[:3, :3] = self._rot.as_matrix()
        out[:3, 3] = self._pos
        self._stamp = float(stamp_s)
        self._clean_stamp = float(stamp_s)
        self._last_result = FilteredPose(
            pose=out,
            linear_vel_m_s=self._vel_pos.copy(),
            angular_vel_rad_s=self._vel_rot.copy(),
            cutoff_pos_hz=fc_pos,
            cutoff_rot_hz=fc_rot,
            outlier_rejected=False,
        )
        return self._last_result
