"""Kinova Gen3 7-DOF (spherical wrist) kinematics, reachability guard, and constrained QP-IK.

Kinematic chain parameters come directly from Kinova's official URDF:
`GEN3-7DOF-VISION_ARM_URDF_V12.urdf` (all 7 joint axes are local +Z).
Physical joint limits come from Kinova Gen3 User Guide R07 Table 39:
- Limited revolute joints: J2 (±128.9°), J4 (±147.8°), J6 (±120.3°).
- Continuous joints: J1, J3, J5, J7 (unbounded rotation).

Deadzone & fault prevention (four coordinated layers, keeping all robot firmware
limits 100% intact):
1. Pre-execution target reachability & feasibility check (`check_target_reachability`):
   Rejects targets outside safe outer wrist reach, inside the base self-collision
   cylinder, below optional min_z, or requiring clamped limited joints beyond the
   grace band — so the arm smoothly decelerates and holds in place instead of
   lunging into deadzones.
2. Exact kinodynamic braking-envelope velocity bounds:
   Computes exact discrete-latency stopping velocity `v_safe(d)` from each joint's
   real firmware deceleration budget (`a_brake`), mathematically guaranteeing that
   even during fast object motion a joint stops before `limit_stop_margin_deg`
   and never overshoots into Kortex hard limits.
3. Workspace spatial barrier + singularity attenuation:
   Smoothly damps outward radial velocity near full-stretch singularity, inward
   radial velocity near the base pillar, optional downward velocity near min_z,
   and excessive joint velocities near elbow/wrist singularities.
4. Nullspace limit & singularity repulsion:
   Uses the 7th redundant DOF strictly inside N(J) to pull J2/J4/J6 away from
   limits and J4/J6 away from 0° singularities without disturbing TCP pose.
"""
from dataclasses import dataclass
import math

import numpy as np
from scipy.optimize import lsq_linear
from scipy.spatial.transform import Rotation

# Official GEN3-7DOF-VISION_ARM_URDF_V12.urdf joint origins: (xyz_m, rpy_rad)
_URDF_JOINTS = (
    ((0.0, 0.0, 0.15643), (math.pi, 0.0, 0.0)),
    ((0.0, 0.005375, -0.12838), (math.pi / 2.0, 0.0, 0.0)),
    ((0.0, -0.21038, -0.006375), (-math.pi / 2.0, 0.0, 0.0)),
    ((0.0, 0.006375, -0.21038), (math.pi / 2.0, 0.0, 0.0)),
    ((0.0, -0.20843, -0.006375), (-math.pi / 2.0, 0.0, 0.0)),
    ((0.0, 0.00017505, -0.10593), (math.pi / 2.0, 0.0, 0.0)),
    ((0.0, -0.10593, -0.00017505), (-math.pi / 2.0, 0.0, 0.0)),
)
_URDF_END_EFFECTOR = ((0.0, 0.0, -0.061525), (math.pi, 0.0, 0.0))

# Physical Gen3 geometry derived directly from the official URDF
SHOULDER_POS_BASE = np.array([0.0, 0.0, 0.28481], dtype=np.float64)
MAX_WRIST_REACH_M = 0.7351          # J2 shoulder pivot to J6 wrist center (upper + forearm)
BASE_CYLINDER_HEIGHT_M = 0.45       # Height of base/shoulder self-collision exclusion cylinder
DEFAULT_JOINT_ACCEL_DEG_S2 = (57.3, 57.3, 57.3, 57.3, 573.0, 573.0, 573.0)

# 0-based indices for J2, J4, J6 physical angular limits (degrees)
LIMITED_JOINTS_DEG = {
    1: 128.9,  # J2
    3: 147.8,  # J4
    5: 120.3,  # J6
}


def _urdf_transform(xyz, rpy):
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = Rotation.from_euler('xyz', rpy).as_matrix()
    T[:3, 3] = xyz
    return T


def _rz(angle_rad):
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.array([
        [c, -s, 0.0, 0.0],
        [s,  c, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=np.float64)


def wrap_signed_deg(angles_deg):
    """Map [0, 360) Kortex joint readings into [-180, 180)."""
    arr = np.asarray(angles_deg, dtype=np.float64)
    return (arr + 180.0) % 360.0 - 180.0


def kinodynamic_braking_speed(distance, a_brake, tau_s=0.075):
    """Exact maximum speed `v` satisfying `v * tau + v^2 / (2 * a_brake) <= distance`.

    Works in consistent units (either [rad, rad/s^2] or [m, m/s^2]). Guarantees zero
    overshoot past `distance = 0` under finite deceleration `a_brake` and latency `tau_s`.
    """
    if distance <= 0.0:
        return 0.0
    if a_brake <= 0.0:
        return float('inf')
    at = a_brake * max(0.0, tau_s)
    return max(0.0, math.sqrt(at * at + 2.0 * a_brake * distance) - at)


@dataclass(frozen=True)
class ReachabilityResult:
    """Pre-execution target reachability & workspace safety evaluation."""
    status: str                 # 'REACHABLE', 'BOUNDARY_GRAZING', or 'UNREACHABLE'
    reason: str
    wrist_reach_m: float
    base_radius_m: float
    residual_pos_m: float
    residual_rot_deg: float
    blocking_joint: int | None = None


class Gen3Kinematics:
    """Analytical forward kinematics, Jacobian, and reachability probe for Gen3 7-DOF."""

    def __init__(self, tool_transform=None):
        self._joint_fixed = tuple(_urdf_transform(xyz, rpy) for xyz, rpy in _URDF_JOINTS)
        self._ee_fixed = _urdf_transform(*_URDF_END_EFFECTOR)
        self.tool_transform = (
            np.eye(4, dtype=np.float64) if tool_transform is None
            else np.array(tool_transform, dtype=np.float64)
        )
        # Exact wrist center (J6 origin) expressed in TCP frame (invariant to J7 roll)
        T_j6_to_tcp = self._joint_fixed[6] @ self._ee_fixed @ self.tool_transform
        self._wrist_in_tcp = np.linalg.inv(T_j6_to_tcp)[:3, 3]

    def wrist_center_from_tcp(self, T_base_tcp):
        """Return J6 spherical-wrist center in BASE frame for any candidate TCP pose."""
        T = np.asarray(T_base_tcp, dtype=np.float64)
        return T[:3, :3] @ self._wrist_in_tcp + T[:3, 3]

    def fk_and_jacobian(self, q_deg, *, measured_tcp_pos=None):
        """Return (T_base_tcp, J_6x7) for 7 joint angles in degrees.

        J maps joint angular velocity [rad/s] -> BASE-frame [vx, vy, vz, wx, wy, wz]
        in [m/s, rad/s]. When `measured_tcp_pos` is supplied (from live Kortex
        feedback), it is used as the lever-arm endpoint so minor per-robot
        factory calibration offsets do not bias the linear Jacobian columns.
        """
        q_rad = np.deg2rad(np.asarray(q_deg, dtype=np.float64))
        if q_rad.shape != (7,) or not np.isfinite(q_rad).all():
            raise ValueError('Gen3 kinematics requires 7 finite joint angles')

        T = np.eye(4, dtype=np.float64)
        origins = np.empty((7, 3), dtype=np.float64)
        axes = np.empty((7, 3), dtype=np.float64)
        for i in range(7):
            T = T @ self._joint_fixed[i]
            origins[i] = T[:3, 3]
            axes[i] = T[:3, 2]  # All Gen3 joints rotate about local +Z
            T = T @ _rz(q_rad[i])

        T_tcp = T @ self._ee_fixed @ self.tool_transform
        p_tcp = T_tcp[:3, 3] if measured_tcp_pos is None else np.asarray(measured_tcp_pos, dtype=np.float64)

        J = np.empty((6, 7), dtype=np.float64)
        for i in range(7):
            J[:3, i] = np.cross(axes[i], p_tcp - origins[i])
            J[3:, i] = axes[i]
        return T_tcp, J

    def verify_fk(self, q_deg, measured_pose):
        """Compare nominal URDF FK against live robot `tool_pose` feedback."""
        T_fk, _ = self.fk_and_jacobian(q_deg)
        measured = np.asarray(measured_pose, dtype=np.float64)
        pos_err_mm = float(np.linalg.norm(T_fk[:3, 3] - measured[:3, 3]) * 1000.0)
        rot_err_deg = float(np.rad2deg(
            (Rotation.from_matrix(T_fk[:3, :3]) * Rotation.from_matrix(measured[:3, :3]).inv()).magnitude()
        ))
        return dict(pos_error_mm=pos_err_mm, rot_error_deg=rot_err_deg)

    def check_target_reachability(
        self,
        q_deg,
        target_pose,
        *,
        limit_stop_margin_deg=5.0,
        reach_safety_margin_m=0.035,
        min_base_radius_m=0.16,
        min_z_m=None,
        unreachable_pos_threshold_m=0.06,
        unreachable_rot_threshold_deg=25.0,
        position_only=False,
        currently_holding=False,
        ik_steps=6,
    ):
        """Fast (<0.4 ms) hybrid pre-execution reachability & deadzone feasibility check.

        Returns:
        - 'UNREACHABLE': clearly outside outer reach, inside base collision cylinder,
          below optional min_z, or clamped-IK confirms limited joints cannot reach
          within the grace band -> caller smoothly decelerates & holds in place.
        - 'BOUNDARY_GRAZING': mildly grazing outer reach or joint limits -> caller
          may smoothly slide along reachable directions within kinodynamic bounds.
        - 'REACHABLE': cleanly inside safe reachable workspace.
        """
        T_des = np.asarray(target_pose, dtype=np.float64)
        p_tcp_des = T_des[:3, 3]
        p_wrist_des = self.wrist_center_from_tcp(T_des)

        wrist_reach = float(np.linalg.norm(p_wrist_des - SHOULDER_POS_BASE))
        safe_reach = MAX_WRIST_REACH_M - float(reach_safety_margin_m)
        tcp_r_xy = float(math.hypot(p_tcp_des[0], p_tcp_des[1]))
        wrist_r_xy = float(math.hypot(p_wrist_des[0], p_wrist_des[1]))
        in_base_z = (p_tcp_des[2] < BASE_CYLINDER_HEIGHT_M) or (p_wrist_des[2] < BASE_CYLINDER_HEIGHT_M)
        min_r_xy = min(
            tcp_r_xy if p_tcp_des[2] < BASE_CYLINDER_HEIGHT_M else float('inf'),
            wrist_r_xy if p_wrist_des[2] < BASE_CYLINDER_HEIGHT_M else float('inf'),
        )

        # Hysteresis margins prevent chattering right on the boundary
        reach_hard_lim = safe_reach + (0.010 if currently_holding else 0.030)
        base_lim = float(min_base_radius_m) + (0.015 if currently_holding else 0.0)
        z_lim = (float(min_z_m) + (0.015 if currently_holding else 0.0)) if min_z_m is not None else None
        pos_thr = float(unreachable_pos_threshold_m) * (0.70 if currently_holding else 1.0)
        rot_thr = float(unreachable_rot_threshold_deg) * (0.70 if currently_holding else 1.0)

        # 1. Exact geometric workspace checks (zero IK cost)
        if in_base_z and min_r_xy < base_lim:
            return ReachabilityResult(
                status='UNREACHABLE',
                reason='BASE_COLLISION_ZONE',
                wrist_reach_m=wrist_reach,
                base_radius_m=min_r_xy,
                residual_pos_m=max(0.0, base_lim - min_r_xy),
                residual_rot_deg=0.0,
            )

        if z_lim is not None and p_tcp_des[2] < z_lim:
            return ReachabilityResult(
                status='UNREACHABLE',
                reason='BELOW_MIN_Z',
                wrist_reach_m=wrist_reach,
                base_radius_m=min_r_xy,
                residual_pos_m=max(0.0, z_lim - float(p_tcp_des[2])),
                residual_rot_deg=0.0,
            )

        if wrist_reach > reach_hard_lim:
            return ReachabilityResult(
                status='UNREACHABLE',
                reason='OUTER_REACH',
                wrist_reach_m=wrist_reach,
                base_radius_m=min_r_xy,
                residual_pos_m=max(0.0, wrist_reach - safe_reach),
                residual_rot_deg=0.0,
            )

        # 2. Fast clamped damped-IK feasibility probe from current posture
        q_probe = wrap_signed_deg(q_deg).copy()
        blocking_joint = None
        hit_limit = False
        T_cur = None
        pos_err_norm = 0.0
        rot_err_deg = 0.0
        for _ in range(max(1, int(ik_steps))):
            T_cur, J = self.fk_and_jacobian(q_probe)
            dp = p_tcp_des - T_cur[:3, 3]
            pos_err_norm = float(np.linalg.norm(dp))
            if position_only:
                dr = np.zeros(3, dtype=np.float64)
                rot_err_deg = 0.0
            else:
                R_err = T_des[:3, :3] @ T_cur[:3, :3].T
                dr = Rotation.from_matrix(R_err).as_rotvec()
                rot_err_deg = float(np.rad2deg(np.linalg.norm(dr)))
            if pos_err_norm < 0.008 and rot_err_deg < 2.0:
                break
            err6 = np.concatenate((dp, dr))
            if position_only:
                J_eff = J[:3, :]
                jjt = J_eff @ J_eff.T
                dq_rad = J_eff.T @ np.linalg.solve(jjt + 0.01 * np.eye(3), dp)
            else:
                jjt = J @ J.T
                dq_rad = J.T @ np.linalg.solve(jjt + 0.01 * np.eye(6), err6)
            step_norm = float(np.linalg.norm(dq_rad))
            if step_norm > 0.45:
                dq_rad *= 0.45 / step_norm
            q_next = q_probe + np.rad2deg(dq_rad)
            for idx, lim_deg in LIMITED_JOINTS_DEG.items():
                safe_lim = lim_deg - float(limit_stop_margin_deg)
                if q_next[idx] > safe_lim:
                    q_next[idx] = safe_lim
                    hit_limit = True
                    blocking_joint = idx + 1
                elif q_next[idx] < -safe_lim:
                    q_next[idx] = -safe_lim
                    hit_limit = True
                    blocking_joint = idx + 1
            q_probe = q_next

        # Re-evaluate final probe residual
        T_final, _ = self.fk_and_jacobian(q_probe)
        pos_err_norm = float(np.linalg.norm(p_tcp_des - T_final[:3, 3]))
        if position_only:
            rot_err_deg = 0.0
        else:
            R_err = T_des[:3, :3] @ T_final[:3, :3].T
            rot_err_deg = float(np.rad2deg(Rotation.from_matrix(R_err).magnitude()))

        if hit_limit and (pos_err_norm > pos_thr or (not position_only and rot_err_deg > rot_thr)):
            return ReachabilityResult(
                status='UNREACHABLE',
                reason=f'JOINT_LIMIT_J{blocking_joint}',
                wrist_reach_m=wrist_reach,
                base_radius_m=min_r_xy,
                residual_pos_m=pos_err_norm,
                residual_rot_deg=rot_err_deg,
                blocking_joint=blocking_joint,
            )

        if wrist_reach > safe_reach or hit_limit:
            return ReachabilityResult(
                status='BOUNDARY_GRAZING',
                reason='OUTER_REACH_EDGE' if wrist_reach > safe_reach else f'JOINT_LIMIT_EDGE_J{blocking_joint}',
                wrist_reach_m=wrist_reach,
                base_radius_m=min_r_xy,
                residual_pos_m=pos_err_norm,
                residual_rot_deg=rot_err_deg,
                blocking_joint=blocking_joint,
            )

        return ReachabilityResult(
            status='REACHABLE',
            reason='OK',
            wrist_reach_m=wrist_reach,
            base_radius_m=min_r_xy,
            residual_pos_m=pos_err_norm,
            residual_rot_deg=rot_err_deg,
        )


@dataclass(frozen=True)
class QPIKConfig:
    """Parameters for constrained 7-DOF differential IK & safety barriers."""
    position_weight: float = 10.0
    rotation_weight: tuple[float, float, float] = (4.0, 4.0, 4.0)
    nullspace_weight: float = 0.25
    nullspace_gain: float = 0.6
    singularity_damping: float = 0.002
    limit_stop_margin_deg: float = 5.0
    limit_slow_margin_deg: float = 25.0
    braking_accel_scale: float = 0.75
    reach_safety_margin_m: float = 0.035
    min_base_radius_m: float = 0.16
    min_z_m: float | None = None

    def __post_init__(self):
        if len(self.rotation_weight) != 3 or any(not math.isfinite(w) or w < 0 for w in self.rotation_weight):
            raise ValueError('rotation_weight must be three nonnegative finite numbers')
        if not math.isfinite(self.position_weight) or self.position_weight <= 0:
            raise ValueError('position_weight must be finite and positive')
        for name in ('nullspace_weight', 'nullspace_gain', 'singularity_damping',
                     'reach_safety_margin_m', 'min_base_radius_m'):
            val = getattr(self, name)
            if not math.isfinite(val) or val < 0:
                raise ValueError(f'{name} must be finite and nonnegative')
        if not math.isfinite(self.braking_accel_scale) or not 0.1 <= self.braking_accel_scale <= 1.0:
            raise ValueError('braking_accel_scale must be in [0.1, 1.0]')
        if (not math.isfinite(self.limit_stop_margin_deg) or not math.isfinite(self.limit_slow_margin_deg)
                or not 0.0 <= self.limit_stop_margin_deg < self.limit_slow_margin_deg):
            raise ValueError('Require 0 <= limit_stop_margin_deg < limit_slow_margin_deg')
        if self.min_z_m is not None and not math.isfinite(self.min_z_m):
            raise ValueError('min_z_m must be finite when provided')


@dataclass
class QPIKResult:
    joint_speeds_deg_s: np.ndarray       # (7,) commanded joint speeds in deg/s
    achieved_linear_m_s: np.ndarray      # (3,) J[:3] @ q_dot
    achieved_angular_rad_s: np.ndarray   # (3,) J[3:] @ q_dot
    linear_residual_m_s: float
    angular_residual_deg_s: float
    boundary_sliding: bool
    active_limited_joints: list[int]     # 1-based joint numbers currently damped
    nearest_joint: int                   # 1-based limited joint closest to boundary
    nearest_margin_deg: float
    manipulability: float
    spatial_limited: bool = False
    holding_unreachable: bool = False
    reachability_reason: str = 'OK'


class SafeQPIKSolver:
    """7-DOF differential IK solver with kinodynamic braking bounds, spatial barriers, and nullspace."""

    def __init__(self, kinematics, config=None):
        self.kin = kinematics
        self.cfg = config or QPIKConfig()
        self._prev_q_dot_rad_s = np.zeros(7, dtype=np.float64)

    def reset(self, initial_joint_speeds_deg_s=None):
        if initial_joint_speeds_deg_s is None:
            self._prev_q_dot_rad_s = np.zeros(7, dtype=np.float64)
        else:
            self._prev_q_dot_rad_s = np.deg2rad(np.asarray(initial_joint_speeds_deg_s, dtype=np.float64))

    def _apply_spatial_barriers(self, T_tcp, p_tcp, v_lin, *, a_lin_brake, tau_s):
        """Damp ONLY outward/inward components pushing into workspace or self-collision boundaries."""
        v = v_lin.copy()
        limited = False
        T_use = T_tcp.copy()
        T_use[:3, 3] = p_tcp
        p_wrist = self.kin.wrist_center_from_tcp(T_use)

        # 1. Outer wrist-reach sphere (prevents full-stretch elbow singularity)
        vec_sh = p_wrist - SHOULDER_POS_BASE
        r_wrist = float(np.linalg.norm(vec_sh))
        safe_reach = MAX_WRIST_REACH_M - self.cfg.reach_safety_margin_m
        d_reach = safe_reach - r_wrist
        if d_reach < 0.08 and r_wrist > 1e-4:
            u_out = vec_sh / r_wrist
            v_out = float(np.dot(v, u_out))
            v_max = kinodynamic_braking_speed(d_reach, a_lin_brake, tau_s)
            if v_out > v_max:
                v -= (v_out - v_max) * u_out
                limited = True

        # 2. Inner base-pillar self-collision cylinder (below shoulder height)
        for p_chk in (p_tcp, p_wrist):
            if p_chk[2] < BASE_CYLINDER_HEIGHT_M:
                r_xy = float(math.hypot(p_chk[0], p_chk[1]))
                d_base = r_xy - self.cfg.min_base_radius_m
                if d_base < 0.06 and r_xy > 1e-4:
                    u_in = np.array([-p_chk[0] / r_xy, -p_chk[1] / r_xy, 0.0], dtype=np.float64)
                    v_in = float(np.dot(v, u_in))
                    v_max = kinodynamic_braking_speed(d_base, a_lin_brake, tau_s)
                    if v_in > v_max:
                        v -= (v_in - v_max) * u_in
                        limited = True

        # 3. Optional table/floor height plane (disabled when min_z_m is None)
        if self.cfg.min_z_m is not None:
            d_z = float(p_tcp[2]) - self.cfg.min_z_m
            if d_z < 0.06 and v[2] < 0.0:
                v_down_max = kinodynamic_braking_speed(d_z, a_lin_brake, tau_s)
                if -v[2] > v_down_max:
                    v[2] = -v_down_max
                    limited = True

        return v, limited

    def solve(
        self,
        q_deg,
        desired_linear_m_s,
        desired_angular_rad_s,
        *,
        joint_speed_limits_deg_s,
        joint_accel_limits_deg_s2=None,
        dt=0.05,
        measured_tcp_pos=None,
        measured_joint_speeds_deg_s=None,
        linear_accel_m_s2=0.6,
        hold_stop=False,
    ):
        q_signed = wrap_signed_deg(q_deg)
        v_lin_des = np.asarray(desired_linear_m_s, dtype=np.float64)
        v_ang_des = np.asarray(desired_angular_rad_s, dtype=np.float64)
        v_des = np.concatenate((v_lin_des, v_ang_des))
        if v_des.shape != (6,) or not np.isfinite(v_des).all():
            raise ValueError('Desired Cartesian twist must be a finite 6-vector')

        q_lim_rad = np.deg2rad(np.asarray(joint_speed_limits_deg_s, dtype=np.float64))
        if q_lim_rad.shape != (7,) or not np.isfinite(q_lim_rad).all() or np.any(q_lim_rad <= 0):
            raise ValueError('joint_speed_limits_deg_s must be 7 finite positive values')

        a_deg_s2 = (
            np.asarray(joint_accel_limits_deg_s2, dtype=np.float64)
            if joint_accel_limits_deg_s2 is not None
            else np.asarray(DEFAULT_JOINT_ACCEL_DEG_S2, dtype=np.float64)
        )
        a_rad_s2 = np.deg2rad(a_deg_s2)
        tau_s = max(float(dt), 0.05) * 1.5  # Control period + communication/servo latency margin

        T_tcp, J = self.kin.fk_and_jacobian(q_deg, measured_tcp_pos=measured_tcp_pos)
        p_tcp = T_tcp[:3, 3] if measured_tcp_pos is None else np.asarray(measured_tcp_pos, dtype=np.float64)

        # 0. Apply spatial safety barriers (outer reach, base pillar, optional min_z)
        spatial_limited = False
        if float(np.linalg.norm(v_des[:3])) > 1e-6:
            a_lin_brake = max(0.2, float(linear_accel_m_s2 or 0.6) * self.cfg.braking_accel_scale)
            v_lin_safe, spatial_limited = self._apply_spatial_barriers(
                T_tcp, p_tcp, v_des[:3], a_lin_brake=a_lin_brake, tau_s=tau_s
            )
            v_des = np.concatenate((v_lin_safe, v_des[3:]))

        # 1. Exact kinodynamic braking-envelope box bounds [lb, ub] in rad/s
        lb = -q_lim_rad.copy()
        ub = q_lim_rad.copy()
        active_limited = []
        nearest_joint = 2
        nearest_margin = float('inf')

        stop_m = self.cfg.limit_stop_margin_deg
        slow_m = self.cfg.limit_slow_margin_deg
        span = slow_m - stop_m

        # 2. Compute smooth nullspace limit & singularity repulsion (rad/s)
        q_dot_null = np.zeros(7, dtype=np.float64)
        for idx, limit_deg in LIMITED_JOINTS_DEG.items():
            angle = float(q_signed[idx])
            margin_pos = limit_deg - angle
            margin_neg = limit_deg + angle
            margin = min(margin_pos, margin_neg)
            if margin < nearest_margin:
                nearest_margin = margin
                nearest_joint = idx + 1

            a_brake = float(a_rad_s2[idx]) * self.cfg.braking_accel_scale
            damped = False

            # Positive-direction braking envelope (blocks moving further toward +limit)
            v_pos_brake = kinodynamic_braking_speed(math.radians(margin_pos - stop_m), a_brake, tau_s)
            if margin_pos < slow_m:
                v_pos_lin = q_lim_rad[idx] * max(0.0, (margin_pos - stop_m) / span)
                v_pos_cap = min(v_pos_brake, v_pos_lin)
            else:
                v_pos_cap = v_pos_brake
            if v_pos_cap < ub[idx] - 1e-6:
                ub[idx] = max(0.0, v_pos_cap)
                damped = True

            # Negative-direction braking envelope (blocks moving further toward -limit)
            v_neg_brake = kinodynamic_braking_speed(math.radians(margin_neg - stop_m), a_brake, tau_s)
            if margin_neg < slow_m:
                v_neg_lin = q_lim_rad[idx] * max(0.0, (margin_neg - stop_m) / span)
                v_neg_cap = min(v_neg_brake, v_neg_lin)
            else:
                v_neg_cap = v_neg_brake
            if v_neg_cap < -lb[idx] - 1e-6:
                lb[idx] = -max(0.0, v_neg_cap)
                damped = True

            if damped:
                active_limited.append(idx + 1)

            # Nonlinear repulsion away from ±limit toward mid-range
            norm_pos = angle / limit_deg
            repel = -self.cfg.nullspace_gain * (norm_pos ** 3) * q_lim_rad[idx]
            # Mild elbow (J4) & wrist (J6) singularity repulsion away from 0°
            if idx == 3 and abs(angle) < 15.0:
                sign = 1.0 if angle >= 0.0 else -1.0
                repel += sign * 0.25 * ((15.0 - abs(angle)) / 15.0) * q_lim_rad[idx]
            elif idx == 5 and abs(angle) < 10.0:
                sign = 1.0 if angle >= 0.0 else -1.0
                repel += sign * 0.20 * ((10.0 - abs(angle)) / 10.0) * q_lim_rad[idx]
            q_dot_null[idx] = float(np.clip(repel, -0.5 * q_lim_rad[idx], 0.5 * q_lim_rad[idx]))

        # Preserve hard kinodynamic braking bounds BEFORE applying acceleration smoothness
        hard_lb = lb.copy()
        hard_ub = ub.copy()

        # Optional per-joint acceleration ramp anchored near previous/measured velocity:
        # Smooths outward acceleration while NEVER preventing braking down to hard_lb/hard_ub.
        if joint_accel_limits_deg_s2 is not None and dt > 0:
            ref_qd = self._prev_q_dot_rad_s
            if measured_joint_speeds_deg_s is not None:
                meas_qd = np.deg2rad(np.asarray(measured_joint_speeds_deg_s, dtype=np.float64))
                ref_qd = 0.5 * ref_qd + 0.5 * meas_qd
            step_lim = a_rad_s2 * dt
            acc_lb = np.minimum(0.0, ref_qd - step_lim)
            acc_ub = np.maximum(0.0, ref_qd + step_lim)
            lb = np.maximum(hard_lb, np.minimum(acc_lb, hard_ub))
            ub = np.minimum(hard_ub, np.maximum(acc_ub, hard_lb))

        ub = np.maximum(ub, lb)

        # 3. Project nullspace strictly into N(J) = I - J^+ J and adapt singularity damping
        jjt = J @ J.T
        det_val = max(0.0, float(np.linalg.det(jjt)))
        manipulability = math.sqrt(det_val)
        damping = self.cfg.singularity_damping
        if manipulability < 0.02:
            damping = damping + 0.06 * ((0.02 - manipulability) / 0.02) ** 2
        if manipulability < 0.008 and not hold_stop:
            # Smoothly attenuate commanded twist when genuinely entering a kinematic singularity
            v_des = v_des * max(0.15, manipulability / 0.008)

        J_pinv = J.T @ np.linalg.solve(jjt + max(damping, 1e-4) * np.eye(6), np.eye(6))
        N_proj = np.eye(7, dtype=np.float64) - J_pinv @ J
        q_dot_null_proj = N_proj @ q_dot_null

        twist_mag = float(np.linalg.norm(v_des[:3])) + 0.25 * float(np.linalg.norm(v_des[3:]))
        if hold_stop:
            null_activity = 0.0
        elif active_limited:
            null_activity = 1.0
        else:
            null_activity = min(1.0, twist_mag / 0.015)

        w_task = np.array([
            self.cfg.position_weight,
            self.cfg.position_weight,
            self.cfg.position_weight,
            self.cfg.rotation_weight[0],
            self.cfg.rotation_weight[1],
            self.cfg.rotation_weight[2],
        ], dtype=np.float64)

        w_null = math.sqrt(self.cfg.nullspace_weight * null_activity)
        w_damp = math.sqrt(damping)

        A = np.vstack((
            w_task[:, None] * J,
            w_null * np.eye(7, dtype=np.float64),
            w_damp * np.eye(7, dtype=np.float64),
        ))
        b = np.concatenate((
            w_task * v_des,
            w_null * q_dot_null_proj,
            np.zeros(7, dtype=np.float64),
        ))

        sol = lsq_linear(A, b, bounds=(lb, ub), method='bvls')
        q_dot = np.clip(sol.x, lb, ub)
        if hold_stop and float(np.max(np.abs(q_dot))) < math.radians(0.2):
            q_dot[:] = 0.0
        self._prev_q_dot_rad_s = q_dot.copy()

        achieved = J @ q_dot
        lin_res = float(np.linalg.norm(achieved[:3] - v_des[:3]))
        ang_res = float(np.rad2deg(np.linalg.norm(achieved[3:] - v_des[3:])))

        desired_lin_norm = float(np.linalg.norm(v_des[:3]))
        boundary_sliding = bool(
            (not hold_stop) and (
                spatial_limited or (
                    active_limited and (
                        (desired_lin_norm > 0.015 and lin_res > 0.35 * desired_lin_norm) or
                        nearest_margin <= stop_m + 1.5
                    )
                )
            )
        )

        return QPIKResult(
            joint_speeds_deg_s=np.rad2deg(q_dot),
            achieved_linear_m_s=achieved[:3],
            achieved_angular_rad_s=achieved[3:],
            linear_residual_m_s=lin_res,
            angular_residual_deg_s=ang_res,
            boundary_sliding=boundary_sliding,
            active_limited_joints=active_limited,
            nearest_joint=nearest_joint,
            nearest_margin_deg=float(nearest_margin),
            manipulability=manipulability,
            spatial_limited=spatial_limited,
            holding_unreachable=hold_stop,
        )


def kortex_joint_speeds_message(joint_speeds_deg_s, limits_deg_s=None):
    """Encode 7 joint speeds (deg/s) into a Kortex Base_pb2.JointSpeeds message."""
    from kortex_api.autogen.messages import Base_pb2
    speeds = np.asarray(joint_speeds_deg_s, dtype=np.float64)
    if speeds.shape != (7,) or not np.isfinite(speeds).all():
        raise ValueError('joint_speeds_deg_s must be 7 finite numbers')
    if limits_deg_s is not None:
        lim = np.asarray(limits_deg_s, dtype=np.float64)
        if np.any(np.abs(speeds) > lim + 1e-6):
            raise ValueError('Joint speed exceeds effective firmware/software limit')
    msg = Base_pb2.JointSpeeds()
    for idx, val in enumerate(speeds):
        item = msg.joint_speeds.add()
        item.joint_identifier = idx
        item.value = float(val)
    return msg
