"""Tests for Gen3 7-DOF kinematics, constrained QP-IK, SE(3) One-Euro filter, and closed-loop dynamics."""
import math
from pathlib import Path
import sys
import time
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'gen3'), str(ROOT / 'upstream')]

from config import ControlConfig, FollowConfig, ObservationConfig, RobotTwistLimits, resolve_control_limits
from follow_controller import FollowController
from follower import FollowerSession
from geometry_control import invert_se3, pose_error
from kinematics import (DEFAULT_JOINT_ACCEL_DEG_S2, Gen3Kinematics,
                        LIMITED_JOINTS_DEG, QPIKConfig, SafeQPIKSolver,
                        kinodynamic_braking_speed, kortex_joint_speeds_message,
                        wrap_signed_deg)
from offline_sim import VirtualRobot
from pose_filter import SE3OneEuroFilter
import test_follow_demo as demo_cases


class KinematicsTests(unittest.TestCase):
    def test_analytical_jacobian_matches_central_finite_differences(self):
        tool = np.eye(4)
        tool[:3, 3] = [0.01, -0.02, 0.16]
        tool[:3, :3] = Rotation.from_euler('xyz', [5.0, -8.0, 12.0], degrees=True).as_matrix()
        kin = Gen3Kinematics(tool_transform=tool)
        rng = np.random.default_rng(42)

        for _ in range(10):
            q_deg = rng.uniform([-180, -110, -180, -130, -180, -100, -180],
                                [180, 110, 180, 130, 180, 100, 180])
            T0, J = kin.fk_and_jacobian(q_deg)
            J_num = np.zeros((6, 7))
            eps_rad = 1e-6
            for i in range(7):
                qp = q_deg.copy(); qp[i] += math.degrees(eps_rad)
                qm = q_deg.copy(); qm[i] -= math.degrees(eps_rad)
                Tp, _ = kin.fk_and_jacobian(qp)
                Tm, _ = kin.fk_and_jacobian(qm)
                J_num[:3, i] = (Tp[:3, 3] - Tm[:3, 3]) / (2.0 * eps_rad)
                J_num[3:, i] = (Rotation.from_matrix(Tp[:3, :3]) * Rotation.from_matrix(Tm[:3, :3]).inv()).as_rotvec() / (2.0 * eps_rad)
            np.testing.assert_allclose(J, J_num, atol=1e-7)

    def test_qp_ik_tracks_cartesian_twist_and_uses_nullspace_away_from_j4_limit(self):
        kin = Gen3Kinematics()
        solver = SafeQPIKSolver(kin, QPIKConfig())
        # Exact problematic posture from real test log: J4 = -142.6 deg (only 5.2 deg from -147.8 limit!)
        q_deg = np.array([0.0, 35.0, 180.0, -142.6, 0.0, -35.0, 90.0])
        limits = (50.0,) * 7

        # Drive rapidly in a direction that tries to push J4 deeper toward -147.8 deg
        _, J = kin.fk_and_jacobian(q_deg)
        # Choose a twist aligned with J[:, 3] * (-1) (pushing J4 negative) + orthogonal component
        push_dir = -J[:3, 3]
        push_dir = push_dir / max(np.linalg.norm(push_dir), 1e-6)
        ortho_dir = np.cross(push_dir, [0.0, 0.0, 1.0])
        if np.linalg.norm(ortho_dir) < 1e-3:
            ortho_dir = np.cross(push_dir, [1.0, 0.0, 0.0])
        ortho_dir /= np.linalg.norm(ortho_dir)
        v_des = 0.12 * push_dir + 0.08 * ortho_dir

        for _ in range(40):
            res = solver.solve(q_deg, v_des, np.zeros(3), joint_speed_limits_deg_s=limits, dt=0.05)
            q_deg = q_deg + res.joint_speeds_deg_s * 0.05
            j4_signed = float(wrap_signed_deg(q_deg)[3])
            # Must NEVER breach physical J4 hard limit (-147.8 deg)
            self.assertGreater(j4_signed, -LIMITED_JOINTS_DEG[3] + 2.0)

        # Must still achieve substantial motion along the feasible direction (boundary sliding, NOT frozen 0 mm/s!)
        self.assertGreater(float(np.linalg.norm(res.achieved_linear_m_s)), 0.03)

        # When commanding motion aligned with +J4 (retreating away from -147.8 limit), J4 retreats immediately
        _, J_now = kin.fk_and_jacobian(q_deg)
        retreat_dir = J_now[:3, 3] / max(np.linalg.norm(J_now[:3, 3]), 1e-6)
        retreat = solver.solve(q_deg, 0.12 * retreat_dir, np.zeros(3), joint_speed_limits_deg_s=limits, dt=0.05)
        self.assertGreater(retreat.joint_speeds_deg_s[3], 1.0)

    def test_qp_ik_solve_runtime_under_5ms(self):
        kin = Gen3Kinematics()
        solver = SafeQPIKSolver(kin)
        q_deg = np.array([0.0, 30.0, 180.0, -110.0, 0.0, -40.0, 90.0])
        t0 = time.perf_counter()
        for _ in range(50):
            solver.solve(q_deg, [0.05, -0.02, 0.01], [0.0, 0.0, 0.1],
                         joint_speed_limits_deg_s=(50.0,) * 7, dt=0.05)
        avg_ms = (time.perf_counter() - t0) / 50.0 * 1000.0
        self.assertLess(avg_ms, 5.0)

    def test_kortex_joint_speeds_message_enforces_limits(self):
        msg = kortex_joint_speeds_message([10, -20, 0, 5, 0, -15, 30], (50.0,) * 7)
        self.assertEqual(len(msg.joint_speeds), 7)
        self.assertAlmostEqual(msg.joint_speeds[1].value, -20.0)
        with self.assertRaises(ValueError):
            kortex_joint_speeds_message([60, 0, 0, 0, 0, 0, 0], (50.0,) * 7)


class OneEuroFilterTests(unittest.TestCase):
    def test_attenuates_stationary_jitter_while_converging_small_real_steps_with_zero_bias(self):
        filt = SE3OneEuroFilter(min_cutoff_pos_hz=1.2, beta_pos=25.0, min_cutoff_rot_hz=0.8, beta_rot=12.0)
        rng = np.random.default_rng(7)
        base_rot = Rotation.from_euler('xyz', [15.0, -10.0, 30.0], degrees=True)
        pos_out, rot_errs = [], []
        t = 0.0
        for _ in range(120):
            t += 0.05
            noisy = np.eye(4)
            noisy[:3, 3] = np.array([0.4, 0.1, 0.3]) + rng.normal(0.0, 0.00035, 3)
            noisy[:3, :3] = (Rotation.from_rotvec(rng.normal(0.0, math.radians(0.24), 3)) * base_rot).as_matrix()
            res = filt.update(noisy, t)
            pos_out.append(res.pose[:3, 3])
            rot_errs.append(math.degrees((Rotation.from_matrix(res.pose[:3, :3]) * base_rot.inv()).magnitude()))

        # Filtered jitter at rest should be far below raw 3D noise (pos ~0.35 mm/axis, rot ~0.38 deg 3D)
        pos_std_mm = float(np.std(pos_out[20:], axis=0).mean() * 1000.0)
        self.assertLess(pos_std_mm, 0.18)
        self.assertLess(float(np.mean(rot_errs[20:])), 0.20)

        # A small genuine 2 mm move still converges cleanly (zero deadband bias!)
        shifted = np.eye(4)
        shifted[:3, 3] = [0.402, 0.1, 0.3]
        shifted[:3, :3] = base_rot.as_matrix()
        for _ in range(60):
            t += 0.05
            res = filt.update(shifted, t)
        self.assertLess(float(np.linalg.norm(res.pose[:3, 3] - shifted[:3, 3])) * 1000.0, 0.05)


class ClosedLoopDynamicsTests(unittest.TestCase):
    def test_stationary_lever_arm_jitter_is_suppressed_without_20hz_buzz(self):
        cfg = FollowConfig(
            control=ControlConfig(follow_mode='pose', linear_accel_limit_m_s2=0.6),
            observation=ObservationConfig(camera_latency_s=0.0),
        )
        fw = RobotTwistLimits(linear_m_s=0.2, angular_deg_s=20.0, joint_speed_limits_deg_s=(50.0,) * 7)
        limits, _ = resolve_control_limits(cfg.control, fw)
        tool = np.eye(4); tool[2, 3] = 0.12
        io = VirtualRobot(limits, tool_transform=tool)
        state = FollowController(np.eye(4), 0, cfg, limits,
                            bounds_m=demo_cases.BOUNDS, center_m=demo_cases.CENTER, tool_transform=tool)
        status = {}
        session = FollowerSession(io, state, True, lambda _: None, status, clock=io.clock)

        # 0.311 m lever arm (same geometry as real Spark test!)
        part_true = io.pose.copy()
        part_true[:3, 3] += io.pose[:3, 2] * 0.311
        rng = np.random.default_rng(123)

        def step(idx, key=None, add_noise=False):
            io.sleep(0.05)
            p = part_true.copy()
            if add_noise:
                p[:3, 3] += rng.normal(0.0, 0.00035, 3)
                p[:3, :3] = Rotation.from_rotvec(rng.normal(0.0, math.radians(0.24), 3)).as_matrix() @ p[:3, :3]
            cam = io.pose.copy()
            cam[:3, 3] -= io.linear * 0.02
            cam[:3, :3] = Rotation.from_rotvec(-io.angular * 0.02).as_matrix() @ cam[:3, :3]
            T_C_O = invert_se3(cam) @ p @ invert_se3(state.center)
            session.tick(demo_cases.packet(idx, io.now - 0.02, pose=T_C_O), key)

        step(1)
        step(2, key='t')
        step(3, key='g')
        positions, vels = [], []
        for i in range(4, 164):  # 8 seconds of noisy stationary target
            step(i, add_noise=True)
            positions.append(io.pose[:3, 3].copy())
            vels.append(io.linear.copy())

        positions = np.array(positions)
        vels = np.array(vels)
        pos_std_mm = float(np.linalg.norm(np.std(positions, axis=0)) * 1000.0)
        vel_rms_mm_s = float(np.sqrt(np.mean(np.sum(vels ** 2, axis=1))) * 1000.0)
        # Count sign reversals per second across 3 axes
        signs = np.sign(np.where(np.abs(vels) < 1e-4, 0.0, vels))
        reversals = int(np.sum(signs[1:] * signs[:-1] < 0))
        rev_per_s = reversals / 8.0

        # Real raw baseline had: std=0.67-1.06 mm, vel_rms=4.25 mm/s, 19-20 reversals/s
        self.assertLess(pos_std_mm, 0.45)
        self.assertLess(vel_rms_mm_s, 2.0)
        self.assertLess(rev_per_s, 10.0)

    def test_bumpless_acceleration_after_boundary_saturation_prevents_step_jump(self):
        cfg = FollowConfig(
            control=ControlConfig(follow_mode='pose', linear_accel_limit_m_s2=0.5),
            observation=ObservationConfig(camera_latency_s=0.0),
        )
        fw = RobotTwistLimits(linear_m_s=0.2, angular_deg_s=20.0, joint_speed_limits_deg_s=(50.0,) * 7)
        limits, _ = resolve_control_limits(cfg.control, fw)
        tool = np.eye(4); tool[2, 3] = 0.12
        io = VirtualRobot(limits, tool_transform=tool)
        # Put J4 right against the limit
        io.joints_deg[3] = -145.5
        io._update_fk()
        state = FollowController(np.eye(4), 0, cfg, limits,
                            bounds_m=demo_cases.BOUNDS, center_m=demo_cases.CENTER, tool_transform=tool)
        status = {}
        session = FollowerSession(io, state, True, lambda _: None, status, clock=io.clock)

        part = io.pose.copy()
        part[:3, 3] += io.pose[:3, 2] * 0.45

        def step(idx, target_part, key=None):
            io.sleep(0.05)
            T_C_O = invert_se3(io.pose) @ target_part @ invert_se3(state.center)
            session.tick(demo_cases.packet(idx, io.now - 0.02, pose=T_C_O), key)

        step(1, part)
        step(2, part, key='t')
        step(3, part, key='g')

        # Pull target far away -> large error while anchored at boundary, then suddenly pull opposite direction
        far = part.copy(); far[0, 3] += 0.25
        for i in range(4, 24):
            step(i, far)
        v_before = io.linear.copy()
        back = part.copy(); back[0, 3] -= 0.15
        step(24, back)
        jump_mm_s = float(np.linalg.norm(io.linear - v_before) * 1000.0)
        # Must NOT jump 0 -> 131 mm/s in one 50 ms tick!
        self.assertLess(jump_mm_s, 45.0)

    def test_kinodynamic_braking_prevents_fast_overshoot_with_real_gen3_deceleration_inertia(self):
        """Even at max 50 deg/s inward speed + real 57.3 deg/s^2 inertia, J4 must NEVER overshoot."""
        kin = Gen3Kinematics()
        solver = SafeQPIKSolver(kin, QPIKConfig(limit_stop_margin_deg=5.0, braking_accel_scale=0.75))
        q_deg = np.array([0.0, 25.0, 180.0, -108.0, 0.0, -35.0, 90.0], dtype=float)
        # Simulate real physical actuator inertia starting at full -50 deg/s toward J4=-147.8!
        actual_qd = np.array([0.0, 0.0, 0.0, -50.0, 0.0, 0.0, 0.0], dtype=float)
        solver.reset(actual_qd)
        dt = 0.05
        max_accel = np.asarray(DEFAULT_JOINT_ACCEL_DEG_S2, dtype=float)

        min_j4 = float(q_deg[3])
        for _ in range(60):
            _, J = kin.fk_and_jacobian(q_deg)
            push_dir = -J[:3, 3] / max(np.linalg.norm(J[:3, 3]), 1e-6)
            res = solver.solve(
                q_deg,
                0.30 * push_dir,
                np.zeros(3),
                joint_speed_limits_deg_s=(50.0,) * 7,
                joint_accel_limits_deg_s2=DEFAULT_JOINT_ACCEL_DEG_S2,
                dt=dt,
                measured_joint_speeds_deg_s=actual_qd,
            )
            # Plant obeys real Gen3 finite deceleration limit (cannot decelerate faster than 57.3 deg/s^2!)
            dqd = np.clip(res.joint_speeds_deg_s - actual_qd, -max_accel * dt, max_accel * dt)
            actual_qd = actual_qd + dqd
            q_deg = q_deg + actual_qd * dt
            min_j4 = min(min_j4, float(wrap_signed_deg(q_deg)[3]))

        # Physical limit is -147.8 deg; kinodynamic braking must stop cleanly before firmware deadzone!
        self.assertGreater(min_j4, -LIMITED_JOINTS_DEG[3] + 4.0,
                           f'J4 overshot safety margin under inertia: min_j4={min_j4:.2f} deg')

    def test_reachability_guard_detects_outer_reach_base_collision_and_optional_min_z(self):
        tool = np.eye(4); tool[2, 3] = 0.12
        kin = Gen3Kinematics(tool_transform=tool)
        q_mid = np.array([0.0, 30.0, 180.0, -110.0, 0.0, -40.0, 90.0])
        T_cur, _ = kin.fk_and_jacobian(q_mid)

        # 1. Healthy reachable target
        T_ok = T_cur.copy(); T_ok[0, 3] += 0.05
        r_ok = kin.check_target_reachability(q_mid, T_ok)
        self.assertEqual(r_ok.status, 'REACHABLE')

        # 2. Target far beyond outer reach
        T_far = T_cur.copy(); T_far[0, 3] = 1.15
        r_far = kin.check_target_reachability(q_mid, T_far)
        self.assertEqual(r_far.status, 'UNREACHABLE')
        self.assertEqual(r_far.reason, 'OUTER_REACH')

        # 3. Target inside base self-collision cylinder
        T_base = T_cur.copy(); T_base[:3, 3] = [0.05, 0.04, 0.25]
        r_base = kin.check_target_reachability(q_mid, T_base)
        self.assertEqual(r_base.status, 'UNREACHABLE')
        self.assertEqual(r_base.reason, 'BASE_COLLISION_ZONE')

        # 4. Target below base plane (z = -0.05): allowed when min_z_m=None (default), blocked when set
        T_low = T_cur.copy(); T_low[2, 3] = -0.05
        r_low_default = kin.check_target_reachability(q_mid, T_low, min_z_m=None)
        self.assertNotEqual(r_low_default.reason, 'BELOW_MIN_Z')
        r_low_guarded = kin.check_target_reachability(q_mid, T_low, min_z_m=0.05)
        self.assertEqual(r_low_guarded.status, 'UNREACHABLE')
        self.assertEqual(r_low_guarded.reason, 'BELOW_MIN_Z')

        # 5. Fast runtime (< 2 ms per check)
        t0 = time.perf_counter()
        for _ in range(50):
            kin.check_target_reachability(q_mid, T_ok)
        self.assertLess((time.perf_counter() - t0) / 50.0 * 1000.0, 2.0)

    def test_hybrid_hold_on_unreachable_target_and_seamless_auto_resume(self):
        cfg = FollowConfig(
            control=ControlConfig(follow_mode='pose', linear_accel_limit_m_s2=0.6),
            observation=ObservationConfig(camera_latency_s=0.0),
        )
        fw = RobotTwistLimits(
            linear_m_s=0.2, angular_deg_s=20.0,
            joint_speed_limits_deg_s=(50.0,) * 7,
            joint_accel_limits_deg_s2=DEFAULT_JOINT_ACCEL_DEG_S2,
        )
        limits, _ = resolve_control_limits(cfg.control, fw)
        tool = np.eye(4); tool[2, 3] = 0.12
        io = VirtualRobot(limits, tool_transform=tool)
        state = FollowController(np.eye(4), 0, cfg, limits,
                            bounds_m=demo_cases.BOUNDS, center_m=demo_cases.CENTER, tool_transform=tool)
        status = {}
        session = FollowerSession(io, state, True, lambda _: None, status, clock=io.clock)

        part = io.pose.copy()
        part[:3, 3] += io.pose[:3, 2] * 0.45

        def step(idx, target_part, key=None):
            io.sleep(0.05)
            T_C_O = invert_se3(io.pose) @ target_part @ invert_se3(state.center)
            session.tick(demo_cases.packet(idx, io.now - 0.02, pose=T_C_O), key)

        step(1, part)
        step(2, part, key='t')
        step(3, part, key='g')
        tcp_before = io.pose[:3, 3].copy()

        # Move object way outside arm reach -> arm must hold smoothly in place without lunging or faulting!
        part_far = part.copy()
        part_far[0, 3] += 0.65
        for i in range(4, 24):
            step(i, part_far)
        self.assertTrue(state.active)
        self.assertTrue(state.holding_unreachable)
        self.assertIn('OUTER_REACH', state.reason)
        self.assertLess(float(np.max(np.abs(io.joint_speeds_deg_s))), 0.5)
        # Must NOT have lunged far toward the unreachable boundary
        self.assertLess(float(np.linalg.norm(io.pose[:3, 3] - tcp_before)), 0.05)

        # Bring object back into safe reachable workspace -> seamlessly resumes tracking!
        part_safe = part.copy()
        part_safe[1, 3] += 0.06
        for i in range(24, 70):
            step(i, part_safe)
        self.assertTrue(state.active)
        self.assertFalse(state.holding_unreachable)
        self.assertEqual(state.reason, 'FOLLOWING')
        # Converged cleanly toward the shifted safe target
        expected_tcp = part_safe @ state.offset
        self.assertLess(float(np.linalg.norm(io.pose[:3, 3] - expected_tcp[:3, 3])), 0.015)

    def test_spatial_base_barrier_blocks_inward_motion_while_preserving_tangential(self):
        kin = Gen3Kinematics()
        solver = SafeQPIKSolver(kin, QPIKConfig(min_base_radius_m=0.18))
        q_deg = np.array([0.0, 30.0, 180.0, -110.0, 0.0, -40.0, 90.0])
        T_tcp, _ = kin.fk_and_jacobian(q_deg)
        # Override measured TCP near the base cylinder (r_xy = 0.182 m, z = 0.25 m)
        p_near_base = np.array([0.182, 0.0, 0.25])
        # Command strong inward (-X) into base pillar + upward (+Z) tangential
        res = solver.solve(
            q_deg,
            [-0.15, 0.0, 0.10],
            np.zeros(3),
            joint_speed_limits_deg_s=(50.0,) * 7,
            dt=0.05,
            measured_tcp_pos=p_near_base,
        )
        self.assertTrue(res.spatial_limited)
        # Inward -X velocity must be nearly zeroed, while upward +Z remains active!
        self.assertGreater(float(res.achieved_linear_m_s[0]), -0.025)
        self.assertGreater(float(res.achieved_linear_m_s[2]), 0.06)


if __name__ == '__main__':
    unittest.main()
