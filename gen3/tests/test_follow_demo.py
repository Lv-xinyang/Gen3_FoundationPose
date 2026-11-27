"""Core follow state, session, configuration, and CLI tests (no hardware)."""
import math
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'gen3'), str(ROOT / 'upstream')]

from config import (ControlConfig, FollowConfig, ObservationConfig,
                    RobotTwistLimits, resolve_control_limits)
from follow_core import inverse, pose_error
from follow_demo import FollowSession, build_config_from_args
from follow_state import FollowState, ObservationError
from motion_trial import validate_configuration
from read_state import DiagnosticError

BOUNDS = [[0.0, 0.0, 0.0], [0.18, 0.14, 0.038]]
CENTER = [0.09, 0.07, 0.019]


def robot_config(linear=0.5, angular=60.0, operating='RUN_MODE', servoing='SINGLE_LEVEL_SERVOING'):
    return dict(
        sdk_version='any-sdk-version',
        metadata=dict(
            actuator_count=7,
            operating_mode=dict(operating_mode=operating),
            servoing_mode=dict(servoing_mode=servoing),
            tool_configuration=dict(tool_transform=dict(x=0, y=0, z=0.15, theta_x=0, theta_y=0, theta_z=0)),
        ),
        control_mode=dict(control_mode='CARTESIAN_JOYSTICK'),
        hard_limits=dict(twist_linear=0.5, twist_angular=60.0),
        soft_limits=dict(kinematic_limits_list=[
            dict(control_mode='CARTESIAN_JOYSTICK', twist_linear=linear, twist_angular=angular),
        ]),
    )


def packet(seq, stamp_s, *, pose=None, skew_s=0.0, session='pose-a', source_session='cam-a', stage='track'):
    if pose is None:
        pose = np.eye(4)
        pose[:3, 3] = [-0.09, -0.07, 0.6]
    color_ns = round(stamp_s * 1e9)
    depth_ns = round((stamp_s + skew_s) * 1e9)
    return dict(
        schema='foundationpose-preview-v1',
        pose_session=session,
        sequence=seq,
        status='pose',
        stage=stage,
        frame=str(seq),
        T_C_O=np.asarray(pose).tolist(),
        K=[[650.0, 0.0, 320.0], [0.0, 650.0, 240.0], [0.0, 0.0, 1.0]],
        image_size=[640, 480],
        convention='object_to_camera; OpenCV axes; translation in metres',
        quality=dict(method='cad_box_depth_band_v1', samples=500, valid_fraction=0.95, support_fraction=0.9, tolerance_m=0.02),
        source=dict(
            frame=seq,
            clock='host_monotonic',
            source_session=source_session,
            pairing='host_receive_times_only',
            older_host_receive_ns=min(color_ns, depth_ns),
            color=dict(host_receive_monotonic_ns=color_ns),
            depth=dict(host_receive_monotonic_ns=depth_ns),
        ),
    )


class FakeRobot:
    def __init__(self):
        self.now = 10.0
        self.connection_id = 42
        self.xyz = np.array([0.2, 0.1, 0.4], dtype=float)
        self.rot = np.eye(3)
        self.velocity = np.zeros(3)
        self.angular = np.zeros(3)
        self.decisions = []
        self.stops = 0
        self.fault_bank_a = 0
        self.warning_bank_a = 0

    def pose(self):
        mat = np.eye(4)
        mat[:3, :3] = self.rot
        mat[:3, 3] = self.xyz
        return mat

    def clock(self):
        return self.now

    def sleep(self, dt):
        self.xyz = self.xyz + self.velocity * dt
        self.rot = Rotation.from_rotvec(self.angular * dt).as_matrix() @ self.rot
        self.now += dt

    def feedback(self):
        angles = Rotation.from_matrix(self.rot).as_euler('xyz', degrees=True)
        base = dict(
            fault_bank_a=self.fault_bank_a, fault_bank_b=0,
            warning_bank_a=self.warning_bank_a, warning_bank_b=0,
            active_state='ARMSTATE_SERVOING_READY',
            tool_pose_x=float(self.xyz[0]), tool_pose_y=float(self.xyz[1]), tool_pose_z=float(self.xyz[2]),
            tool_pose_theta_x=float(angles[0]), tool_pose_theta_y=float(angles[1]), tool_pose_theta_z=float(angles[2]),
            tool_twist_linear_x=float(self.velocity[0]), tool_twist_linear_y=float(self.velocity[1]), tool_twist_linear_z=float(self.velocity[2]),
            tool_twist_angular_x=float(np.rad2deg(self.angular[0])), tool_twist_angular_y=float(np.rad2deg(self.angular[1])), tool_twist_angular_z=float(np.rad2deg(self.angular[2])),
        )
        act = [dict(fault_bank_a=0, fault_bank_b=0, warning_bank_a=0, warning_bank_b=0,
                    position=0.0, velocity=0.0, torque=0.0) for _ in range(7)]
        return dict(request_s=self.now - 0.001, receive_s=self.now, feedback=dict(base=base, actuators=act))

    def send_decision(self, decision):
        self.decisions.append(decision)
        self.velocity = decision.linear_m_s.copy()
        self.angular = decision.angular_rad_s.copy()

    def stop(self):
        self.stops += 1
        self.velocity[:] = 0.0
        self.angular[:] = 0.0


class FollowDemoTests(unittest.TestCase):
    def setUp(self):
        self.io = FakeRobot()
        self.cfg = FollowConfig()
        self.fw_limits = RobotTwistLimits(linear_m_s=0.5, angular_deg_s=60.0)
        self.control_limits, _ = resolve_control_limits(self.cfg.control, self.fw_limits)
        self.state = FollowState(np.eye(4), 9_000_000_000, self.cfg, self.control_limits,
                                 bounds_m=BOUNDS, center_m=CENTER)
        self.status = {}
        self.rows = []
        self.session = FollowSession(self.io, self.state, True, self.rows.append, self.status,
                                     clock=self.io.clock)
        self.part = self.io.pose().copy()
        self.part[2, 3] += 0.619
        self.number = 0
        self.latest = None

    def make_packet(self, *, part=None, source_age=0.02, fresh=True):
        if not fresh and self.latest is not None:
            return self.latest
        self.number += 1
        p = self.part if part is None else part
        cam = self.io.pose().copy()
        cam[:3, 3] -= self.io.velocity * source_age
        cam[:3, :3] = Rotation.from_rotvec(-self.io.angular * source_age).as_matrix() @ cam[:3, :3]
        T_C_O = inverse(cam) @ p @ inverse(self.state.center)
        self.latest = packet(self.number, self.io.now - source_age, pose=T_C_O)
        return self.latest

    def tick(self, key=None, *, part=None, source_age=0.02, fresh=True):
        self.io.sleep(0.05)
        pkt = self.make_packet(part=part, source_age=source_age, fresh=fresh)
        return self.session.tick(pkt, key)

    def teach_enable(self):
        self.tick()
        self.tick('t')
        self.assertIsNotNone(self.state.offset)
        self.tick('g')
        self.assertTrue(self.state.active)

    def test_single_frame_teach_and_enable_follows_smoothly(self):
        self.teach_enable()
        origin = self.io.pose().copy()
        moved = self.part.copy()
        moved[:3, 3] += [0.03, -0.02, 0.01]
        for _ in range(60):
            self.tick(part=moved)
        self.assertTrue(self.state.active)
        np.testing.assert_allclose(self.io.pose()[:3, 3], origin[:3, 3] + [0.03, -0.02, 0.01], atol=0.0005)

    def test_warnings_do_not_block_motion_but_faults_do(self):
        self.teach_enable()
        self.io.warning_bank_a = 32  # e.g. torque warning
        self.tick()
        self.assertTrue(self.state.active)
        self.assertIn('base.warning_bank_a', self.state.warnings)

        self.io.fault_bank_a = 1
        with self.assertRaises(DiagnosticError):
            self.tick()

    def test_stale_pose_and_user_pause_send_stop(self):
        self.teach_enable()
        for _ in range(12):
            self.tick(fresh=False)
        self.assertFalse(self.state.active)
        self.assertGreaterEqual(self.io.stops, 1)

        self.tick(fresh=True)
        self.tick('g', fresh=True)
        self.assertTrue(self.state.active)
        self.assertTrue(self.tick('p'))
        self.assertFalse(self.state.active)
        self.assertFalse(self.tick('q'))

    def test_validate_configuration_accepts_any_tool_and_firmware(self):
        limits = validate_configuration(robot_config(linear=0.35, angular=50.0))
        self.assertAlmostEqual(limits.linear_m_s, 0.35)
        self.assertAlmostEqual(limits.angular_deg_s, 50.0)
        with self.assertRaises(DiagnosticError):
            validate_configuration(robot_config(operating='FAULT'))

    def test_optional_observation_depth_range_enforced_only_when_configured(self):
        # Default (depth_range_m=None): close-range 0.15 m is accepted
        close_part = self.io.pose().copy()
        close_part[2, 3] += 0.15
        self.tick(part=close_part)
        self.tick(part=close_part)
        self.assertEqual(self.state.input_status, 'VALID_TRACKING')

        # Explicitly configured depth_range_m=(0.30, 0.90): rejects 0.15 m
        cfg_strict = FollowConfig(observation=ObservationConfig(depth_range_m=(0.30, 0.90)))
        self.state = FollowState(np.eye(4), 9_000_000_000, cfg_strict, self.control_limits,
                                 bounds_m=BOUNDS, center_m=CENTER)
        self.session.state = self.state
        self.tick(part=close_part)
        self.tick(part=close_part)
        self.assertIn('OBJECT_DEPTH_OUTSIDE', self.state.input_status)

    def test_fast_object_motion_is_not_blocked_by_pose_jump_guard(self):
        self.teach_enable()
        moved = self.part.copy()
        moved[0, 3] += 0.15  # Large instant step (would have triggered old OBJECT_POSE_JUMP)
        self.tick(part=moved)
        self.assertTrue(self.state.active)

    def test_cli_overrides_leave_unspecified_speed_caps_as_none(self):
        import argparse
        args = argparse.Namespace(
            config=None, ip=None, follow_mode='position', loop_period_s=None,
            position_gain=4.0, rotation_gain=None, position_deadband_mm=None,
            rotation_deadband_deg=None, speed_mm_s=None, angular_deg_s=None,
            accel_mm_s2=None, angular_accel_deg_s2=None, image_age_ms=None,
            no_depth_correction=False,
        )
        cfg = build_config_from_args(args)
        self.assertEqual(cfg.control.follow_mode, 'position')
        self.assertEqual(cfg.control.position_gain, 4.0)
        self.assertIsNone(cfg.control.linear_speed_limit_m_s)
        self.assertIsNone(cfg.control.angular_speed_limit_deg_s)


if __name__ == '__main__':
    unittest.main()
