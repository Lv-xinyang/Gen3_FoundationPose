"""Tests for unified configuration, STL bounds auto-computation, and robot limit resolution."""
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'gen3'))

from config import (ControlConfig, FollowConfig, ObjectConfig, ObservationConfig,
                    RobotConfig, RobotTwistLimits, extract_robot_twist_limits,
                    load_config, load_mesh_bounds, resolve_control_limits)


class ConfigTests(unittest.TestCase):
    def test_default_json_loads_cleanly_with_no_software_speed_caps(self):
        cfg = load_config()
        self.assertEqual(cfg.robot.ip, '192.168.1.10')
        self.assertEqual(cfg.control.follow_mode, 'pose')
        self.assertIsNone(cfg.control.linear_speed_limit_m_s)
        self.assertIsNone(cfg.control.angular_speed_limit_deg_s)
        self.assertIsNone(cfg.control.joint_speed_limit_deg_s)
        self.assertIsNotNone(cfg.control.linear_accel_limit_m_s2)
        self.assertIsNotNone(cfg.control.filter_min_cutoff_pos_hz)
        self.assertEqual(cfg.control.feedforward_gain, 0.0)
        self.assertIsNone(cfg.observation.depth_range_m)
        self.assertIsNone(cfg.observation.min_visible_box_fraction)

    def test_no_artificial_gpt_ceilings_on_gains_or_speeds(self):
        ctrl = ControlConfig(
            position_gain=15.0,
            rotation_gain=12.0,
            linear_speed_limit_m_s=1.0,
            angular_speed_limit_deg_s=120.0,
            linear_accel_limit_m_s2=5.0,
            angular_accel_limit_deg_s2=360.0,
            observation_timeout_s=2.0,
        )
        self.assertEqual(ctrl.linear_speed_limit_m_s, 1.0)
        self.assertEqual(ctrl.angular_speed_limit_deg_s, 120.0)

    def test_invalid_nonpositive_values_rejected(self):
        for kwargs in (
            dict(position_gain=0.0),
            dict(linear_speed_limit_m_s=-0.1),
            dict(position_deadband_m=-0.001),
            dict(follow_mode='invalid'),
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                ControlConfig(**kwargs)

    def test_auto_bounds_from_binary_stl_matches_step_target(self):
        bounds, center = ObjectConfig().resolve_geometry(ROOT)
        np.testing.assert_allclose(bounds, [[0.0, 0.0, 0.0], [0.18, 0.14, 0.038]], atol=1e-4)
        np.testing.assert_allclose(center, [0.09, 0.07, 0.019], atol=1e-4)

    def test_auto_bounds_supports_ascii_stl_and_obj(self):
        with tempfile.TemporaryDirectory() as folder:
            ascii_stl = Path(folder) / 'box.stl'
            ascii_stl.write_text(
                'solid box\n'
                '  facet normal 0 0 1\n'
                '    outer loop\n'
                '      vertex 0 0 0\n'
                '      vertex 100 0 0\n'
                '      vertex 100 50 20\n'
                '    endloop\n'
                '  endfacet\n'
                'endsolid box\n',
                encoding='utf-8',
            )
            bounds = load_mesh_bounds(ascii_stl, scale=0.001)
            np.testing.assert_allclose(bounds, [[0, 0, 0], [0.1, 0.05, 0.02]])

            obj = Path(folder) / 'part.obj'
            obj.write_text('v -1 -2 -3\nv 3 4 5\n', encoding='utf-8')
            np.testing.assert_allclose(load_mesh_bounds(obj, scale=0.1), [[-0.1, -0.2, -0.3], [0.3, 0.4, 0.5]])

    def test_extract_robot_twist_limits_prefers_cartesian_joystick_soft_limits(self):
        cfg = dict(
            hard_limits=dict(twist_linear=0.5, twist_angular=60.0),
            soft_limits=dict(kinematic_limits_list=[
                dict(control_mode='CARTESIAN_TRAJECTORY', twist_linear=0.25, twist_angular=30.0),
                dict(control_mode='CARTESIAN_JOYSTICK', twist_linear=0.4, twist_angular=45.0),
            ]),
        )
        limits = extract_robot_twist_limits(cfg)
        self.assertAlmostEqual(limits.linear_m_s, 0.4)
        self.assertAlmostEqual(limits.angular_deg_s, 45.0)
        self.assertEqual(limits.source, 'robot_soft_limits:CARTESIAN_JOYSTICK')

        # Fallback to hard_limits when CARTESIAN_JOYSTICK row is absent
        cfg_hard_only = dict(hard_limits=dict(twist_linear=0.5, twist_angular=60.0),
                             soft_limits=dict(kinematic_limits_list=[]))
        fallback = extract_robot_twist_limits(cfg_hard_only)
        self.assertAlmostEqual(fallback.linear_m_s, 0.5)
        self.assertEqual(fallback.source, 'robot_hard_limits')

    def test_resolve_control_limits_uses_robot_firmware_defaults_unless_overridden(self):
        fw = RobotTwistLimits(linear_m_s=0.5, angular_deg_s=60.0)

        # Default (None overrides): uses robot firmware limits directly
        limits, summary = resolve_control_limits(ControlConfig(), fw)
        self.assertAlmostEqual(limits.linear_speed_m_s, 0.5)
        self.assertAlmostEqual(limits.angular_speed_rad_s, math.radians(60.0))
        self.assertAlmostEqual(limits.linear_accel_m_s2, 0.6)
        self.assertEqual(summary['clamped_by_robot_firmware'], [])

        # Lower explicit software override: honored
        limits2, summary2 = resolve_control_limits(
            ControlConfig(linear_speed_limit_m_s=0.1, angular_speed_limit_deg_s=15.0,
                          linear_accel_limit_m_s2=0.5), fw)
        self.assertAlmostEqual(limits2.linear_speed_m_s, 0.1)
        self.assertAlmostEqual(limits2.angular_speed_rad_s, math.radians(15.0))
        self.assertAlmostEqual(limits2.linear_accel_m_s2, 0.5)
        self.assertEqual(summary2['effective']['linear_speed_source'], 'software_override')

        # Higher explicit software override: clamped to robot firmware limit with notice
        limits3, summary3 = resolve_control_limits(
            ControlConfig(linear_speed_limit_m_s=1.0, angular_speed_limit_deg_s=100.0), fw)
        self.assertAlmostEqual(limits3.linear_speed_m_s, 0.5)
        self.assertAlmostEqual(limits3.angular_speed_rad_s, math.radians(60.0))
        self.assertEqual(len(summary3['clamped_by_robot_firmware']), 2)

    def test_load_custom_json_file(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'custom.json'
            path.write_text(json.dumps(dict(
                robot=dict(ip='192.168.2.20', loop_period_s=0.02),
                control=dict(follow_mode='position', linear_speed_limit_m_s=0.2),
                observation=dict(depth_range_m=[0.1, 1.5], min_visible_box_fraction=0.7),
            )), encoding='utf-8')
            cfg = load_config(path)
            self.assertEqual(cfg.robot.ip, '192.168.2.20')
            self.assertEqual(cfg.robot.loop_period_s, 0.02)
            self.assertEqual(cfg.control.follow_mode, 'position')
            self.assertEqual(cfg.control.linear_speed_limit_m_s, 0.2)
            self.assertEqual(cfg.observation.depth_range_m, (0.1, 1.5))
            self.assertEqual(cfg.observation.min_visible_box_fraction, 0.7)


if __name__ == '__main__':
    unittest.main()
