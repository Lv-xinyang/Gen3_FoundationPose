from dataclasses import replace
import math
from pathlib import Path
import socket
import sys
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from follow_core import (ControlLimits, VelocityController, VelocityDecision,
                         camera_geometry, follow_target, inverse,
                         kortex_twist_message, part_in_base, rigid,
                         teach_offset)
from follow_check import synthetic_preview, verify_sources
from third_party.moveit_pose_tracking import pose_error


def transform(translation=(0, 0, 0), rotvec=(0, 0, 0)):
    value = np.eye(4)
    value[:3, :3] = Rotation.from_rotvec(rotvec).as_matrix()
    value[:3, 3] = translation
    return value


class GeometryTests(unittest.TestCase):
    def test_transform_direction_and_rotating_cad_center(self):
        result = part_in_base(transform((1, 0, 0)), transform(rotvec=(0, 0, math.pi / 2)),
                              transform((.2, 0, .6)), transform((.09, .07, .019)))
        np.testing.assert_allclose(result[:3, 3], [.93, .29, .619], atol=1e-12)

    def test_eye_in_hand_cancels_camera_ego_motion(self):
        stationary_part = transform((.6, .3, .4), (.2, .1, -.3))
        mount = transform((0, .05, -.12), (0, 0, math.pi))
        center = transform((.09, .07, .019))
        for tcp in (transform(), transform((.1, -.05, .03), (.3, -.2, .5))):
            observation = inverse(mount) @ inverse(tcp) @ stationary_part @ inverse(center)
            recovered = part_in_base(tcp, mount, observation, center)
            np.testing.assert_allclose(recovered, stationary_part, atol=1e-12)

    def test_fixed_offset_preserved_after_part_rotation_and_translation(self):
        initial_part = transform((.3, 0, .6), (.2, .1, .3))
        initial_tcp = transform((.1, 0, .3), (.1, .4, -.1))
        offset = teach_offset(initial_part, initial_tcp)
        np.testing.assert_allclose(follow_target(initial_part, offset), initial_tcp, atol=1e-12)
        new_part = transform((.35, .02, .65), (.1, math.pi / 2, .3))
        np.testing.assert_allclose(inverse(new_part) @ follow_target(new_part, offset), offset, atol=1e-12)

    def test_rigid_rejects_nan_reflection_scale_and_bottom_row(self):
        for bad in (np.full((4, 4), np.nan), np.diag([-1., 1, 1, 1]),
                    np.diag([1.1, 1, 1, 1]), np.diag([1., 1, 1, 2])):
            with self.assertRaises(ValueError):
                rigid(bad)
        rounded = transform(rotvec=(.3, -.2, .4)).astype(np.float32)
        np.testing.assert_allclose(rigid(rounded)[:3, :3].T @ rigid(rounded)[:3, :3], np.eye(3), atol=1e-12)

    def test_rotation_shortest_path_at_euler_wrap_and_in_base_frame(self):
        desired = transform(rotvec=(0, 0, math.radians(-179)))
        current = transform(rotvec=(0, 0, math.radians(179)))
        np.testing.assert_allclose(pose_error(desired, current)[1], [0, 0, math.radians(2)], atol=1e-12)
        current = transform(rotvec=(0, 0, math.pi / 2))
        desired = transform(rotvec=(.1, 0, 0)) @ current
        np.testing.assert_allclose(pose_error(desired, current)[1], [.1, 0, 0], atol=1e-12)

    def test_camera_geometry_projects_and_checks_visibility(self):
        bounds = [[-.09, -.07, -.019], [.09, .07, .019]]
        K = [[650, 0, 320], [0, 650, 240], [0, 0, 1]]
        def check(position):
            return camera_geometry(transform(position), np.eye(4), bounds, K, (640, 480))
        self.assertTrue(check((0, 0, .6))['passed'])
        self.assertIn('center_behind_camera', check((-1.41, 1.14, -.32))['reasons'])
        self.assertFalse(check((1, 0, .6))['passed'])


class VelocityTests(unittest.TestCase):
    def setUp(self):
        self.limits = ControlLimits(
            position_gain=1.0,
            rotation_gain=1.0,
            linear_speed_m_s=0.05,
            angular_speed_rad_s=math.radians(20),
            linear_accel_m_s2=0.1,
            angular_accel_rad_s2=math.radians(40),
            position_deadband_m=0.002,
            rotation_deadband_rad=math.radians(1),
            observation_timeout_s=0.3,
            feedback_timeout_s=0.1,
            max_step_s=0.1,
        )
        self.controller = VelocityController(self.limits)
        self.controller.reset(1.0)
        self.target = transform((1, 1, 1), (.6, .6, .6))

    def step(self, now=1.02, **overrides):
        args = dict(observation_at=now, feedback_at=now, now=now, observation_valid=True)
        args.update(overrides)
        return self.controller.step(self.target, np.eye(4), **args)

    def test_optional_speed_and_accel_caps_when_configured(self):
        previous_linear, previous_angular = np.zeros(3), np.zeros(3)
        now = 1.0
        for i in range(60):
            dt = 0.01 if i % 2 else 0.035
            now += dt
            if i == 30:
                self.target = transform((-1, -1, -1), (-.6, -.6, -.6))
            decision = self.step(now)
            self.assertFalse(decision.stop_requested)
            self.assertLessEqual(np.linalg.norm(decision.linear_m_s), 0.05 + 1e-12)
            self.assertLessEqual(np.linalg.norm(decision.angular_rad_s), math.radians(20) + 1e-12)
            self.assertLessEqual(np.linalg.norm(decision.linear_m_s - previous_linear), 0.1 * dt + 1e-12)
            self.assertLessEqual(np.linalg.norm(decision.angular_rad_s - previous_angular), math.radians(40) * dt + 1e-12)
            previous_linear, previous_angular = decision.linear_m_s, decision.angular_rad_s

    def test_unbounded_default_applies_direct_proportional_gain(self):
        ctrl = VelocityController(ControlLimits(position_gain=3.0, rotation_gain=2.0))
        ctrl.reset(1.0)
        target = transform((0.2, 0.0, 0.0), (0.0, 0.0, 0.5))
        decision = ctrl.step(target, np.eye(4), observation_at=1.02, feedback_at=1.02, now=1.02)
        self.assertFalse(decision.stop_requested)
        np.testing.assert_allclose(decision.linear_m_s, [0.6, 0.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(decision.angular_rad_s, [0.0, 0.0, 1.0], atol=1e-12)

    def test_deadbands_zero_small_error(self):
        self.target = transform((.001, 0, 0), (0, math.radians(0.5), 0))
        decision = self.step()
        np.testing.assert_array_equal(decision.linear_m_s, [0, 0, 0])
        np.testing.assert_array_equal(decision.angular_rad_s, [0, 0, 0])

    def test_invalid_or_old_input_latches_until_reset(self):
        scenarios = [
            ({'observation_at': 0.5}, 'stale_observation'),
            ({'feedback_at': 0.5}, 'stale_feedback'),
            ({'observation_at': 2.0}, 'future_timestamp'),
            ({'feedback_at': float('nan')}, 'invalid_timestamp'),
            ({'observation_valid': False}, 'invalid_observation'),
            ({'now': 1.2}, 'invalid_loop_interval'),
        ]
        for options, reason in scenarios:
            with self.subTest(reason=reason):
                self.controller.reset(1.0)
                self.assertEqual(self.step(**options).reason, reason)
                held = self.step(1.04)
                self.assertTrue(held.stop_requested)
                np.testing.assert_array_equal(held.linear_m_s, [0, 0, 0])
                self.controller.reset(1.04)
                self.assertFalse(self.step(1.06).stop_requested)

    def test_bad_matrix_does_not_produce_command(self):
        self.target[0, 0] = np.nan
        decision = self.step()
        self.assertEqual(decision.reason, 'invalid_pose')
        with self.assertRaises(ValueError):
            kortex_twist_message(decision)

    def test_invalid_settings_rejected(self):
        for name, value in (('position_gain', float('nan')), ('linear_speed_m_s', 0),
                            ('linear_accel_m_s2', -1), ('observation_timeout_s', float('inf'))):
            with self.assertRaises(ValueError):
                replace(ControlLimits(), **{name: value})

    def test_sdk_conversion_base_frame_and_no_network(self):
        from kortex_api.autogen.messages import Base_pb2
        decision = VelocityDecision(np.array([.01, 0, 0]), np.array([0, 0, math.radians(5)]), False, 'ok')
        with patch.object(socket, 'socket', side_effect=AssertionError('Network forbidden')):
            command = kortex_twist_message(decision, self.limits)
            fixture = synthetic_preview()
        self.assertEqual(command.reference_frame, Base_pb2.CARTESIAN_REFERENCE_FRAME_BASE)
        self.assertAlmostEqual(command.twist.angular_z, 5.0)
        self.assertAlmostEqual(command.twist.linear_x, 0.01)
        np.testing.assert_allclose(fixture['target_TCP_translation_m'], [0.01, 0, 0], atol=1e-12)
        self.assertEqual(len(verify_sources()), 4)


if __name__ == '__main__':
    unittest.main()
