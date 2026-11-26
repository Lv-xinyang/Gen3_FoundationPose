"""Basic XYZ follow regressions, using the production controller and fake robot."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

import test_follow_demo as demo_cases
from follow_core import follow_target, teach_offset, position_follow_target, pose_error
from follow_state import DemoLimits, FollowState
from follow_offline import simulate


class PositionFollowTests(unittest.TestCase):
    def make_case(self, limits=None):
        case = demo_cases.FollowDemoTests()
        case.setUp()
        case.state = FollowState(np.eye(4), 9_000_000_000, limits)  # Actual defaults unless explicit.
        case.state.connection_id = case.io.connection_id
        case.session.state = case.state
        return case

    def test_default_tracks_xyz_while_ignoring_object_rotation(self):
        case = self.make_case()
        case.teach_enable()
        initial = case.io.pose()
        desired = case.part.copy()
        shift = np.array([.02, -.01, .008])
        for f in np.linspace(0, 1, 25):
            desired[:3, 3] = case.part[:3, 3] + shift * f
            desired[:3, :3] = Rotation.from_euler('xyz', [8*f, -4*f, 10*f], degrees=True).as_matrix()
            case.tick(part=desired)
        for _ in range(70):
            case.tick(part=desired)
        self.assertTrue(case.state.active)
        # Stationary hold retains the settled sample, including micrometre-scale
        # interpolation error, instead of tracking that numerical jitter.
        np.testing.assert_allclose(case.state.observation['target'][:3, 3], initial[:3, 3] + shift, atol=.0001)
        np.testing.assert_allclose(case.io.pose()[:3, 3], initial[:3, 3] + shift, atol=.0021)
        np.testing.assert_allclose(case.io.pose()[:3, :3], initial[:3, :3], atol=1e-9)
        self.assertGreater(max(np.linalg.norm(d.linear_m_s) for d in case.io.decisions), .01)
        self.assertLessEqual(max(np.linalg.norm(d.linear_m_s) for d in case.io.decisions), .100001)
        self.assertTrue(all(np.linalg.norm(d.angular_rad_s) < 1e-9 for d in case.io.decisions))
        for a, b in zip(case.io.decisions, case.io.decisions[1:]):
            self.assertLessEqual(np.linalg.norm(b.linear_m_s-a.linear_m_s), .015001)

    def test_orientation_estimate_alone_cannot_orbit_the_tool(self):
        case = self.make_case()
        case.teach_enable()
        initial = case.io.pose()
        for angle in np.linspace(0, 20, 35):
            part = case.part.copy()
            part[:3, :3] = Rotation.from_euler('y', angle, degrees=True).as_matrix()
            case.tick(part=part)
        self.assertTrue(case.state.active)
        np.testing.assert_allclose(case.io.pose(), initial, atol=1e-10)

    def test_delayed_camera_and_moving_robot_converge_to_translation(self):
        case = self.make_case()
        case.warm_up_delayed_input()
        began = case.io.now
        initial = case.io.pose()
        for _ in range(100):
            # This is the object's location AT image receipt, 350 ms in the past.
            fraction = np.clip((case.io.now + .05 - .35 - began) / 1.5, 0, 1)
            part = case.part.copy()
            part[:3, 3] += [.02*fraction, .01*fraction, 0]
            case.tick(part=part, source_age=.35)
        self.assertTrue(case.state.active)
        np.testing.assert_allclose(case.io.pose()[:3, 3], initial[:3, 3] + [.02, .01, 0], atol=.0021)

    def test_explicit_workspace_stop_and_camera_loss_still_stop(self):
        for cause in ('workspace', 'camera'):
            with self.subTest(cause=cause):
                case = self.make_case()
                case.state = FollowState(np.eye(4), 9_000_000_000, DemoLimits(radius_mm=60, workspace_policy='stop'))
                case.state.connection_id = case.io.connection_id
                case.session.state = case.state
                case.teach_enable()
                if cause == 'workspace':
                    for distance in np.linspace(0, .07, 60):
                        part = case.part.copy()
                        part[0, 3] += distance
                        case.tick(part=part)
                    self.assertEqual(case.state.last_stop_reason, 'TARGET_TCP_OUTSIDE_START_WORKSPACE')
                else:
                    case.session.tick(dict(status='closed'))
                self.assertFalse(case.state.active)
                self.assertTrue(case.status['stops'][-1]['observed_stationary'])

    def test_optional_boundary_limits_target_and_returns_without_latching_pause(self):
        case = self.make_case(DemoLimits(radius_mm=150))
        case.teach_enable()
        origin = case.state.origin.copy()
        for distance in np.r_[np.linspace(0, .20, 60), np.full(70, .20), np.linspace(.20, .02, 60), np.full(70, .02)]:
            part = case.part.copy()
            part[0, 3] += distance
            case.tick(part=part)
            self.assertTrue(case.state.active)
            self.assertLessEqual(np.linalg.norm(case.state.observation['target'][:3,3]-origin[:3,3]), .145001)
            self.assertLess(np.linalg.norm(case.io.pose()[:3,3]-origin[:3,3]), .15)
        self.assertTrue(any(row.get('workspace_limited') for row in case.rows))
        self.assertFalse(case.state.observation['workspace_limited'])
        self.assertAlmostEqual(case.io.pose()[0,3]-origin[0,3], .02, delta=.0021)

    def test_actual_tcp_outside_workspace_still_rejected(self):
        case = self.make_case(DemoLimits(radius_mm=150))
        case.teach_enable()
        case.io.xyz[0] += .151
        with self.assertRaisesRegex(ValueError, 'MEASURED_TCP_OUTSIDE_START_WORKSPACE'):
            case.tick()

    def test_default_follows_beyond_15cm_without_clipping_and_stops_on_stale_input(self):
        case = self.make_case()
        case.teach_enable()
        origin = case.io.pose()
        for distance in np.r_[np.linspace(0, .22, 100), np.full(90, .22)]:
            part = case.part.copy()
            part[0, 3] += distance
            case.tick(part=part)
            self.assertTrue(case.state.active)
            self.assertFalse(case.state.observation['workspace_limited'])
            np.testing.assert_array_equal(case.state.observation['target'], case.state.observation['raw_target'])
            # Startup includes the 3 mm hold plus one fresh-frame confirmation;
            # once released, verify the long target remains unclipped.
            tolerance = .006 if distance < .01 else .0021
            self.assertAlmostEqual(case.state.observation['target'][0, 3]-origin[0, 3], distance, delta=tolerance)
        self.assertAlmostEqual(case.io.pose()[0, 3]-origin[0, 3], .22, delta=.0021)
        self.assertLessEqual(max(np.linalg.norm(d.linear_m_s) for d in case.io.decisions), .100001)
        for _ in range(10):
            case.tick(fresh=False)
        self.assertFalse(case.state.active)
        self.assertTrue(case.status['stops'][-1]['observed_stationary'])

    def test_zero_radius_disables_translation_only_in_both_modes(self):
        for mode in ('position', 'pose'):
            with self.subTest(mode=mode):
                state = FollowState(np.eye(4), 0, DemoLimits(follow_mode=mode, rotation_deg=12))
                state.origin = np.eye(4)
                moved = np.eye(4)
                moved[:3, 3] = [.25, -.2, .1]
                for label in ('TARGET_TCP', 'MEASURED_TCP'):
                    state.in_workspace(moved, label)
                moved[:3, :3] = Rotation.from_euler('x', 13, degrees=True).as_matrix()
                with self.assertRaisesRegex(ValueError, 'OUTSIDE_START_WORKSPACE'):
                    state.in_workspace(moved, 'MEASURED_TCP')

    def test_pause_and_tracking_reset_preserve_position_reference(self):
        case = self.make_case()
        case.teach_enable()
        reference = case.state.reference_part.copy(), case.state.reference_tcp.copy()
        case.tick('p')
        case.state.reset_tracking(case.io.now)
        for _ in range(12):
            case.tick()
        self.assertFalse(case.state.active)
        np.testing.assert_array_equal(case.state.reference_part, reference[0])
        np.testing.assert_array_equal(case.state.reference_tcp, reference[1])
        case.tick('g')
        self.assertTrue(case.state.active)

    def test_position_and_pose_follow_differ_when_tcp_offset_rotates(self):
        fixture = json.loads((Path(__file__).parent / 'fixtures/position_follow_geometry.json').read_text())
        part, reference, tcp = (np.array(fixture[k]) for k in ('part', 'reference_part', 'reference_tcp'))
        pose_target = follow_target(part, teach_offset(reference, tcp))
        position_target = position_follow_target(part, reference, tcp)
        # The center moves (20, -10, 30) mm. Its quarter-turn sends a taught
        # 100 mm TCP offset from +X to +Y when following the full pose.
        np.testing.assert_allclose(pose_target[:3, 3] - tcp[:3, 3], [-.08, .09, .03], atol=1e-12)
        np.testing.assert_allclose(position_target[:3, 3] - tcp[:3, 3], [.02, -.01, .03], atol=1e-12)
        np.testing.assert_allclose(position_target[:3, :3], tcp[:3, :3], atol=1e-12)

    def test_integrated_default_is_position_follow(self):
        with tempfile.TemporaryDirectory() as directory:
            self.assertEqual(simulate(directory), 0)
            report = json.loads((Path(directory) / 'report.json').read_text())
            self.assertEqual(report['follow_mode'], 'position')
            self.assertEqual(report['robot_connections_opened'], 0)
            self.assertAlmostEqual(report['rotation_deg'], 0, delta=1e-6)
            self.assertGreater(report['tcp_displacement_mm'], 1)


if __name__ == '__main__':
    unittest.main()
