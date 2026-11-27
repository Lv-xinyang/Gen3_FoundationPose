"""XYZ position-follow tests using the simplified controller and fake robot."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

import test_follow_demo as demo_cases
from config import ControlConfig, FollowConfig, RobotTwistLimits, resolve_control_limits
from follow_core import follow_target, position_follow_target, teach_offset
from follow_offline import simulate
from follow_state import FollowState


class PositionFollowTests(unittest.TestCase):
    def make_case(self, control_cfg=None):
        case = demo_cases.FollowDemoTests()
        case.setUp()
        cfg = FollowConfig(control=control_cfg or ControlConfig(follow_mode='position'))
        limits, _ = resolve_control_limits(cfg.control, RobotTwistLimits(0.5, 60.0))
        case.state = FollowState(np.eye(4), 9_000_000_000, cfg, limits,
                                 bounds_m=demo_cases.BOUNDS, center_m=demo_cases.CENTER)
        case.session.state = case.state
        return case

    def test_tracks_xyz_while_holding_tcp_orientation(self):
        case = self.make_case()
        case.teach_enable()
        initial = case.io.pose()
        desired = case.part.copy()
        shift = np.array([0.02, -0.01, 0.008])
        for f in np.linspace(0, 1, 25):
            desired[:3, 3] = case.part[:3, 3] + shift * f
            desired[:3, :3] = Rotation.from_euler('xyz', [8 * f, -4 * f, 10 * f], degrees=True).as_matrix()
            case.tick(part=desired)
        for _ in range(50):
            case.tick(part=desired)
        self.assertTrue(case.state.active)
        np.testing.assert_allclose(case.io.pose()[:3, 3], initial[:3, 3] + shift, atol=0.0005)
        np.testing.assert_allclose(case.io.pose()[:3, :3], initial[:3, :3], atol=1e-9)
        self.assertTrue(all(np.linalg.norm(d.angular_rad_s) < 1e-9 for d in case.io.decisions))

    def test_object_rotation_alone_does_not_move_tool(self):
        case = self.make_case()
        case.teach_enable()
        initial = case.io.pose()
        for angle in np.linspace(0, 20, 20):
            part = case.part.copy()
            part[:3, :3] = Rotation.from_euler('y', angle, degrees=True).as_matrix()
            case.tick(part=part)
        self.assertTrue(case.state.active)
        np.testing.assert_allclose(case.io.pose(), initial, atol=1e-9)

    def test_follows_large_displacement_without_workspace_clipping(self):
        case = self.make_case()
        case.teach_enable()
        origin = case.io.pose()
        for distance in np.r_[np.linspace(0, 0.25, 40), np.full(50, 0.25)]:
            part = case.part.copy()
            part[0, 3] += distance
            case.tick(part=part)
            self.assertTrue(case.state.active)
        self.assertAlmostEqual(case.io.pose()[0, 3] - origin[0, 3], 0.25, delta=0.001)

    def test_position_and_pose_follow_differ_when_tcp_offset_rotates(self):
        fixture = json.loads((Path(__file__).parent / 'fixtures/position_follow_geometry.json').read_text())
        part, reference, tcp = (np.array(fixture[k]) for k in ('part', 'reference_part', 'reference_tcp'))
        pose_target = follow_target(part, teach_offset(reference, tcp))
        position_target = position_follow_target(part, reference, tcp)
        np.testing.assert_allclose(pose_target[:3, 3] - tcp[:3, 3], [-0.08, 0.09, 0.03], atol=1e-12)
        np.testing.assert_allclose(position_target[:3, 3] - tcp[:3, 3], [0.02, -0.01, 0.03], atol=1e-12)
        np.testing.assert_allclose(position_target[:3, :3], tcp[:3, :3], atol=1e-12)

    def test_offline_simulation_in_position_mode(self):
        cfg = FollowConfig(control=ControlConfig(follow_mode='position'))
        with tempfile.TemporaryDirectory() as directory:
            self.assertEqual(simulate(directory, config=cfg), 0)
            report = json.loads((Path(directory) / 'report.json').read_text())
            self.assertEqual(report['follow_mode'], 'position')
            self.assertAlmostEqual(report['rotation_deg'], 0.0, delta=1e-6)
            self.assertGreater(report['tcp_displacement_mm'], 1.0)


if __name__ == '__main__':
    unittest.main()
