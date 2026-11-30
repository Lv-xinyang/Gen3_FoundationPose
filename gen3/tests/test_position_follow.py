"""XYZ position-follow tests using the simplified controller and fake robot."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

import test_follow_demo as demo_cases
from config import ControlConfig, FollowConfig, RobotTwistLimits, resolve_control_limits
from follow_controller import FollowController
from geometry_control import compute_6dof_target, compute_position_target, compute_relative_offset
from offline_sim import simulate


class PositionFollowTests(unittest.TestCase):
    def make_case(self, control_cfg=None):
        case = demo_cases.FollowDemoTests()
        case.setUp()
        cfg = FollowConfig(
            control=control_cfg or ControlConfig(
                follow_mode='position', filter_min_cutoff_pos_hz=None, filter_min_cutoff_rot_hz=None),
            observation=demo_cases.ObservationConfig(camera_latency_s=0.0),
        )
        limits, _ = resolve_control_limits(cfg.control, RobotTwistLimits(0.5, 60.0))
        case.state = FollowController(np.eye(4), 9_000_000_000, cfg, limits,
                                 bounds_m=demo_cases.BOUNDS, center_m=demo_cases.CENTER, tool_transform=case.tool)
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
            desired[:3, :3] = Rotation.from_euler('xyz', [8 * f, -4 * f, 10 * f], degrees=True).as_matrix() @ case.part[:3, :3]
            case.tick(part=desired)
        for _ in range(70):
            case.tick(part=desired)
        self.assertTrue(case.state.active)
        np.testing.assert_allclose(case.io.pose()[:3, 3], initial[:3, 3] + shift, atol=0.001)
        np.testing.assert_allclose(case.io.pose()[:3, :3], initial[:3, :3], atol=0.01)

    def test_object_rotation_alone_does_not_move_tool(self):
        case = self.make_case()
        case.teach_enable()
        initial = case.io.pose()
        for angle in np.linspace(0, 20, 20):
            part = case.part.copy()
            part[:3, :3] = Rotation.from_euler('y', angle, degrees=True).as_matrix() @ case.part[:3, :3]
            case.tick(part=part)
        self.assertTrue(case.state.active)
        np.testing.assert_allclose(case.io.pose(), initial, atol=1e-4)

    def test_follows_large_displacement_without_workspace_clipping(self):
        case = self.make_case()
        case.teach_enable()
        origin = case.io.pose()
        for distance in np.r_[np.linspace(0, 0.12, 40), np.full(60, 0.12)]:
            part = case.part.copy()
            part[1, 3] += distance
            case.tick(part=part)
            self.assertTrue(case.state.active)
        self.assertAlmostEqual(case.io.pose()[1, 3] - origin[1, 3], 0.12, delta=0.002)

    def test_position_and_pose_follow_differ_when_tcp_offset_rotates(self):
        fixture = json.loads((Path(__file__).parent / 'fixtures/position_follow_geometry.json').read_text())
        part, reference, tcp = (np.array(fixture[k]) for k in ('part', 'reference_part', 'reference_tcp'))
        pose_target = compute_6dof_target(part, compute_relative_offset(reference, tcp))
        position_target = compute_position_target(part, reference, tcp)
        np.testing.assert_allclose(pose_target[:3, 3] - tcp[:3, 3], [-0.08, 0.09, 0.03], atol=1e-12)
        np.testing.assert_allclose(position_target[:3, 3] - tcp[:3, 3], [0.02, -0.01, 0.03], atol=1e-12)
        np.testing.assert_allclose(position_target[:3, :3], tcp[:3, :3], atol=1e-12)

    def test_offline_simulation_in_position_mode(self):
        cfg = FollowConfig(control=ControlConfig(follow_mode='position'))
        with tempfile.TemporaryDirectory() as directory:
            self.assertEqual(simulate(directory, config=cfg), 0)
            report = json.loads((Path(directory) / 'report.json').read_text())
            self.assertEqual(report['follow_mode'], 'position')
            self.assertLess(report['rotation_deg'], 0.3)
            self.assertGreater(report['tcp_displacement_mm'], 1.0)


if __name__ == '__main__':
    unittest.main()
