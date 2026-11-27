"""Depth-assisted optical Z tests, no hardware."""
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'gen3'), str(ROOT / 'upstream')]
from config import ControlConfig, FollowConfig, RobotTwistLimits, resolve_control_limits
from depth_position import DepthPosition
from follow_core import inverse
from follow_state import FollowState
from pose_output import depth_support
import test_follow_demo as demo_cases

K = np.array([[650, 0, 320], [0, 650, 240], [0, 0, 1.]])
BOUNDS = [[0, 0, 0], [0.18, 0.14, 0.038]]
CENTER = np.eye(4)
CENTER[:3, 3] = [0.09, 0.07, 0.019]


class DepthPositionTests(unittest.TestCase):
    def pose(self):
        center = np.eye(4)
        center[:3, 3] = [0.02, 0.01, 0.619]
        return center @ inverse(CENTER)

    def test_measured_distance_moves_center_while_raw_pose_depth_is_stuck(self):
        tracker = DepthPosition()
        pose = self.pose()
        for surface in (0.600, 0.570, 0.630):
            result = tracker.observe(np.full((480, 640), surface), K, pose, BOUNDS, np.eye(4))
            self.assertTrue(result['valid'])
            self.assertAlmostEqual(result['center_C_m'][2], surface + 0.019)
            np.testing.assert_allclose(np.array(result['center_C_m'])[:2] / result['center_C_m'][2],
                                       [0.02 / 0.619, 0.01 / 0.619])
        np.testing.assert_array_equal(pose, self.pose())

    def test_missing_mixed_and_unrelated_depth_are_rejected(self):
        tracker = DepthPosition()
        depth = np.full((480, 640), 0.6)
        self.assertTrue(tracker.observe(depth, K, self.pose(), BOUNDS, np.eye(4))['valid'])
        for invalid in (np.zeros_like(depth), np.full_like(depth, 0.9),
                        np.where(np.indices(depth.shape)[0] % 2, 0.5, 0.7)):
            self.assertFalse(tracker.observe(invalid, K, self.pose(), BOUNDS, np.eye(4))['valid'])

    def test_minority_depth_outliers_do_not_move_the_goal(self):
        depth = np.full((480, 640), 0.6)
        depth[::10] = 0.4
        result = DepthPosition().observe(depth, K, self.pose(), BOUNDS, np.eye(4))
        self.assertTrue(result['valid'])
        self.assertAlmostEqual(result['surface_depth_m'], 0.6)

    def case(self):
        case = demo_cases.FollowDemoTests()
        case.setUp()
        cfg = FollowConfig(control=ControlConfig(follow_mode='position'))
        limits, _ = resolve_control_limits(cfg.control, RobotTwistLimits(0.5, 60.0))
        case.state = FollowState(np.eye(4), 9_000_000_000, cfg, limits,
                                 bounds_m=BOUNDS, center_m=CENTER[:3, 3])
        case.session.state = case.state
        return case

    def test_optical_z_and_diagonal_motion_with_fallback_on_missing_depth(self):
        for shift_C in ([0, 0, -0.03], [0, 0, 0.03], [0.025, -0.02, -0.03]):
            with self.subTest(shift_C=shift_C):
                case = self.case()
                case.state.mount[:3, :3] = Rotation.from_euler('xyz', [15, 25, 20], degrees=True).as_matrix()
                optical_axis = case.state.mount[:3, 2]
                motion_B = case.state.mount[:3, :3] @ np.array(shift_C)
                part = case.io.pose() @ case.state.mount
                part[:3, 3] += optical_axis * 0.619
                origin = case.io.pose().copy()
                tracker = DepthPosition()

                def tick(index, fraction=0.0, key=None, missing=False):
                    case.io.sleep(0.05)
                    camera = case.io.pose()
                    camera[:3, 3] -= case.io.velocity * 0.02
                    camera = camera @ case.state.mount
                    actual = part.copy()
                    actual[:3, 3] += motion_B * fraction
                    actual = inverse(camera) @ actual
                    raw = actual.copy()
                    raw[:3, 3] *= 0.619 / raw[2, 3]
                    pose = raw @ inverse(CENTER)
                    depth = np.full((480, 640), 0 if missing else actual[2, 3] - 0.019)
                    position = tracker.observe(depth, K, pose, BOUNDS, np.eye(4))
                    if position['valid']:
                        position['quality'] = depth_support(depth, K, position['T_C_O'], BOUNDS, np.eye(4))
                    pkt = demo_cases.packet(index, case.io.now - 0.02, pose=pose)
                    pkt.update(position=position, K=K.tolist(),
                               quality=depth_support(depth, K, pose, BOUNDS, np.eye(4)))
                    case.session.tick(pkt, key)

                tick(1)
                tick(2, key='t')
                tick(3, key='g')
                for i in range(4, 84):
                    tick(i, min(1.0, (i - 4) / 25.0))
                self.assertTrue(case.state.active)
                delta = case.io.pose()[:3, 3] - origin[:3, 3]
                np.testing.assert_allclose(delta, motion_B, atol=0.001)
                self.assertEqual(case.state.observation['depth_source'], 'RGBD')

                # Missing depth gracefully falls back to POSE instead of killing follow
                tick(84, 1.0, missing=True)
                self.assertTrue(case.state.active)
                self.assertEqual(case.state.observation['depth_source'], 'POSE')


if __name__ == '__main__':
    unittest.main()
