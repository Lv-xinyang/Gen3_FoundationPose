"""Check CAD surface depth against tilted plane intersections."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'gen3'), str(ROOT / 'upstream')]
from config import ControlConfig, FollowConfig, RobotTwistLimits, resolve_control_limits
from follow_controller import FollowController
from geometry_control import invert_se3, pose_error
from pose_output import PosePublisher
from surface_depth import SurfaceDepthPosition
import test_follow_demo as demo_cases

K = np.array([[650., 0, 320], [0, 650, 240], [0, 0, 1.]])
BOUNDS = [[0, 0, 0], [0.18, 0.14, 0.038]]
CENTER = np.eye(4)
CENTER[:3, 3] = [0.09, 0.07, 0.019]
TOP = np.array([[[0, 0, 0], [0.18, 0, 0], [0.18, 0.14, 0]],
                [[0, 0, 0], [0.18, 0.14, 0], [0, 0.14, 0]]])


def plane_depth(pose):
    y, x = np.indices((480, 640))
    rays = np.stack(((x - 320) / 650, (y - 240) / 650, np.ones_like(x)), axis=-1)
    normal = pose[:3, 2]
    return (normal @ pose[:3, 3]) / (rays @ normal)


class SurfaceDepthTests(unittest.TestCase):
    def pose(self, angles):
        center = np.eye(4)
        center[:3, :3] = Rotation.from_euler('xyz', angles, degrees=True).as_matrix()
        center[:3, 3] = [0, 0, 0.60]
        return center @ invert_se3(CENTER)

    def test_tilting_surface_has_no_frozen_center_offset_or_angle_cutoff(self):
        tracker = SurfaceDepthPosition(TOP)
        for angles in ([0, 0, 0], [20, -15, 10], [-25, 20, -10], [35, 0, 0]):
            with self.subTest(angles=angles):
                pose = self.pose(angles)
                result = tracker.observe(plane_depth(pose), K, pose, BOUNDS, np.eye(4))
                self.assertTrue(result['valid'], result)
                np.testing.assert_allclose(result['center_C_m'], [0, 0, 0.6], atol=1e-10)
                np.testing.assert_allclose(result['T_C_O'], pose, atol=1e-10)

    def test_recovers_depth_when_pose_z_is_stale_during_tilt(self):
        tracker = SurfaceDepthPosition(TOP)
        raw = self.pose([20, -15, 10])
        actual = raw.copy()
        actual[2, 3] -= 0.03
        result = tracker.observe(plane_depth(actual), K, raw, BOUNDS, np.eye(4))
        self.assertTrue(result['valid'], result)
        np.testing.assert_allclose(result['T_C_O'], actual, atol=0.0002)

    def test_rejects_missing_depth_majority_mixed_residuals_and_wrong_surface(self):
        tracker = SurfaceDepthPosition(TOP)
        pose = self.pose([20, -15, 10])
        depth = plane_depth(pose)
        mixed = depth.copy()
        mixed[:, :320] -= 0.035
        for values in (np.zeros_like(depth), depth + 0.15, mixed):
            self.assertFalse(tracker.observe(values, K, pose, BOUNDS, np.eye(4))['valid'])

    def test_surface_assisted_pose_follow_and_graceful_fallback(self):
        case = demo_cases.FollowDemoTests()
        case.setUp()
        cfg = FollowConfig(
            control=ControlConfig(follow_mode='pose', filter_min_cutoff_pos_hz=None, filter_min_cutoff_rot_hz=None),
            observation=demo_cases.ObservationConfig(camera_latency_s=0.0),
        )
        limits, _ = resolve_control_limits(cfg.control, RobotTwistLimits(0.5, 60.0))
        case.state = FollowController(np.eye(4), 9_000_000_000, cfg, limits,
                                 bounds_m=BOUNDS, center_m=CENTER[:3, 3], tool_transform=case.tool)
        case.session.state = case.state
        part_origin = case.part.copy()
        with tempfile.TemporaryDirectory() as folder:
            publisher = PosePublisher(folder, BOUNDS, mesh_triangles=TOP)
            for index in range(120):
                fraction = np.clip((index - 5) / 50.0, 0, 1)
                case.io.sleep(0.05)
                part = part_origin.copy()
                part[:3, 3] += [0.02 * fraction, -0.01 * fraction, -0.025 * fraction]
                part[:3, :3] = (Rotation.from_euler('xyz', [8 * fraction, 10 * fraction, 6 * fraction], degrees=True).as_matrix()
                                @ part_origin[:3, :3])
                camera = case.io.pose()
                camera[:3, 3] -= case.io.velocity * 0.02
                camera[:3, :3] = Rotation.from_rotvec(-case.io.angular * 0.02).as_matrix() @ camera[:3, :3]
                actual = invert_se3(camera) @ part @ invert_se3(CENTER)
                raw_center = actual @ CENTER
                raw_center[:3, 3] *= (raw_center[2, 3] + 0.015 * fraction) / raw_center[2, 3]
                raw = raw_center @ invert_se3(CENTER)
                publisher.publish((str(index), np.zeros((480, 640, 3)), plane_depth(actual), K, None), raw, 'track')
                saved = json.loads(publisher.path.read_text())
                pkt = demo_cases.packet(index + 1, case.io.now - 0.02)
                for name in ('T_C_O', 'surface_position', 'quality', 'K'):
                    pkt[name] = saved[name]
                key = 't' if index == 1 else 'g' if index == 2 else None
                case.session.tick(pkt, key)
                if index >= 2:
                    self.assertTrue(case.state.active, case.state.reason)
        dp, dr = pose_error(invert_se3(part) @ case.io.pose(), case.state.offset)
        self.assertLess(np.linalg.norm(dp), 0.003)
        self.assertLess(np.rad2deg(np.linalg.norm(dr)), 1.0)
        self.assertEqual(case.state.observation['depth_source'], 'CAD_RGBD')


if __name__ == '__main__':
    unittest.main()
