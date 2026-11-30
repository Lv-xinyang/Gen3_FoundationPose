"""Tests for tracking health monitoring, RGB-D auto-detection, relocalization, and control auto-resume."""
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'gen3'), str(ROOT / 'upstream')]

from config import ControlConfig, FollowConfig, RobotTwistLimits, resolve_control_limits
from follow_controller import FollowController
from geometry_control import invert_se3
from object_detector import RGBDAppearanceDetector, create_detector
from pose_output import PosePublisher
from relocalizer import TrackingStateMachine
from tracking_monitor import TrackingMonitor
import test_follow_demo as demo_cases

K = np.array([[650.0, 0.0, 320.0], [0.0, 650.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
BOUNDS = np.array([[0.0, 0.0, 0.0], [0.18, 0.14, 0.038]], dtype=np.float64)
CENTER = np.array([0.09, 0.07, 0.019], dtype=np.float64)
DIAMETER = float(np.linalg.norm(BOUNDS[1] - BOUNDS[0]))
TOP_TRIS = np.array([
    [[0.0, 0.0, 0.0], [0.18, 0.0, 0.0], [0.18, 0.14, 0.0]],
    [[0.0, 0.0, 0.0], [0.18, 0.14, 0.0], [0.0, 0.14, 0.0]],
], dtype=np.float64)


def load_binary_stl_triangles(path, scale=0.001):
    raw = Path(path).read_bytes()
    n = struct.unpack('<I', raw[80:84])[0]
    dtype = np.dtype([
        ('normal', '<f4', (3,)),
        ('v0', '<f4', (3,)),
        ('v1', '<f4', (3,)),
        ('v2', '<f4', (3,)),
        ('attr', '<u2'),
    ])
    tris = np.frombuffer(raw, dtype=dtype, offset=84, count=n)
    return np.stack((tris['v0'], tris['v1'], tris['v2']), axis=1).astype(np.float64) * scale


def render_box_scene(center_xyz, *, bg_depth=1.4, add_white_wall=False, add_hand=False, present=True):
    """Synthesize a 640x480 RGB-D scene with a white 3D-printed block + clutter."""
    h, w = 480, 640
    rgb = np.full((h, w, 3), [70, 55, 40], dtype=np.uint8)  # dark brown desk
    depth = np.full((h, w), bg_depth, dtype=np.float32)

    if add_white_wall:
        # White wall behind the object at a much larger depth (1.35 m)
        rgb[:320, :] = [235, 235, 235]
        depth[:320, :] = 1.35

    if add_hand:
        # Skin-colored hand blob at similar foreground depth (0.58 m)
        cv2.circle(rgb, (140, 320), 48, (215, 160, 130), -1)
        cv2.circle(depth, (140, 320), 48, 0.58, -1)

    mask = np.zeros((h, w), dtype=bool)
    pose = np.eye(4, dtype=np.float64)
    pose[:3, 3] = np.asarray(center_xyz) - CENTER

    if present:
        z_front = float(pose[2, 3])
        x0_m, x1_m = pose[0, 3], pose[0, 3] + 0.18
        y0_m, y1_m = pose[1, 3], pose[1, 3] + 0.14
        u0 = max(0, int(round(x0_m * K[0, 0] / z_front + K[0, 2])))
        u1 = min(w, int(round(x1_m * K[0, 0] / z_front + K[0, 2])))
        v0 = max(0, int(round(y0_m * K[1, 1] / z_front + K[1, 2])))
        v1 = min(h, int(round(y1_m * K[1, 1] / z_front + K[1, 2])))
        if u1 > u0 and v1 > v0:
            rgb[v0:v1, u0:u1] = [238, 240, 242]
            depth[v0:v1, u0:u1] = z_front
            mask[v0:v1, u0:u1] = True

    return rgb, depth, mask, pose


class FakeEstimator:
    """Deterministic stand-in for FoundationPose to test relocalization logic offline."""

    def __init__(self):
        self.diameter = DIAMETER
        self.pose_last = None
        self.track_calls = 0
        self.register_calls = 0
        self.next_track_pose = None
        self.next_register_pose = None
        self.fail_register_predicate = None
        self.corrupt_pose_last_on_miss = False
        self._tf_to_centered = np.eye(4, dtype=np.float64)
        self._tf_to_centered[:3, 3] = -np.array([CENTER[0], CENTER[1], 0.0])

    def register(self, K, rgb, depth, ob_mask, iteration=5):
        self.register_calls += 1
        if self.next_register_pose is not None:
            pose = self.next_register_pose.copy()
            centered = pose @ np.linalg.inv(self._tf_to_centered)
        else:
            ys, xs = np.where(ob_mask > 0)
            valid = (ob_mask > 0) & (depth > 0.05)
            z = float(np.median(depth[valid]))
            uc, vc = (xs.min() + xs.max()) / 2.0, (ys.min() + ys.max()) / 2.0
            center = (np.linalg.inv(K) @ np.array([uc, vc, 1.0])) * z
            if self.fail_register_predicate is not None and self.fail_register_predicate(center):
                # Return a wrong-depth pose that fails CAD surface verification
                bad = np.eye(4, dtype=np.float64)
                bad[:3, 3] = np.array([0.0, 0.0, 3.0])
                return bad
            centered = np.eye(4, dtype=np.float64)
            centered[:3, 3] = center
            pose = centered @ self._tf_to_centered
        self.pose_last = centered.copy()
        return pose

    def track_one(self, K, rgb, depth, iteration=2):
        self.track_calls += 1
        if self.next_track_pose is not None:
            return self.next_track_pose.copy()
        pose = self.pose_last @ self._tf_to_centered
        if self.corrupt_pose_last_on_miss:
            # Simulate diverged track_one corrupting pose_last rotation on a miss
            self.pose_last = self.pose_last.copy()
            self.pose_last[:3, :3] = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        return pose


class TrackingMonitorTests(unittest.TestCase):
    def test_real_stl_triangles_assess_passes_on_matching_depth_and_fails_on_mismatch(self):
        tris = load_binary_stl_triangles(ROOT / 'SR300_step_target_M4.stl', scale=0.001)
        monitor = TrackingMonitor(tris, BOUNDS, max_triangles=800)
        rgb, depth, _, pose = render_box_scene([0.0, 0.0, 0.55])
        ok = monitor.assess(pose, depth, K)
        self.assertTrue(ok['passed'], ok)
        self.assertGreater(ok['depth_inlier_fraction'], 0.8)

        # Object gone -> empty background at 1.4 m
        _, bg_only, _, _ = render_box_scene([0.0, 0.0, 0.55], present=False)
        bad_depth = monitor.assess(pose, bg_only, K)
        self.assertFalse(bad_depth['passed'])
        self.assertEqual(bad_depth['reason'], 'DEPTH_MISMATCH')

        # Missing depth (all zeros)
        bad_zero = monitor.assess(pose, np.zeros_like(depth), K)
        self.assertFalse(bad_zero['passed'])
        self.assertEqual(bad_zero['reason'], 'INSUFFICIENT_VALID_DEPTH')

        # Pose moved outside camera view
        off_pose = pose.copy()
        off_pose[0, 3] = 0.9
        bad_view = monitor.assess(off_pose, depth, K)
        self.assertFalse(bad_view['passed'])
        self.assertEqual(bad_view['reason'], 'OBJECT_OUT_OF_VIEW')


class DetectorTests(unittest.TestCase):
    def test_rgbd_appearance_detector_relocates_object_and_rejects_wall_and_hand(self):
        detector = RGBDAppearanceDetector(DIAMETER)
        rgb0, depth0, mask0, _ = render_box_scene([0.0, 0.0, 0.60])
        detector.update_appearance(rgb0, depth0, mask0)

        # Object re-enters at a new location with white wall behind and skin hand nearby
        rgb1, depth1, mask1, _ = render_box_scene(
            [0.12, -0.04, 0.52], add_white_wall=True, add_hand=True, present=True
        )
        cands = detector.detect(rgb1, depth1, K)
        self.assertTrue(cands, 'Expected detector to locate re-entered 3D-printed block')
        best = cands[0]
        overlap = np.count_nonzero(best.mask & mask1) / max(1, np.count_nonzero(mask1))
        self.assertGreater(overlap, 0.80)
        self.assertAlmostEqual(best.median_depth_m, 0.52 - CENTER[2], delta=0.02)

        # Object absent (only white wall + hand): should not propose the white block
        rgb2, depth2, _, _ = render_box_scene(
            [0.12, -0.04, 0.52], add_white_wall=True, add_hand=True, present=False
        )
        cands_empty = detector.detect(rgb2, depth2, K)
        # Note: with depth fallback enabled, a foreground hand of matching metric size
        # may be proposed as a depth_fallback candidate (and later rejected by CAD verification),
        # so verify no 'appearance' false positives are emitted here.
        self.assertEqual([c for c in cands_empty if c.source == 'appearance'], [])

    def test_rgbd_detector_handles_shadow_corner_and_depth_fallback(self):
        detector = RGBDAppearanceDetector(DIAMETER)
        rgb0, depth0, mask0, _ = render_box_scene([0.0, 0.0, 0.60])
        detector.update_appearance(rgb0, depth0, mask0)

        # 1. Object moved to an arbitrary corner under heavy shadow (darkened by ~90 in RGB)
        rgb_shadow, depth_shadow, mask_shadow, _ = render_box_scene([-0.14, -0.09, 0.52], present=True)
        rgb_shadow[mask_shadow] = [145, 148, 150]
        cands_shadow = detector.detect(rgb_shadow, depth_shadow, K)
        self.assertTrue(cands_shadow, 'Expected appearance match even under heavy shadow')
        self.assertEqual(cands_shadow[0].source, 'appearance')
        overlap = np.count_nonzero(cands_shadow[0].mask & mask_shadow) / max(1, np.count_nonzero(mask_shadow))
        self.assertGreater(overlap, 0.80)

        # 2. Extreme colored illumination defeats color matching -> pure-depth foreground fallback
        rgb_weird, depth_weird, mask_weird, _ = render_box_scene([0.13, 0.08, 0.50], present=True)
        rgb_weird[mask_weird] = [30, 115, 145]
        cands_fb = detector.detect(rgb_weird, depth_weird, K)
        self.assertTrue(cands_fb, 'Expected depth-only fallback when color changes drastically')
        self.assertEqual(cands_fb[0].source, 'depth_fallback')
        overlap_fb = np.count_nonzero(cands_fb[0].mask & mask_weird) / max(1, np.count_nonzero(mask_weird))
        self.assertGreater(overlap_fb, 0.80)

    def test_create_detector_modes(self):
        self.assertIsNone(create_detector('none', DIAMETER))
        self.assertIsInstance(create_detector('auto', DIAMETER), RGBDAppearanceDetector)
        with self.assertRaises(ValueError):
            create_detector('yolo', DIAMETER)


class RelocalizerStateMachineTests(unittest.TestCase):
    def test_full_lost_and_auto_recovery_lifecycle(self):
        now = [10.0]
        monitor = TrackingMonitor(TOP_TRIS, BOUNDS)
        detector = RGBDAppearanceDetector(DIAMETER)
        est = FakeEstimator()
        mgr = TrackingStateMachine(
            est, monitor, detector,
            lost_consecutive_frames=3,
            confirm_frames=2,
            reloc_cooldown_s=0.1,
            clock=lambda: now[0],
        )

        # 1. Initialize on object at center
        rgb0, depth0, mask0, pose0 = render_box_scene([0.0, 0.0, 0.58])
        est.next_register_pose = pose0
        init_res = mgr.initialize(rgb0, depth0, K, mask0)
        self.assertEqual(init_res.state, 'TRACKING')

        # 2. Normal tracking passes
        est.next_track_pose = pose0
        res = mgr.step(rgb0, depth0, K)
        self.assertEqual(res.state, 'TRACKING')

        # 3. Object leaves view -> after 3 consecutive bad frames, enters LOST and stops track_one
        rgb_gone, depth_gone, _, _ = render_box_scene([0.0, 0.0, 0.58], present=False)
        for _ in range(3):
            now[0] += 0.05
            res = mgr.step(rgb_gone, depth_gone, K)
        self.assertEqual(res.state, 'LOST')
        tracks_at_lost = est.track_calls

        # Stay LOST while scene is empty (must not call track_one)
        now[0] += 0.2
        res_empty = mgr.step(rgb_gone, depth_gone, K)
        self.assertEqual(res_empty.state, 'LOST')
        self.assertEqual(est.track_calls, tracks_at_lost)

        # 4. Object re-enters at a new position -> auto-detected -> CONFIRMING -> TRACKING!
        rgb_back, depth_back, _, pose_back = render_box_scene([-0.10, 0.05, 0.50], add_hand=True, present=True)
        est.next_register_pose = None  # compute from detected mask!
        now[0] += 0.2
        res_conf = mgr.step(rgb_back, depth_back, K)
        self.assertEqual(res_conf.state, 'CONFIRMING')
        self.assertEqual(res_conf.reloc_method, 'global')

        est.next_track_pose = res_conf.pose
        now[0] += 0.05
        res_rec = mgr.step(rgb_back, depth_back, K)
        self.assertEqual(res_rec.state, 'TRACKING')
        self.assertEqual(res_rec.reason, 'RECOVERED')
        self.assertTrue(res_rec.relocalized)
        self.assertIsNotNone(res_rec.pose)

    def test_spatial_rejection_cache_skips_distractor_and_finds_real_object(self):
        now = [20.0]
        monitor = TrackingMonitor(TOP_TRIS, BOUNDS)
        detector = RGBDAppearanceDetector(DIAMETER)
        est = FakeEstimator()
        mgr = TrackingStateMachine(
            est, monitor, detector,
            lost_consecutive_frames=2,
            confirm_frames=2,
            reloc_cooldown_s=0.1,
            reject_ttl_s=5.0,
            clock=lambda: now[0],
        )

        # Initialize on target, then force LOST
        rgb0, depth0, mask0, pose0 = render_box_scene([0.0, 0.0, 0.58])
        est.next_register_pose = pose0
        mgr.initialize(rgb0, depth0, K, mask0)
        mgr.force_lost()
        est.next_register_pose = None
        # Any candidate on the left side (x < 0) is a non-CAD white distractor
        est.fail_register_predicate = lambda c: float(c[0]) < 0.0

        # Frame 1: only distractor on the left -> tried once, fails CAD check, cached in rejection list
        rgb_dist, depth_dist, _, _ = render_box_scene([-0.12, 0.0, 0.54], present=True)
        now[0] += 0.2
        r1 = mgr.step(rgb_dist, depth_dist, K)
        self.assertEqual(r1.state, 'LOST')
        self.assertEqual(r1.reason, 'CANDIDATE_REJECTED')
        regs_after_first = est.register_calls

        # Frame 2 (within 5s TTL): distractor is skipped without burning GPU register()
        now[0] += 0.5
        r2 = mgr.step(rgb_dist, depth_dist, K)
        self.assertEqual(r2.state, 'LOST')
        self.assertEqual(r2.reason, 'ALL_CANDIDATES_RECENTLY_REJECTED')
        self.assertEqual(est.register_calls, regs_after_first)

        # Frame 3: real object enters on the far right while distractor remains on the left
        rgb_both, depth_both, mask_real, _ = render_box_scene([0.13, -0.05, 0.50], present=True)
        # Paste the distractor from rgb_dist into the left half of rgb_both
        rgb_both[:, :290] = rgb_dist[:, :290]
        depth_both[:, :290] = depth_dist[:, :290]
        now[0] += 0.2
        r3 = mgr.step(rgb_both, depth_both, K)
        self.assertEqual(r3.state, 'CONFIRMING')
        self.assertEqual(est.register_calls, regs_after_first + 1)  # skipped distractor, registered real object directly

    def test_confirming_motion_tolerant_recenter_recovers_moving_object(self):
        now = [30.0]
        monitor = TrackingMonitor(TOP_TRIS, BOUNDS)
        detector = RGBDAppearanceDetector(DIAMETER)
        est = FakeEstimator()
        mgr = TrackingStateMachine(
            est, monitor, detector,
            lost_consecutive_frames=2,
            confirm_frames=2,
            reloc_cooldown_s=0.1,
            clock=lambda: now[0],
        )

        rgb0, depth0, mask0, pose0 = render_box_scene([0.0, 0.0, 0.58])
        est.next_register_pose = pose0
        mgr.initialize(rgb0, depth0, K, mask0)
        mgr.force_lost()
        est.next_register_pose = None
        est.next_track_pose = None

        # Object enters at left -> register() locks there -> CONFIRMING
        rgb_a, depth_a, _, _ = render_box_scene([-0.10, 0.04, 0.52], present=True)
        now[0] += 0.2
        res_conf = mgr.step(rgb_a, depth_a, K)
        self.assertEqual(res_conf.state, 'CONFIRMING')

        # During register() latency, handheld object shifted 11 cm to the right!
        # Also simulate bad track_one corrupting pose_last rotation on the miss.
        est.corrupt_pose_last_on_miss = True
        rgb_b, depth_b, _, _ = render_box_scene([0.01, 0.04, 0.52], present=True)
        now[0] += 0.05
        res_rec = mgr.step(rgb_b, depth_b, K)
        self.assertEqual(res_rec.state, 'TRACKING')
        self.assertEqual(res_rec.reason, 'RECOVERED')
        self.assertTrue(res_rec.relocalized)
        # Rotation must stay clean identity (restored from _confirm_pose_centered, not corrupted)
        np.testing.assert_allclose(res_rec.pose[:3, :3], np.eye(3), atol=1e-5)

    def test_pose_publisher_reset_depth_offset(self):
        with tempfile.TemporaryDirectory() as folder:
            pub = PosePublisher(folder, BOUNDS)
            rgb, depth, _, pose = render_box_scene([0.0, 0.0, 0.58])
            pub.publish(('1', rgb, depth, K, None), pose, 'track')
            self.assertIsNotNone(pub.depth_position.offset)
            pub.reset_depth_offset()
            self.assertIsNone(pub.depth_position.offset)
            pub.publish(('2', rgb, depth, K, None), pose, 'reloc_global')
            self.assertIsNotNone(pub.depth_position.offset)


class ControlAutoResumeTests(unittest.TestCase):
    def test_pose_lost_stops_arm_and_auto_resumes_on_relocalization(self):
        case = demo_cases.FollowDemoTests()
        case.setUp()
        case.teach_enable()
        taught_offset = case.state.offset.copy()
        stops_before = case.io.stops

        with tempfile.TemporaryDirectory() as folder:
            pub = PosePublisher(folder, BOUNDS)
            rgb = np.zeros((480, 640, 3), dtype=np.uint8)
            depth = np.full((480, 640), 0.6, dtype=np.float32)

            # Publish lost packet while keeping the same pose_session
            case.io.sleep(0.05)
            lost_pkt = demo_cases.packet(99, case.io.now - 0.02)
            lost_pkt['status'] = 'lost'
            lost_pkt['stage'] = 'lost'
            lost_pkt['reason'] = 'OBJECT_OUT_OF_VIEW'
            case.session.tick(lost_pkt)

            self.assertFalse(case.state.active)
            self.assertTrue(case.session.waiting_relocalize)
            self.assertEqual(case.io.stops, stops_before + 1)
            np.testing.assert_array_equal(case.state.offset, taught_offset)

            # Vision recovers -> control automatically resumes following!
            case.tick()
            self.assertTrue(case.state.active)
            self.assertFalse(case.session.waiting_relocalize)

            # Verify PosePublisher.publish_lost preserves pose_session and increments sequence
            pub.publish(('1', rgb, depth, K, None), np.eye(4), 'track')
            p1 = json.loads(pub.path.read_text())
            pub.publish_lost(('2', rgb, depth, K, None), 'OBJECT_OUT_OF_VIEW')
            p2 = json.loads(pub.path.read_text())
            self.assertEqual(p2['status'], 'lost')
            self.assertEqual(p2['pose_session'], p1['pose_session'])
            self.assertGreater(p2['sequence'], p1['sequence'])

    def test_manual_pause_cancels_auto_resume_and_config_flag_disables_it(self):
        case = demo_cases.FollowDemoTests()
        case.setUp()
        case.teach_enable()
        case.io.sleep(0.05)
        lost_pkt = demo_cases.packet(99, case.io.now - 0.02)
        lost_pkt.update(status='lost', stage='lost', reason='DEPTH_MISMATCH')
        case.session.tick(lost_pkt)
        self.assertTrue(case.session.waiting_relocalize)

        # Pressing P cancels auto-resume
        case.tick('p')
        self.assertFalse(case.session.waiting_relocalize)
        case.tick()
        self.assertFalse(case.state.active)

        # With auto_resume_on_relocalize=False, lost never sets waiting_relocalize
        cfg = FollowConfig(control=ControlConfig(auto_resume_on_relocalize=False))
        limits, _ = resolve_control_limits(cfg.control, RobotTwistLimits(0.5, 60.0))
        case.state = FollowController(np.eye(4), 9_000_000_000, cfg, limits,
                                 bounds_m=demo_cases.BOUNDS, center_m=demo_cases.CENTER)
        case.session.state = case.state
        case.teach_enable()
        case.io.sleep(0.05)
        case.session.tick(lost_pkt)
        self.assertFalse(case.session.waiting_relocalize)


if __name__ == '__main__':
    unittest.main()
