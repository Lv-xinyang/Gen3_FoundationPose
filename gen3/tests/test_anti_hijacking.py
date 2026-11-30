"""Tests for 3-layer anti-hijacking (boundary contrast, RGB appearance, CAD audit, SAM2 2D-IoU gate)."""
from pathlib import Path
import sys
import unittest

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'gen3'), str(ROOT / 'upstream')]

from mask_tracker import MaskTrackResult, MaskTracker, compute_mask_iou, create_mask_tracker
from object_detector import RGBDAppearanceDetector, create_detector
from relocalizer import TrackingStateMachine
from tracking_monitor import TrackingMonitor
import test_relocalization as reloc_cases


class MockSAM2MaskTracker(MaskTracker):
    """Deterministic stand-in for SAM2 streaming 2D mask tracker."""

    backend_name = 'mock_sam2'

    def __init__(self):
        self._init = False
        self.init_calls = 0
        self.update_calls = 0
        self.next_result = MaskTrackResult(None, False, 0.0, 0, self.backend_name)

    @property
    def is_initialized(self):
        return self._init

    def reset(self):
        self._init = False

    def initialize(self, rgb, mask, depth=None):
        self._init = True
        self.init_calls += 1

    def update(self, rgb, depth=None, *, hint_mask=None):
        self.update_calls += 1
        return self.next_result


class Layer1AntiHijackMonitorTests(unittest.TestCase):
    def test_flat_surface_hijack_rejected_while_38mm_part_on_desk_passes(self):
        monitor = TrackingMonitor(reloc_cases.TOP_TRIS, reloc_cases.BOUNDS)
        rgb, depth, mask, pose = reloc_cases.render_box_scene([0.0, 0.0, 0.569])
        z_front = float(pose[2, 3])  # 0.550 m

        # Case 1: Box glued onto a continuous flat white wall/desk at identical depth (0.550 m everywhere)
        flat_rgb = np.full_like(rgb, [238, 240, 242])
        flat_depth = np.full_like(depth, z_front)
        res_flat = monitor.assess(pose, flat_depth, reloc_cases.K, rgb=flat_rgb)
        self.assertFalse(res_flat['passed'])
        self.assertEqual(res_flat['reason'], 'FLAT_SURFACE_HIJACK')
        self.assertLess(res_flat['boundary_depth_contrast'], 0.05)

        # Case 2: Real 38 mm thick CAD block resting ON TOP of a flat desk (desk = z_front + 0.038 m)
        desk_depth = np.full_like(depth, z_front + 0.038)
        desk_depth[mask] = z_front
        res_on_desk = monitor.assess(pose, desk_depth, reloc_cases.K, rgb=rgb)
        self.assertTrue(res_on_desk['passed'], res_on_desk)
        self.assertGreater(res_on_desk['boundary_depth_contrast'], 0.85)

    def test_appearance_mismatch_catches_colored_distractor_while_tolerating_partial_hand_occlusion(self):
        monitor = TrackingMonitor(reloc_cases.TOP_TRIS, reloc_cases.BOUNDS)
        rgb, depth, mask, pose = reloc_cases.render_box_scene([0.0, 0.0, 0.58])
        monitor.update_appearance(rgb, depth, mask)

        # Case 1: Box drifts onto a brown/skin 3D block of identical size & depth -> depth + boundary pass, RGB fails!
        rgb_brown = rgb.copy()
        rgb_brown[mask] = [180, 120, 85]
        res_hijack = monitor.assess(pose, depth, reloc_cases.K, rgb=rgb_brown)
        self.assertFalse(res_hijack['passed'])
        self.assertEqual(res_hijack['reason'], 'APPEARANCE_MISMATCH')
        self.assertLess(res_hijack['appearance_inlier_fraction'], 0.15)

        # Case 2: Foreground skin hand occludes left 45% of the REAL white CAD block (closer depth 0.30 m)
        ys, xs = np.where(mask)
        x_mid = int((xs.min() + xs.max()) * 0.45)
        rgb_occ = rgb.copy()
        depth_occ = depth.copy()
        rgb_occ[:, :x_mid] = [215, 160, 130]
        depth_occ[:, :x_mid] = 0.30
        res_occ = monitor.assess(pose, depth_occ, reloc_cases.K, rgb=rgb_occ)
        self.assertTrue(res_occ['passed'], res_occ)
        self.assertTrue(res_occ['partially_occluded'])
        self.assertGreater(res_occ['appearance_inlier_fraction'], 0.80)


class Layer2IdentityAuditTests(unittest.TestCase):
    def test_periodic_cad_identity_audit_breaks_same_color_3d_distractor_hijack(self):
        now = [50.0]
        tris = reloc_cases.load_binary_stl_triangles(ROOT / 'SR300_step_target_M4.stl', scale=0.001)
        monitor = TrackingMonitor(reloc_cases.TOP_TRIS, reloc_cases.BOUNDS)
        detector = create_detector(
            'cad', reloc_cases.DIAMETER,
            mesh_triangles=tris, mesh_color=(240, 240, 240), descriptor='shape',
        )
        est = reloc_cases.FakeEstimator()
        mgr = TrackingStateMachine(
            est, monitor, detector,
            identity_audit_interval=2,
            min_audit_template_score=0.50,
            audit_fail_frames=2,
            clock=lambda: now[0],
        )

        # Initialize on real CAD block
        rgb0, depth0, mask0, pose0 = reloc_cases.render_box_scene([0.0, 0.0, 0.58])
        est.next_register_pose = pose0
        mgr.initialize(rgb0, depth0, reloc_cases.K, mask0)

        # Force template bank to report weak identity score (simulating white mug / wrong shape hijack)
        detector.template_bank.score_candidate = lambda _rgb, _mask, **kw: 0.12
        est.next_track_pose = pose0
        for _ in range(4):
            now[0] += 0.05
            res = mgr.step(rgb0, depth0, reloc_cases.K)
            if res.state == 'LOST':
                break
        self.assertEqual(res.state, 'LOST')
        self.assertEqual(res.reason, 'IDENTITY_AUDIT_FAILED')
        # Hijacked 3D spot must be recorded in rejection cache so relocalizer skips it!
        self.assertTrue(mgr._is_rejected_spot(mgr._pose_center_cam(pose0), now[0]))


class Layer3SAM2IoUGateTests(unittest.TestCase):
    def test_sam2_occlusion_pre_gate_freezes_track_one_preventing_drift_onto_hand(self):
        now = [60.0]
        monitor = TrackingMonitor(reloc_cases.TOP_TRIS, reloc_cases.BOUNDS)
        detector = RGBDAppearanceDetector(reloc_cases.DIAMETER)
        sam2 = MockSAM2MaskTracker()
        est = reloc_cases.FakeEstimator()
        mgr = TrackingStateMachine(
            est, monitor, detector,
            mask_tracker=sam2,
            lost_consecutive_frames=3,
            clock=lambda: now[0],
        )

        rgb, depth, mask, pose0 = reloc_cases.render_box_scene([0.0, 0.0, 0.58])
        est.next_register_pose = pose0
        mgr.initialize(rgb, depth, reloc_cases.K, mask)
        self.assertEqual(sam2.init_calls, 1)

        # SAM2 reports object occluded / absent -> track_one must NOT run at all!
        sam2.next_result = MaskTrackResult(None, False, 0.0, 0, 'mock_sam2')
        tracks_before = est.track_calls
        for i in range(3):
            now[0] += 0.05
            res = mgr.step(rgb, depth, reloc_cases.K)
        self.assertEqual(est.track_calls, tracks_before, 'track_one must stay frozen while SAM2 reports occluded')
        self.assertEqual(res.state, 'LOST')
        self.assertEqual(res.reason, 'MASK_TRACKER_ABSENT')

    def test_sam2_2d_iou_hijack_break_and_instant_memory_recovery_at_new_position(self):
        now = [70.0]
        monitor = TrackingMonitor(reloc_cases.TOP_TRIS, reloc_cases.BOUNDS)
        sam2 = MockSAM2MaskTracker()
        est = reloc_cases.FakeEstimator()
        # Even with detector=None, SAM2 memory alone breaks hijack and re-locks at new location!
        mgr = TrackingStateMachine(
            est, monitor, detector=None,
            mask_tracker=sam2,
            mask_iou_threshold=0.35,
            mask_hijack_frames=2,
            confirm_frames=2,
            clock=lambda: now[0],
        )

        # Initialize on object at left (-0.11, 0.0, 0.56)
        rgb_l, depth_l, mask_l, pose_l = reloc_cases.render_box_scene([-0.11, 0.0, 0.56])
        est.next_register_pose = pose_l
        mgr.initialize(rgb_l, depth_l, reloc_cases.K, mask_l)

        # Scene now has a white distractor on the left AND the REAL object on the right (+0.11, 0.0, 0.54)!
        rgb_r, depth_r, mask_r, pose_r = reloc_cases.render_box_scene([0.11, 0.0, 0.54])
        rgb_both = rgb_r.copy()
        depth_both = depth_r.copy()
        rgb_both[mask_l] = rgb_l[mask_l]
        depth_both[mask_l] = depth_l[mask_l]

        # FoundationPose track_one stays hijacked on the left distractor while SAM2 tracks real object on the right!
        est.next_track_pose = pose_l
        sam2.next_result = MaskTrackResult(mask_r, True, 0.94, int(mask_r.sum()), 'mock_sam2')

        # Frame 1: IoU = 0.0 < 0.15 -> instant hijack break!
        now[0] += 0.05
        res_break = mgr.step(rgb_both, depth_both, reloc_cases.K)
        self.assertEqual(res_break.state, 'LOST')
        self.assertEqual(res_break.reason, 'MASK_IOU_HIJACK')
        self.assertEqual(res_break.health['mask_tracker_iou'], 0.0)

        # Frame 2: Instant recovery directly onto SAM2's live mask on the right!
        est.next_register_pose = None
        est.next_track_pose = None
        now[0] += 0.05
        res_conf = mgr.step(rgb_both, depth_both, reloc_cases.K)
        self.assertEqual(res_conf.state, 'CONFIRMING')
        self.assertEqual(res_conf.candidates[0].source, 'sam2_memory')

        # Frame 3: Confirmation completes -> TRACKING at new right-side location & SAM2 re-anchored!
        now[0] += 0.05
        res_rec = mgr.step(rgb_both, depth_both, reloc_cases.K)
        self.assertEqual(res_rec.state, 'TRACKING')
        self.assertEqual(res_rec.reason, 'RECOVERED')
        self.assertTrue(res_rec.relocalized)
        self.assertGreater(float(res_rec.pose[0, 3]), 0.0)
        self.assertEqual(sam2.init_calls, 2)

    def test_mask_iou_and_factory_helpers(self):
        a = np.zeros((20, 20), dtype=bool); a[2:12, 2:12] = True
        b = np.zeros((20, 20), dtype=bool); b[7:17, 2:12] = True
        self.assertAlmostEqual(compute_mask_iou(a, a), 1.0)
        self.assertAlmostEqual(compute_mask_iou(a, b), 50.0 / 150.0)
        self.assertIsNone(create_mask_tracker('none'))
        with self.assertRaises(ValueError):
            create_mask_tracker('invalid')


if __name__ == '__main__':
    unittest.main()
