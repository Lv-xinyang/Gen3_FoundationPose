"""Tests for zero-training CAD template matching, SAM+CAD detector, and unified cold-start."""
from pathlib import Path
import struct
import sys
import unittest

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'gen3'), str(ROOT / 'upstream')]

from cad_templates import CADTemplateBank, GeometricShapeEmbedder, create_embedder, fibonacci_sphere_poses
from object_detector import (
    CADTemplateDetector,
    DetectionCandidate,
    RGBDForegroundProposer,
    create_detector,
)
from relocalizer import TrackingStateMachine
from tracking_monitor import TrackingMonitor
import test_relocalization as reloc_cases


def _load_real_stl_triangles():
    return reloc_cases.load_binary_stl_triangles(ROOT / 'SR300_step_target_M4.stl', scale=0.001)


class CADTemplateBankTests(unittest.TestCase):
    def test_fibonacci_poses_and_real_stl_template_bank_prefers_cad_over_hand(self):
        poses = fibonacci_sphere_poses(n_views=18, distance_m=0.5)
        self.assertEqual(poses.shape, (18, 4, 4))
        for p in poses:
            self.assertAlmostEqual(float(np.linalg.det(p[:3, :3])), 1.0, places=4)
            # Object origin should sit at +distance_m along camera +Z
            self.assertAlmostEqual(float(p[2, 3]), 0.5, places=3)

        tris = _load_real_stl_triangles()
        bank = CADTemplateBank.from_cad(
            triangles=tris,
            diameter_m=reloc_cases.DIAMETER,
            mesh_color=(240, 240, 240),
            descriptor='shape',
            n_views=24,
            img_size=128,
        )
        self.assertEqual(bank.embeddings.shape[0], 24)
        norms = np.linalg.norm(bank.embeddings, axis=1)
        np.testing.assert_allclose(norms, 1.0, atol=1e-4)

        # Render synthetic scene with white CAD rectangular block + round skin-colored hand
        rgb, depth, cad_mask, _ = reloc_cases.render_box_scene(
            [0.10, -0.05, 0.52], add_white_wall=True, add_hand=True, present=True
        )
        hand_u8 = np.zeros(cad_mask.shape, dtype=np.uint8)
        cv2.circle(hand_u8, (140, 320), 48, 1, -1)
        hand_mask = hand_u8 > 0

        scores = bank.score_candidates(rgb, [cad_mask, hand_mask], top_k=5)
        self.assertGreater(float(scores[0]), float(scores[1]) + 0.15,
                           f'Expected CAD block ({scores[0]:.3f}) to clearly outscore round hand ({scores[1]:.3f})')

    def test_create_embedder_auto_works_offline_without_network(self):
        emb = create_embedder('auto')
        self.assertTrue(hasattr(emb, 'embed_batch'))
        self.assertIsInstance(create_embedder('shape'), GeometricShapeEmbedder)


class CADDetectorAndSAMPipelineTests(unittest.TestCase):
    def test_zero_shot_cad_detector_locates_target_at_arbitrary_corner_without_manual_init(self):
        tris = _load_real_stl_triangles()
        detector = create_detector(
            'cad',
            reloc_cases.DIAMETER,
            mesh_triangles=tris,
            mesh_color=(240, 240, 240),
            descriptor='shape',
        )
        self.assertIsInstance(detector, CADTemplateDetector)
        self.assertFalse(detector.needs_initial_mask)

        # True cold start: update_appearance() has NEVER been called!
        rgb, depth, mask_gt, _ = reloc_cases.render_box_scene(
            [-0.12, -0.07, 0.50], add_white_wall=True, add_hand=True, present=True
        )
        cands = detector.detect(rgb, depth, reloc_cases.K, max_candidates=4)
        self.assertTrue(cands, 'Expected zero-shot CAD detector to propose the CAD block')
        best = cands[0]
        self.assertIsNotNone(best.template_score)
        overlap = np.count_nonzero(best.mask & mask_gt) / max(1, np.count_nonzero(mask_gt))
        self.assertGreater(overlap, 0.80, f'Expected top candidate to match CAD block, got overlap={overlap:.2f}')

    def test_sam_proposer_cad_template_pipeline_ranks_cad_mask_first(self):
        """Simulate FastSAM/SAM2 returning multiple class-agnostic masks and verify CAD ranking."""
        tris = _load_real_stl_triangles()
        bank = CADTemplateBank.from_cad(
            triangles=tris,
            diameter_m=reloc_cases.DIAMETER,
            mesh_color=(240, 240, 240),
            descriptor='shape',
            n_views=24,
            img_size=128,
        )
        rgb, depth, cad_mask, _ = reloc_cases.render_box_scene(
            [0.11, 0.05, 0.54], add_white_wall=True, add_hand=True, present=True
        )
        hand_u8 = np.zeros(cad_mask.shape, dtype=np.uint8)
        cv2.circle(hand_u8, (140, 320), 48, 1, -1)
        hand_mask = hand_u8 > 0

        class MockSAMProposer:
            source_name = 'sam'

            def propose(self, _rgb, _depth, _k, *, max_proposals=16):
                # Deliberately put hand first with higher raw proposal score; CAD template must re-rank!
                return [
                    DetectionCandidate(
                        mask=hand_mask, bbox_xyxy=(92, 272, 188, 368), score=0.95,
                        center_3d_m=np.array([-0.16, 0.07, 0.58]), median_depth_m=0.58,
                        metric_diag_m=0.14, source='sam',
                    ),
                    DetectionCandidate(
                        mask=cad_mask, bbox_xyxy=(350, 210, 560, 380), score=0.80,
                        center_3d_m=np.array([0.11, 0.05, 0.52]), median_depth_m=0.52,
                        metric_diag_m=0.22, source='sam',
                    ),
                ]

        detector = CADTemplateDetector(MockSAMProposer(), bank, reloc_cases.DIAMETER)
        cands = detector.detect(rgb, depth, reloc_cases.K, max_candidates=2)
        self.assertGreaterEqual(len(cands), 1)
        self.assertEqual(cands[0].source, 'sam+cad')
        overlap = np.count_nonzero(cands[0].mask & cad_mask) / max(1, np.count_nonzero(cad_mask))
        self.assertGreater(overlap, 0.95)


class UnifiedColdStartStateMachineTests(unittest.TestCase):
    def test_zero_shot_cold_start_then_lost_then_arbitrary_corner_recovery(self):
        """Full lifecycle WITHOUT ever calling mgr.initialize() manually."""
        now = [100.0]
        tris = _load_real_stl_triangles()
        monitor = TrackingMonitor(reloc_cases.TOP_TRIS, reloc_cases.BOUNDS)
        detector = create_detector(
            'cad',
            reloc_cases.DIAMETER,
            mesh_triangles=tris,
            mesh_color=(240, 240, 240),
            descriptor='shape',
        )
        est = reloc_cases.FakeEstimator()
        # Any non-CAD candidate on the left (e.g. skin hand at x < -0.08) fails CAD registration
        est.fail_register_predicate = lambda c: float(c[0]) < -0.14
        mgr = TrackingStateMachine(
            est, monitor, detector,
            lost_consecutive_frames=3,
            confirm_frames=2,
            reloc_cooldown_s=0.1,
            clock=lambda: now[0],
        )

        # 1. Cold start on empty scene (object not placed yet) -> safely stays SEARCHING/LOST
        self.assertFalse(mgr.has_locked)
        rgb_empty, depth_empty, _, _ = reloc_cases.render_box_scene([0.0, 0.0, 0.55], present=False)
        r_empty = mgr.step(rgb_empty, depth_empty, reloc_cases.K)
        self.assertEqual(r_empty.state, 'LOST')
        self.assertEqual(r_empty.reason, 'NO_CANDIDATE')
        self.assertFalse(mgr.has_locked)

        # 2. Only a hand is in view -> rejected by CAD geometry verification, does NOT lock!
        rgb_hand, depth_hand, _, _ = reloc_cases.render_box_scene(
            [0.0, 0.0, 0.55], add_hand=True, present=False
        )
        now[0] += 0.2
        r_hand = mgr.step(rgb_hand, depth_hand, reloc_cases.K)
        self.assertEqual(r_hand.state, 'LOST')
        self.assertFalse(mgr.has_locked)

        # 3. CAD object enters at arbitrary top-right position while hand remains on left
        rgb_in, depth_in, _, _ = reloc_cases.render_box_scene(
            [0.12, -0.06, 0.52], add_white_wall=True, add_hand=True, present=True
        )
        now[0] += 0.2
        r_conf = mgr.step(rgb_in, depth_in, reloc_cases.K)
        self.assertEqual(r_conf.state, 'CONFIRMING')
        self.assertEqual(r_conf.reloc_method, 'global')
        self.assertFalse(mgr.has_locked)

        # 4. Next frame confirms -> cold start succeeds automatically & adapts appearance!
        now[0] += 0.05
        r_init = mgr.step(rgb_in, depth_in, reloc_cases.K)
        self.assertEqual(r_init.state, 'TRACKING')
        self.assertEqual(r_init.reason, 'INITIALIZED')
        self.assertTrue(r_init.relocalized)
        self.assertTrue(mgr.has_locked)
        self.assertIsNotNone(detector._appearance.lab_median)

        # 5. Object leaves view -> enters LOST
        for _ in range(3):
            now[0] += 0.05
            r_lost = mgr.step(rgb_empty, depth_empty, reloc_cases.K)
        self.assertEqual(r_lost.state, 'LOST')

        # 6. Object re-enters at opposite bottom-left corner -> recovers with reason='RECOVERED'
        est.fail_register_predicate = None
        rgb_back, depth_back, _, _ = reloc_cases.render_box_scene(
            [-0.10, 0.06, 0.50], add_white_wall=True, present=True
        )
        now[0] += 0.2
        r_conf2 = mgr.step(rgb_back, depth_back, reloc_cases.K)
        self.assertEqual(r_conf2.state, 'CONFIRMING')
        now[0] += 0.05
        r_rec = mgr.step(rgb_back, depth_back, reloc_cases.K)
        self.assertEqual(r_rec.state, 'TRACKING')
        self.assertEqual(r_rec.reason, 'RECOVERED')
        self.assertTrue(r_rec.relocalized)


if __name__ == '__main__':
    unittest.main()
