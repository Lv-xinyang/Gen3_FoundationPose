"""Tracking state machine with anti-hijacking verification, SAM2 2D-IoU gating, and auto re-localization.

Lifecycle:
    SEARCHING/LOST --(SAM2 memory or full-frame detector + verified lock)--> CONFIRMING
    CONFIRMING     --(track_one holds for confirm_frames)------------------> TRACKING
    TRACKING       --(hijack / occlusion / lost)---------------------------> LOST

Three-layer anti-hijacking defense (stops FoundationPose drifting onto desks/hands/distractors):
1. Per-frame multi-cue `TrackingMonitor` (`assess(..., rgb=rgb)`):
   - CAD surface depth consistency + foreground occlusion detection
   - Silhouette outer-ring depth contrast (catches flat-surface desk/wall hijacking)
   - Unoccluded interior CIE Lab appearance match (catches hand/desk/clutter hijacking)
2. Low-frequency independent Identity Auditor (every `identity_audit_interval` frames):
   - Scores the projected CAD crop against `detector.template_bank` (DINOv2 / shape)
   - Immediately breaks slow-drift hijacks and caches the hijacked 3D spot to skip
3. Optional SAM2 continuous 2D-mask memory tracker (`mask_tracker`):
   - Pre-gates `track_one()` during occlusion so `pose_last` cannot slide onto occluders
   - Checks continuous `IoU(projected_cad_mask, sam2_mask)` to break hijacks immediately
   - Supplies live SAM2 memory masks as #1 priority candidate during `LOST` recovery
"""
from dataclasses import dataclass, field
import logging
import math
import time

import numpy as np
from scipy.spatial.transform import Rotation

from mask_tracker import compute_mask_iou
from object_detector import DetectionCandidate, _depth_center_and_diag
from tracking_monitor import project_cad_mask


def _local_rotation_offsets(angles_deg=(35.0, 75.0)):
    """Compact 13-rotation local neighborhood around identity."""
    offsets = [np.eye(3, dtype=np.float32)]
    for deg in angles_deg:
        rad = math.radians(deg)
        for axis in ('x', 'y', 'z'):
            for sign in (-1.0, 1.0):
                offsets.append(Rotation.from_euler(axis, sign * rad).as_matrix().astype(np.float32))
    return offsets


@dataclass
class TrackerStepResult:
    state: str                          # 'TRACKING', 'CONFIRMING', 'LOST'
    pose: np.ndarray | None
    reason: str
    health: dict | None = None
    degraded: bool = False
    reloc_method: str | None = None     # 'fast', 'global', 'manual', or None
    relocalized: bool = False           # True on the exact frame recovery completes
    candidates: list = field(default_factory=list)
    tracked_2d_mask: np.ndarray | None = None


class TrackingStateMachine:
    def __init__(
        self,
        estimator,
        monitor,
        detector=None,
        *,
        mask_tracker=None,
        est_iters=5,
        track_iters=2,
        reloc_iters=3,
        fast_reloc_iters=2,
        lost_consecutive_frames=4,
        confirm_frames=2,
        reloc_cooldown_s=0.25,
        reject_ttl_s=5.0,
        reject_radius_m=0.06,
        appearance_update_interval=15,
        max_track_pos_jump_m=0.15,
        max_track_rot_jump_deg=55.0,
        identity_audit_interval=8,
        min_audit_template_score=0.18,
        audit_fail_frames=2,
        mask_gate_interval=1,
        mask_iou_threshold=0.35,
        mask_hijack_frames=2,
        clock=time.monotonic,
    ):
        self.est = estimator
        self.monitor = monitor
        self.detector = detector
        self.mask_tracker = mask_tracker
        self.est_iters = int(est_iters)
        self.track_iters = int(track_iters)
        self.reloc_iters = int(reloc_iters)
        self.fast_reloc_iters = int(fast_reloc_iters)
        self.lost_consecutive_frames = max(1, int(lost_consecutive_frames))
        self.confirm_frames = max(1, int(confirm_frames))
        self.reloc_cooldown_s = float(reloc_cooldown_s)
        self.reject_ttl_s = float(reject_ttl_s)
        self.reject_radius_m = float(reject_radius_m)
        self.appearance_update_interval = max(1, int(appearance_update_interval))
        self.max_track_pos_jump_m = None if max_track_pos_jump_m is None else float(max_track_pos_jump_m)
        self.max_track_rot_jump_deg = None if max_track_rot_jump_deg is None else float(max_track_rot_jump_deg)
        self.identity_audit_interval = max(1, int(identity_audit_interval))
        self.min_audit_template_score = float(min_audit_template_score)
        self.audit_fail_frames = max(1, int(audit_fail_frames))
        self.mask_gate_interval = max(1, int(mask_gate_interval))
        self.mask_iou_threshold = float(mask_iou_threshold)
        self.mask_hijack_frames = max(1, int(mask_hijack_frames))
        self.clock = clock

        self.state = 'LOST'
        self.has_locked = False
        self.bad_count = 0
        self.good_count = 0
        self.confirm_count = 0
        self.last_good_pose = None
        self.last_good_pose_centered = None
        self._confirm_pose_centered = None
        self.last_reloc_attempt_s = -1e9
        self._rejected_spots = []  # list of (center_3d_m, timestamp_s)
        self._local_offsets = _local_rotation_offsets()
        self._track_tick = 0
        self._audit_fail_count = 0
        self._mask_hijack_count = 0
        self._was_degraded = False
        self._pending_sam2_mask = None

    def _capture_centered_pose(self):
        last = getattr(self.est, 'pose_last', None)
        if last is None:
            return None
        arr = last.detach().cpu().numpy() if hasattr(last, 'detach') else np.asarray(last)
        return np.array(arr, dtype=np.float32).reshape(4, 4)

    def _shift_pose_last_translation(self, new_center_3d_m, *, base_centered=None):
        """Re-center `est.pose_last` translation while keeping a clean 3D orientation."""
        last = getattr(self.est, 'pose_last', None)
        if last is None and base_centered is None:
            return False
        if hasattr(last, 'detach'):
            import torch
            arr = (
                np.array(base_centered, dtype=np.float32).reshape(4, 4)
                if base_centered is not None
                else last.detach().cpu().numpy().reshape(4, 4).copy()
            )
            arr[:3, 3] = np.asarray(new_center_3d_m, dtype=np.float32)
            self.est.pose_last = torch.as_tensor(arr, device=last.device, dtype=last.dtype).reshape(last.shape)
        else:
            arr = (
                np.array(base_centered, dtype=np.float64).reshape(4, 4)
                if base_centered is not None
                else np.asarray(last, dtype=np.float64).reshape(4, 4).copy()
            )
            arr[:3, 3] = np.asarray(new_center_3d_m, dtype=np.float64)
            self.est.pose_last = arr
        return True

    def _valid_pose_matrix(self, pose):
        pose = np.asarray(pose, dtype=np.float64)
        return (pose.shape == (4, 4) and np.isfinite(pose).all()
                and np.isclose(np.linalg.det(pose[:3, :3]), 1.0, atol=0.02))

    def _pose_center_cam(self, pose):
        box_tf = np.asarray(pose, dtype=np.float64) @ self.monitor.box_to_object
        return box_tf[:3, :3] @ self.monitor.center_local + box_tf[:3, 3]

    def _prune_rejections(self, now):
        self._rejected_spots = [
            (pos, stamp) for pos, stamp in self._rejected_spots
            if now - stamp < self.reject_ttl_s
        ]

    def _is_rejected_spot(self, center_3d_m, now):
        self._prune_rejections(now)
        c = np.asarray(center_3d_m, dtype=np.float64)
        return any(np.linalg.norm(c - pos) <= self.reject_radius_m for pos, _ in self._rejected_spots)

    def _record_rejection(self, center_3d_m, now):
        self._prune_rejections(now)
        self._rejected_spots.append((np.asarray(center_3d_m, dtype=np.float64).copy(), now))

    def _anchor_identity_models(self, rgb, depth, k, pose, mask=None):
        """Anchor monitor appearance, detector appearance, and SAM2 2D memory on confirmed lock."""
        cad_mask = mask
        if cad_mask is None:
            cad_mask = project_cad_mask(pose, k, (rgb.shape[1], rgb.shape[0]), self.monitor.triangles)
        if np.count_nonzero(cad_mask) >= 40:
            self.monitor.update_appearance(rgb, depth, cad_mask)
            if self.detector is not None:
                self.detector.update_appearance(rgb, depth, cad_mask)
            if self.mask_tracker is not None:
                self.mask_tracker.initialize(rgb, cad_mask, depth=depth)

    def initialize(self, rgb, depth, k, mask):
        """Run initial global registration with a provided binary mask."""
        pose = self.est.register(K=k, rgb=rgb, depth=depth, ob_mask=mask, iteration=self.est_iters)
        if not self._valid_pose_matrix(pose):
            raise RuntimeError('Initial registration produced an invalid pose matrix.')
        self.monitor.reset_appearance()
        self._anchor_identity_models(rgb, depth, k, pose, mask=mask)
        health = self.monitor.assess(pose, depth, k, rgb=rgb)
        self.last_good_pose = np.array(pose, dtype=np.float64)
        self.last_good_pose_centered = self._capture_centered_pose()
        self._rejected_spots.clear()
        self._pending_sam2_mask = None
        self.state = 'TRACKING'
        self.has_locked = True
        self.bad_count = 0
        self.good_count = 1
        self.confirm_count = 0
        self._track_tick = 0
        self._audit_fail_count = 0
        self._mask_hijack_count = 0
        self._was_degraded = False
        return TrackerStepResult(
            state='TRACKING',
            pose=self.last_good_pose.copy(),
            reason='INITIALIZED',
            health=health,
            reloc_method='manual',
            relocalized=True,
        )

    def force_lost(self, reason='MANUAL_RESET'):
        """Manually enter LOST state so the next frame triggers auto re-localization."""
        self.state = 'LOST'
        self.bad_count = 0
        self.confirm_count = 0
        self._audit_fail_count = 0
        self._mask_hijack_count = 0
        self._was_degraded = False
        self._pending_sam2_mask = None
        self._rejected_spots.clear()
        self.last_reloc_attempt_s = -1e9
        return TrackerStepResult(state='LOST', pose=None, reason=reason)

    def _enter_lost(self, reason, *, health=None, hijack_pose=None, tracked_2d_mask=None):
        if hijack_pose is not None and self._valid_pose_matrix(hijack_pose):
            self._record_rejection(self._pose_center_cam(hijack_pose), self.clock())
        self.state = 'LOST'
        self.bad_count = 0
        self.confirm_count = 0
        self._audit_fail_count = 0
        self._mask_hijack_count = 0
        self._was_degraded = False
        return TrackerStepResult(
            state='LOST',
            pose=None,
            reason=reason,
            health=health,
            tracked_2d_mask=tracked_2d_mask,
        )

    def _try_fast_reloc(self, rgb, depth, k, candidate):
        """Try local rotation perturbations around `last_good_pose_centered` at candidate 3D center."""
        if self.last_good_pose_centered is None:
            return None
        if not (hasattr(self.est, 'refiner') and hasattr(self.est, 'scorer')
                and hasattr(self.est, 'mesh_tensors') and hasattr(self.est, 'get_tf_to_centered_mesh')):
            return None
        try:
            import torch
            from Utils import bilateral_filter_depth, depth2xyzmap, erode_depth
            from inference_device import DEVICE

            d_filt = erode_depth(depth, radius=2, device=DEVICE)
            d_filt = bilateral_filter_depth(d_filt, radius=2, device=DEVICE)
            xyz_map = depth2xyzmap(d_filt, k)

            base_rot = self.last_good_pose_centered[:3, :3]
            hypos = np.repeat(np.eye(4, dtype=np.float32)[None], len(self._local_offsets), axis=0)
            for idx, offset in enumerate(self._local_offsets):
                hypos[idx, :3, :3] = offset @ base_rot
                hypos[idx, :3, 3] = candidate.center_3d_m.astype(np.float32)

            poses, _ = self.est.refiner.predict(
                mesh=self.est.mesh,
                mesh_tensors=self.est.mesh_tensors,
                rgb=rgb,
                depth=d_filt,
                K=k,
                ob_in_cams=hypos,
                normal_map=None,
                xyz_map=xyz_map,
                glctx=self.est.glctx,
                mesh_diameter=self.est.diameter,
                iteration=self.fast_reloc_iters,
                get_vis=False,
            )
            scores, _ = self.est.scorer.predict(
                mesh=self.est.mesh,
                rgb=rgb,
                depth=d_filt,
                K=k,
                ob_in_cams=poses.data.cpu().numpy(),
                normal_map=None,
                mesh_tensors=self.est.mesh_tensors,
                glctx=self.est.glctx,
                mesh_diameter=self.est.diameter,
                get_vis=False,
            )
            best_idx = int(torch.as_tensor(scores).argmax().item())
            best_centered = poses[best_idx]
            tf_centered = self.est.get_tf_to_centered_mesh()
            pose = (best_centered @ tf_centered).data.cpu().numpy().reshape(4, 4)
            if not self._valid_pose_matrix(pose):
                return None
            rgb_check = None if candidate.source == 'depth_fallback' else rgb
            health = self.monitor.assess(pose, depth, k, rgb=rgb_check)
            if not health['passed']:
                return None
            self.est.pose_last = best_centered
            return pose, health
        except Exception as exc:
            logging.warning('Fast relocalization fallback triggered (%s): %s', type(exc).__name__, exc)
            return None

    def _try_global_reloc(self, rgb, depth, k, candidate):
        """Full 3D-orientation FoundationPose registration at any candidate mask in the frame."""
        iters = self.est_iters if not self.has_locked else self.reloc_iters
        try:
            pose = self.est.register(
                K=k, rgb=rgb, depth=depth, ob_mask=candidate.mask, iteration=iters
            )
        except Exception:
            return None
        if not self._valid_pose_matrix(pose):
            return None
        rgb_check = None if candidate.source == 'depth_fallback' else rgb
        health = self.monitor.assess(pose, depth, k, rgb=rgb_check)
        if not health['passed']:
            return None
        return pose, health

    def _restore_pose_last(self, centered_pose):
        """Restore `est.pose_last` to a clean centered pose (prevents glitch/hijack poisoning)."""
        if centered_pose is None:
            return
        last = getattr(self.est, 'pose_last', None)
        if hasattr(last, 'detach'):
            import torch
            arr = np.array(centered_pose, dtype=np.float32).reshape(4, 4)
            self.est.pose_last = torch.as_tensor(arr, device=last.device, dtype=last.dtype).reshape(last.shape)
        else:
            self.est.pose_last = np.array(centered_pose, dtype=np.float64).reshape(4, 4)

    def _is_tracking_jump(self, pose):
        """Detect unphysical 1-frame position teleport or symmetry flip during tracking."""
        if self.last_good_pose is None:
            return False
        if self.max_track_pos_jump_m is not None:
            dp = float(np.linalg.norm(pose[:3, 3] - self.last_good_pose[:3, 3]))
            if dp > self.max_track_pos_jump_m:
                return True
        if self.max_track_rot_jump_deg is not None:
            R_rel = pose[:3, :3] @ self.last_good_pose[:3, :3].T
            drot = float(np.rad2deg(Rotation.from_matrix(R_rel).magnitude()))
            if drot > self.max_track_rot_jump_deg:
                return True
        return False

    def _sam2_candidate_from_mask(self, mask, depth, k, score):
        """Convert a live SAM2 2D mask into a metric-size-verified DetectionCandidate."""
        if mask is None:
            return None
        geom = _depth_center_and_diag(mask, depth, k)
        if geom is None:
            return None
        diameter = float(getattr(self.est, 'diameter', 0.2))
        ratio = geom['metric_diag_m'] / max(diameter, 1e-4)
        if not (0.25 <= ratio <= 2.4):
            return None
        return DetectionCandidate(
            mask=np.asarray(mask, dtype=bool),
            bbox_xyxy=geom['bbox'],
            score=float(max(0.5, score)),
            center_3d_m=geom['center_3d_m'],
            median_depth_m=geom['median_depth_m'],
            metric_diag_m=geom['metric_diag_m'],
            source='sam2_memory',
        )

    def _step_tracking(self, rgb, depth, k):
        self._track_tick += 1
        h, w = depth.shape[:2]

        # Layer 3 Pre-Gate: query SAM2 independent 2D mask tracker BEFORE calling track_one()
        mt = None
        if (self.mask_tracker is not None
                and self.mask_tracker.is_initialized
                and self._track_tick % self.mask_gate_interval == 0):
            hint = (project_cad_mask(self.last_good_pose, k, (w, h), self.monitor.triangles)
                    if self.last_good_pose is not None else None)
            mt = self.mask_tracker.update(rgb, depth=depth, hint_mask=hint)
            if not mt.present:
                # Target occluded or gone in independent 2D memory: freeze pose_last so
                # FoundationPose cannot slide onto the occluding hand or background!
                self._restore_pose_last(self.last_good_pose_centered)
                self._was_degraded = True
                self.bad_count += 1
                if self.bad_count >= self.lost_consecutive_frames:
                    return self._enter_lost('MASK_TRACKER_ABSENT')
                return TrackerStepResult(
                    state='TRACKING',
                    pose=self.last_good_pose.copy(),
                    reason='MASK_TRACKER_OCCLUDED',
                    degraded=True,
                )

        pose = self.est.track_one(K=k, rgb=rgb, depth=depth, iteration=self.track_iters)
        if not self._valid_pose_matrix(pose):
            return self._enter_lost('INVALID_TRACK_POSE')

        # Layer 1: Multi-cue depth + silhouette boundary contrast + unoccluded RGB appearance check
        health = self.monitor.assess(pose, depth, k, rgb=rgb)

        # Anti-flip continuity gate: reject single-frame symmetry flips & roll back pose_last
        if self._is_tracking_jump(pose):
            self._restore_pose_last(self.last_good_pose_centered)
            self._was_degraded = True
            self.bad_count += 1
            if self.bad_count >= self.lost_consecutive_frames:
                return self._enter_lost('POSE_JUMP_PERSISTED', health=health, hijack_pose=pose)
            return TrackerStepResult(
                state='TRACKING',
                pose=self.last_good_pose.copy(),
                reason='POSE_JUMP_REJECTED',
                health=health,
                degraded=True,
            )

        if not health['passed']:
            reason = health['reason']
            is_hijack = reason in ('FLAT_SURFACE_HIJACK', 'APPEARANCE_MISMATCH')
            severe = health['visible_fraction'] == 0.0 or health['center_z_m'] <= 0.02 or is_hijack
            self._was_degraded = True
            self.bad_count += 2 if severe else 1
            if is_hijack or reason == 'OCCLUDED':
                self._restore_pose_last(self.last_good_pose_centered)
            if self.bad_count >= self.lost_consecutive_frames:
                return self._enter_lost(
                    reason,
                    health=health,
                    hijack_pose=pose if is_hijack else None,
                    tracked_2d_mask=mt.mask if (mt is not None and mt.present) else None,
                )
            hold_clean = self.last_good_pose is not None and (is_hijack or reason == 'OCCLUDED')
            return TrackerStepResult(
                state='TRACKING',
                pose=self.last_good_pose.copy() if hold_clean else np.array(pose, dtype=np.float64),
                reason=reason,
                health=health,
                degraded=True,
                tracked_2d_mask=mt.mask if (mt is not None and mt.present) else None,
            )

        cad_mask = None
        mask_iou = None
        # Layer 3 Post-Gate: continuous 2D-IoU consistency between 3D CAD projection and SAM2 2D mask
        if mt is not None and mt.present and mt.mask is not None:
            cad_mask = project_cad_mask(pose, k, (w, h), self.monitor.triangles)
            mask_iou = compute_mask_iou(cad_mask, mt.mask)
            health['mask_tracker_iou'] = mask_iou
            health['mask_tracker_backend'] = mt.backend
            if mask_iou < self.mask_iou_threshold:
                self._restore_pose_last(self.last_good_pose_centered)
                self._was_degraded = True
                self._mask_hijack_count += 2 if mask_iou < 0.15 else 1
                if self._mask_hijack_count >= self.mask_hijack_frames:
                    self._pending_sam2_mask = mt.mask.copy()
                    return self._enter_lost(
                        'MASK_IOU_HIJACK',
                        health=health,
                        hijack_pose=pose,
                        tracked_2d_mask=mt.mask,
                    )
                return TrackerStepResult(
                    state='TRACKING',
                    pose=self.last_good_pose.copy(),
                    reason='MASK_IOU_LOW',
                    health=health,
                    degraded=True,
                    tracked_2d_mask=mt.mask,
                )
            self._mask_hijack_count = 0

        # Layer 2: Low-frequency independent CAD-template identity audit (catches same-color 3D distractors)
        template_bank = getattr(self.detector, 'template_bank', None)
        should_audit = (
            template_bank is not None
            and not health.get('partially_occluded', False)
            and (self._was_degraded or self._track_tick % self.identity_audit_interval == 0)
        )
        if should_audit:
            if cad_mask is None:
                cad_mask = project_cad_mask(pose, k, (w, h), self.monitor.triangles)
            if np.count_nonzero(cad_mask) >= 60:
                t_score = float(template_bank.score_candidate(rgb, cad_mask))
                health['identity_template_score'] = t_score
                if t_score < self.min_audit_template_score:
                    self._audit_fail_count += 1
                    self._restore_pose_last(self.last_good_pose_centered)
                    if self._audit_fail_count >= self.audit_fail_frames:
                        return self._enter_lost(
                            'IDENTITY_AUDIT_FAILED',
                            health=health,
                            hijack_pose=pose,
                            tracked_2d_mask=mt.mask if (mt is not None and mt.present) else None,
                        )
                    return TrackerStepResult(
                        state='TRACKING',
                        pose=self.last_good_pose.copy(),
                        reason='IDENTITY_AUDIT_WEAK',
                        health=health,
                        degraded=True,
                        tracked_2d_mask=mt.mask if (mt is not None and mt.present) else None,
                    )
                self._audit_fail_count = 0

        # Confirmed healthy tracking frame
        self.bad_count = 0
        self.good_count += 1
        self._was_degraded = bool(health.get('partially_occluded', False))
        self.last_good_pose = np.array(pose, dtype=np.float64)
        self.last_good_pose_centered = self._capture_centered_pose()

        # Adapt appearance only on clean, unoccluded, high-agreement frames
        if (self.good_count % self.appearance_update_interval == 0
                and not health.get('partially_occluded', False)
                and health['visible_fraction'] >= 0.80
                and health['depth_inlier_fraction'] >= 0.60
                and (mask_iou is None or mask_iou >= 0.55)):
            if cad_mask is None:
                cad_mask = project_cad_mask(pose, k, (w, h), self.monitor.triangles)
            if np.count_nonzero(cad_mask) >= 60:
                self.monitor.update_appearance(rgb, depth, cad_mask)
                if self.detector is not None:
                    self.detector.update_appearance(rgb, depth, cad_mask)

        return TrackerStepResult(
            state='TRACKING',
            pose=self.last_good_pose.copy(),
            reason=health['reason'],
            health=health,
            degraded=bool(health.get('partially_occluded', False)),
            tracked_2d_mask=mt.mask if (mt is not None and mt.present) else None,
        )

    def _step_confirming(self, rgb, depth, k):
        pose = self.est.track_one(K=k, rgb=rgb, depth=depth, iteration=self.track_iters)
        health = self.monitor.assess(pose, depth, k, rgb=rgb) if self._valid_pose_matrix(pose) else {'passed': False, 'reason': 'INVALID_POSE'}

        # Motion-tolerant re-centering: if the handheld object moved during the ~1 s
        # global register() latency, restore the freshly registered 3D rotation and
        # shift translation to the live detected candidate, then re-track once.
        if not health['passed'] and self.detector is not None:
            cands = self.detector.detect(rgb, depth, k, max_candidates=1)
            if cands and self._shift_pose_last_translation(
                cands[0].center_3d_m, base_centered=self._confirm_pose_centered
            ):
                pose = self.est.track_one(K=k, rgb=rgb, depth=depth, iteration=self.track_iters)
                health = self.monitor.assess(pose, depth, k, rgb=rgb) if self._valid_pose_matrix(pose) else {'passed': False, 'reason': 'INVALID_POSE'}

        if not health['passed']:
            self.state = 'LOST'
            self.confirm_count = 0
            self._confirm_pose_centered = None
            return TrackerStepResult(state='LOST', pose=None, reason='CONFIRM_FAILED:' + health['reason'], health=health)

        self.confirm_count += 1
        self._confirm_pose_centered = self._capture_centered_pose()
        if self.confirm_count >= self.confirm_frames:
            was_locked = self.has_locked
            self.state = 'TRACKING'
            self.has_locked = True
            self.bad_count = 0
            self.good_count += 1
            self._track_tick = 0
            self._audit_fail_count = 0
            self._mask_hijack_count = 0
            self._was_degraded = False
            self._pending_sam2_mask = None
            self.last_good_pose = np.array(pose, dtype=np.float64)
            self.last_good_pose_centered = self._confirm_pose_centered
            self._confirm_pose_centered = None
            self._rejected_spots.clear()
            self._anchor_identity_models(rgb, depth, k, self.last_good_pose)
            return TrackerStepResult(
                state='TRACKING',
                pose=self.last_good_pose.copy(),
                reason='RECOVERED' if was_locked else 'INITIALIZED',
                health=health,
                relocalized=True,
            )
        return TrackerStepResult(
            state='CONFIRMING',
            pose=np.array(pose, dtype=np.float64),
            reason='CONFIRMING',
            health=health,
        )

    def _step_lost(self, rgb, depth, k):
        candidates = []
        tracked_2d_mask = None

        # Priority 1: Live SAM2 memory mask (instant arbitrary-position recovery without scanning)
        if self._pending_sam2_mask is not None:
            sam2_mask = self._pending_sam2_mask
            self._pending_sam2_mask = None
            tracked_2d_mask = sam2_mask
            cand = self._sam2_candidate_from_mask(sam2_mask, depth, k, score=0.95)
            if cand is not None:
                candidates.append(cand)
        elif self.mask_tracker is not None and self.mask_tracker.is_initialized:
            mt = self.mask_tracker.update(rgb, depth=depth)
            if mt.present and mt.mask is not None:
                tracked_2d_mask = mt.mask
                cand = self._sam2_candidate_from_mask(mt.mask, depth, k, score=mt.score)
                if cand is not None:
                    candidates.append(cand)

        # Priority 2: Full-frame pluggable detector (CAD / SAM+CAD / YOLO / appearance)
        if self.detector is not None:
            candidates.extend(self.detector.detect(rgb, depth, k, max_candidates=5))
        elif not candidates:
            return TrackerStepResult(state='LOST', pose=None, reason='DETECTOR_DISABLED')

        if not candidates:
            return TrackerStepResult(
                state='LOST', pose=None, reason='NO_CANDIDATE', tracked_2d_mask=tracked_2d_mask
            )

        now = self.clock()
        # Allow immediate attempt when SAM2 handed off a fresh hijack-recovery mask
        has_sam2_priority = candidates[0].source == 'sam2_memory'
        if not has_sam2_priority and now - self.last_reloc_attempt_s < self.reloc_cooldown_s:
            return TrackerStepResult(
                state='LOST', pose=None, reason='SEARCHING_COOLDOWN',
                candidates=candidates, tracked_2d_mask=tracked_2d_mask,
            )

        fresh_candidates = [c for c in candidates if not self._is_rejected_spot(c.center_3d_m, now)]
        if not fresh_candidates:
            return TrackerStepResult(
                state='LOST', pose=None, reason='ALL_CANDIDATES_RECENTLY_REJECTED',
                candidates=candidates, tracked_2d_mask=tracked_2d_mask,
            )

        self.last_reloc_attempt_s = now
        for cand in fresh_candidates:
            found = self._try_fast_reloc(rgb, depth, k, cand)
            method = 'fast'
            if found is None:
                found = self._try_global_reloc(rgb, depth, k, cand)
                method = 'global'
            if found is not None:
                pose, health = found
                if self.confirm_frames <= 1:
                    was_locked = self.has_locked
                    self.state = 'TRACKING'
                    self.has_locked = True
                    self.bad_count = 0
                    self._track_tick = 0
                    self._audit_fail_count = 0
                    self._mask_hijack_count = 0
                    self._was_degraded = False
                    self.last_good_pose = np.array(pose, dtype=np.float64)
                    self.last_good_pose_centered = self._capture_centered_pose()
                    self._rejected_spots.clear()
                    self._anchor_identity_models(rgb, depth, k, self.last_good_pose)
                    return TrackerStepResult(
                        state='TRACKING', pose=self.last_good_pose.copy(),
                        reason='RECOVERED' if was_locked else 'INITIALIZED',
                        health=health, reloc_method=method,
                        relocalized=True, candidates=candidates,
                        tracked_2d_mask=tracked_2d_mask,
                    )
                self.state = 'CONFIRMING'
                self.confirm_count = 1
                self._confirm_pose_centered = self._capture_centered_pose()
                return TrackerStepResult(
                    state='CONFIRMING', pose=np.array(pose, dtype=np.float64),
                    reason='CONFIRMING', health=health, reloc_method=method,
                    candidates=candidates, tracked_2d_mask=tracked_2d_mask,
                )
            self._record_rejection(cand.center_3d_m, now)

        return TrackerStepResult(
            state='LOST', pose=None, reason='CANDIDATE_REJECTED',
            candidates=candidates, tracked_2d_mask=tracked_2d_mask,
        )

    def step(self, rgb, depth, k):
        """Process one RGB-D frame according to current state."""
        if self.state == 'TRACKING':
            return self._step_tracking(rgb, depth, k)
        if self.state == 'CONFIRMING':
            return self._step_confirming(rgb, depth, k)
        return self._step_lost(rgb, depth, k)
