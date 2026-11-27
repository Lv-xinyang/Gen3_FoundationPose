"""Tracking state machine with automatic lost detection and re-localization.

Lifecycle:
    TRACKING  --(lost_consecutive_frames bad frames)-->  LOST
    LOST      --(detector candidate + verified lock)-->  CONFIRMING
    CONFIRMING --(track_one holds for confirm_frames)--> TRACKING
    CONFIRMING --(verification fails)------------------> LOST

When LOST, `track_one()` is NOT called so `est.pose_last` never drifts onto the
background. Re-localization attempts a fast local perturbation search around
`last_good_pose` first (~0.15-0.3 s on GPU), then falls back to full global
`est.register()` when the object's orientation changed substantially.
"""
from dataclasses import dataclass, field
import math
import time

import numpy as np
from scipy.spatial.transform import Rotation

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
    candidates: list = field(default_factory=list)


class PoseTrackerManager:
    def __init__(
        self,
        estimator,
        monitor,
        detector=None,
        *,
        est_iters=5,
        track_iters=2,
        reloc_iters=3,
        fast_reloc_iters=2,
        lost_consecutive_frames=4,
        confirm_frames=2,
        reloc_cooldown_s=0.25,
        appearance_update_interval=15,
        clock=time.monotonic,
    ):
        self.est = estimator
        self.monitor = monitor
        self.detector = detector
        self.est_iters = int(est_iters)
        self.track_iters = int(track_iters)
        self.reloc_iters = int(reloc_iters)
        self.fast_reloc_iters = int(fast_reloc_iters)
        self.lost_consecutive_frames = max(1, int(lost_consecutive_frames))
        self.confirm_frames = max(1, int(confirm_frames))
        self.reloc_cooldown_s = float(reloc_cooldown_s)
        self.appearance_update_interval = max(1, int(appearance_update_interval))
        self.clock = clock

        self.state = 'LOST'
        self.bad_count = 0
        self.good_count = 0
        self.confirm_count = 0
        self.last_good_pose = None
        self.last_good_pose_centered = None
        self.last_reloc_attempt_s = -1e9
        self._local_offsets = _local_rotation_offsets()

    def _capture_centered_pose(self):
        last = getattr(self.est, 'pose_last', None)
        if last is None:
            return None
        if hasattr(last, 'detach'):
            arr = last.detach().cpu().numpy()
        else:
            arr = np.asarray(last)
        return np.array(arr, dtype=np.float32).reshape(4, 4)

    def _set_centered_pose(self, pose_centered):
        if hasattr(self.est, 'pose_last') and hasattr(self.est.pose_last, 'device'):
            import torch
            self.est.pose_last = torch.as_tensor(
                pose_centered, device=self.est.pose_last.device, dtype=torch.float32
            ).reshape(1, 4, 4)
        else:
            self.est.pose_last = np.asarray(pose_centered, dtype=np.float32).reshape(4, 4)

    def _valid_pose_matrix(self, pose):
        pose = np.asarray(pose, dtype=np.float64)
        return (pose.shape == (4, 4) and np.isfinite(pose).all()
                and np.isclose(np.linalg.det(pose[:3, :3]), 1.0, atol=0.02))

    def initialize(self, rgb, depth, k, mask):
        """Run initial global registration with a provided binary mask."""
        pose = self.est.register(K=k, rgb=rgb, depth=depth, ob_mask=mask, iteration=self.est_iters)
        if not self._valid_pose_matrix(pose):
            raise RuntimeError('Initial registration produced an invalid pose matrix.')
        health = self.monitor.assess(pose, depth, k)
        if self.detector is not None:
            self.detector.update_appearance(rgb, depth, mask)
        self.last_good_pose = np.array(pose, dtype=np.float64)
        self.last_good_pose_centered = self._capture_centered_pose()
        self.state = 'TRACKING'
        self.bad_count = 0
        self.good_count = 1
        self.confirm_count = 0
        return TrackerStepResult(
            state='TRACKING',
            pose=self.last_good_pose.copy(),
            reason='INITIALIZED',
            health=health,
            reloc_method='manual',
        )

    def force_lost(self, reason='MANUAL_RESET'):
        """Manually enter LOST state so the next frame triggers auto re-localization."""
        self.state = 'LOST'
        self.bad_count = 0
        self.confirm_count = 0
        self.last_reloc_attempt_s = -1e9
        return TrackerStepResult(state='LOST', pose=None, reason=reason)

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
            health = self.monitor.assess(pose, depth, k)
            if not health['passed']:
                return None
            self.est.pose_last = best_centered
            return pose, health
        except Exception:
            return None

    def _try_global_reloc(self, rgb, depth, k, candidate):
        """Full FoundationPose registration on a detected candidate mask."""
        try:
            pose = self.est.register(
                K=k, rgb=rgb, depth=depth, ob_mask=candidate.mask, iteration=self.reloc_iters
            )
        except Exception:
            return None
        if not self._valid_pose_matrix(pose):
            return None
        health = self.monitor.assess(pose, depth, k)
        if not health['passed']:
            return None
        return pose, health

    def _step_tracking(self, rgb, depth, k):
        pose = self.est.track_one(K=k, rgb=rgb, depth=depth, iteration=self.track_iters)
        if not self._valid_pose_matrix(pose):
            self.bad_count = self.lost_consecutive_frames
            self.state = 'LOST'
            return TrackerStepResult(state='LOST', pose=None, reason='INVALID_TRACK_POSE')

        health = self.monitor.assess(pose, depth, k)
        if health['passed']:
            self.bad_count = 0
            self.good_count += 1
            self.last_good_pose = np.array(pose, dtype=np.float64)
            self.last_good_pose_centered = self._capture_centered_pose()
            if (self.detector is not None
                    and self.good_count % self.appearance_update_interval == 0
                    and health['visible_fraction'] >= 0.80
                    and health['depth_inlier_fraction'] >= 0.60):
                cad_mask = project_cad_mask(pose, k, (rgb.shape[1], rgb.shape[0]), self.monitor.triangles)
                if np.count_nonzero(cad_mask) >= 60:
                    self.detector.update_appearance(rgb, depth, cad_mask)
            return TrackerStepResult(state='TRACKING', pose=self.last_good_pose.copy(), reason='OK', health=health)

        # Completely off-screen / behind camera drops out faster than minor depth noise
        severe = health['visible_fraction'] == 0.0 or health['center_z_m'] <= 0.02
        self.bad_count += 2 if severe else 1
        if self.bad_count >= self.lost_consecutive_frames:
            self.state = 'LOST'
            self.bad_count = 0
            self.confirm_count = 0
            return TrackerStepResult(state='LOST', pose=None, reason=health['reason'], health=health)
        return TrackerStepResult(
            state='TRACKING',
            pose=np.array(pose, dtype=np.float64),
            reason=health['reason'],
            health=health,
            degraded=True,
        )

    def _step_confirming(self, rgb, depth, k):
        pose = self.est.track_one(K=k, rgb=rgb, depth=depth, iteration=self.track_iters)
        if not self._valid_pose_matrix(pose):
            self.state = 'LOST'
            self.confirm_count = 0
            return TrackerStepResult(state='LOST', pose=None, reason='CONFIRM_INVALID_POSE')
        health = self.monitor.assess(pose, depth, k)
        if not health['passed']:
            self.state = 'LOST'
            self.confirm_count = 0
            return TrackerStepResult(state='LOST', pose=None, reason='CONFIRM_FAILED:' + health['reason'], health=health)

        self.confirm_count += 1
        if self.confirm_count >= self.confirm_frames:
            self.state = 'TRACKING'
            self.bad_count = 0
            self.good_count += 1
            self.last_good_pose = np.array(pose, dtype=np.float64)
            self.last_good_pose_centered = self._capture_centered_pose()
            return TrackerStepResult(
                state='TRACKING',
                pose=self.last_good_pose.copy(),
                reason='RECOVERED',
                health=health,
            )
        return TrackerStepResult(
            state='CONFIRMING',
            pose=np.array(pose, dtype=np.float64),
            reason='CONFIRMING',
            health=health,
        )

    def _step_lost(self, rgb, depth, k):
        if self.detector is None:
            return TrackerStepResult(state='LOST', pose=None, reason='DETECTOR_DISABLED')
        candidates = self.detector.detect(rgb, depth, k, max_candidates=2)
        if not candidates:
            return TrackerStepResult(state='LOST', pose=None, reason='NO_CANDIDATE')

        now = self.clock()
        if now - self.last_reloc_attempt_s < self.reloc_cooldown_s:
            return TrackerStepResult(
                state='LOST', pose=None, reason='SEARCHING_COOLDOWN', candidates=candidates
            )
        self.last_reloc_attempt_s = now

        for cand in candidates:
            found = self._try_fast_reloc(rgb, depth, k, cand)
            method = 'fast'
            if found is None:
                found = self._try_global_reloc(rgb, depth, k, cand)
                method = 'global'
            if found is not None:
                pose, health = found
                if self.confirm_frames <= 1:
                    self.state = 'TRACKING'
                    self.bad_count = 0
                    self.last_good_pose = np.array(pose, dtype=np.float64)
                    self.last_good_pose_centered = self._capture_centered_pose()
                    return TrackerStepResult(
                        state='TRACKING', pose=self.last_good_pose.copy(),
                        reason='RECOVERED', health=health, reloc_method=method, candidates=candidates,
                    )
                self.state = 'CONFIRMING'
                self.confirm_count = 1
                return TrackerStepResult(
                    state='CONFIRMING', pose=np.array(pose, dtype=np.float64),
                    reason='CONFIRMING', health=health, reloc_method=method, candidates=candidates,
                )

        return TrackerStepResult(
            state='LOST', pose=None, reason='CANDIDATE_REJECTED', candidates=candidates
        )

    def step(self, rgb, depth, k):
        """Process one RGB-D frame according to current state."""
        if self.state == 'TRACKING':
            return self._step_tracking(rgb, depth, k)
        if self.state == 'CONFIRMING':
            return self._step_confirming(rgb, depth, k)
        return self._step_lost(rgb, depth, k)
