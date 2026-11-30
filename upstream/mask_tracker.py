"""Decoupled 2D streaming mask tracker (SAM2) for continuous 2D-IoU anti-hijacking.

Provides a clean `MaskTracker` interface that runs independently of FoundationPose's
local `track_one()` refiner:
- During `TRACKING`: continuously verifies `IoU(projected_cad_mask, tracked_2d_mask)`.
  If the 3D box drifts onto a desk/hand/distractor, IoU collapses -> immediate hijack
  break. If the target is occluded or absent, the 2D mask drops -> freezes `track_one`.
- During `LOST`: when SAM2's occlusion-aware memory re-segments the target anywhere
  in the frame, supplies a high-priority 2D mask for instant 6D re-registration.

Supported SAM2 backends (auto-detected in priority order):
1. Meta official streaming `sam2` (`sam2.build_sam.build_sam2_camera_predictor`),
   with true O(1) cross-frame memory bank for long-term occlusion recovery.
2. Ultralytics `SAM2DynamicInteractivePredictor` / `SAM2` (`sam2.1_t.pt` / `sam2.1_s.pt`
   / `sam2.1_b.pt`), using mask-guided prompting with depth-layer & area gating.
"""
from dataclasses import dataclass
import logging
from pathlib import Path

import cv2
import numpy as np


@dataclass
class MaskTrackResult:
    mask: np.ndarray | None   # (H, W) bool or None when absent/occluded
    present: bool
    score: float
    area_px: int
    backend: str = 'none'


def compute_mask_iou(mask_a, mask_b):
    """Intersection-over-Union between two binary masks."""
    if mask_a is None or mask_b is None:
        return 0.0
    a = np.asarray(mask_a, dtype=bool)
    b = np.asarray(mask_b, dtype=bool)
    if a.shape != b.shape:
        return 0.0
    inter = int(np.count_nonzero(a & b))
    if inter == 0:
        return 0.0
    union = int(np.count_nonzero(a | b))
    return float(inter) / float(max(1, union))


class MaskTracker:
    """Base interface for an independent 2D object mask tracker."""

    backend_name: str = 'none'

    @property
    def is_initialized(self):
        return False

    def reset(self):
        """Clear tracked object memory."""

    def initialize(self, rgb, mask, depth=None):
        """Anchor 2D tracker memory to a confirmed object mask."""
        raise NotImplementedError

    def update(self, rgb, depth=None, *, hint_mask=None):
        """Propagate 2D mask onto a new frame and report presence + binary mask."""
        raise NotImplementedError


def _sample_prompt_points(mask):
    """Sample interior positive points + exterior negative ring points from a binary mask."""
    mask_u8 = (np.asarray(mask) > 0).astype(np.uint8)
    ys, xs = np.where(mask_u8 > 0)
    if len(xs) < 10:
        return None, None, None
    x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
    bbox = [x0, y0, x1, y1]

    # Distance transform finds well-centered interior points safe from edge noise
    dist = cv2.distanceTransform(mask_u8, cv2.DIST_L2, 5)
    pos_pts = []
    # 1. Peak interior point
    max_idx = int(np.argmax(dist))
    py, px = np.unravel_index(max_idx, dist.shape)
    pos_pts.append([float(px), float(py)])
    # 2. Up to 2 additional spread-out interior points
    good_y, good_x = np.where(dist >= max(1.0, float(dist[py, px]) * 0.45))
    if len(good_x) >= 4:
        for q in (0.25, 0.75):
            k = int(q * (len(good_x) - 1))
            pos_pts.append([float(good_x[k]), float(good_y[k])])

    # Exterior negative points around dilated rim (prevents swallowing background/desk)
    outer = cv2.dilate(mask_u8, np.ones((15, 15), np.uint8), iterations=1) > 0
    inner = cv2.dilate(mask_u8, np.ones((7, 7), np.uint8), iterations=1) > 0
    ring_y, ring_x = np.where(outer & (~inner))
    neg_pts = []
    if len(ring_x) >= 4:
        for q in (0.15, 0.50, 0.85):
            k = int(q * (len(ring_x) - 1))
            neg_pts.append([float(ring_x[k]), float(ring_y[k])])

    pts = pos_pts + neg_pts
    labels = [1] * len(pos_pts) + [0] * len(neg_pts)
    return bbox, np.asarray(pts, dtype=np.float32), np.asarray(labels, dtype=np.int32)


class SAM2MaskTracker(MaskTracker):
    """SAM2 streaming 2D mask tracker supporting Meta `sam2` and Ultralytics `SAM2`."""

    def __init__(
        self,
        *,
        model_path='sam2.1_t.pt',
        config_name=None,
        device='auto',
        min_area_px=120,
        min_score=0.35,
        max_area_ratio=3.5,
    ):
        self.model_path = str(model_path or 'sam2.1_t.pt')
        self.config_name = config_name
        self.device = None if device == 'auto' else str(device)
        self.min_area_px = int(min_area_px)
        self.min_score = float(min_score)
        self.max_area_ratio = float(max_area_ratio)

        self._initialized = False
        self._init_area_px = 0
        self._last_mask = None
        self._last_depth_med = None
        self._backend = None
        self._predictor = None
        self._load_backend()

    def _load_backend(self):
        # Priority 1: Meta official sam2 streaming camera predictor (true occlusion memory bank)
        try:
            from sam2.build_sam import build_sam2_camera_predictor
            cfg = self.config_name or self._infer_sam2_cfg(self.model_path)
            dev = self.device or 'cuda'
            self._predictor = build_sam2_camera_predictor(cfg, self.model_path, device=dev)
            self._backend = 'sam2_camera'
            self.backend_name = 'sam2_camera'
            logging.info('SAM2MaskTracker loaded Meta streaming predictor (%s).', self.model_path)
            return
        except Exception:
            pass

        # Priority 2: Ultralytics SAM2 (`sam2.1_t.pt` / `sam2.1_s.pt` / `sam2.1_b.pt`)
        try:
            from ultralytics import SAM
            self._predictor = SAM(self.model_path)
            self._backend = 'ultralytics_sam2'
            self.backend_name = 'ultralytics_sam2'
            logging.info('SAM2MaskTracker loaded Ultralytics SAM2 (%s).', self.model_path)
            return
        except ImportError as exc:
            raise RuntimeError(
                'Neither Meta `sam2` nor `ultralytics` is installed in the vision environment. '
                'Run `python3 run_linux.py setup-sam` (installs ultralytics SAM2.1) '
                'or install Meta `sam2`, or pass `--mask-tracker none`.'
            ) from exc

    @staticmethod
    def _infer_sam2_cfg(model_path):
        name = Path(model_path).name.lower()
        if 'large' in name or '_l.' in name:
            return 'configs/sam2.1/sam2.1_hiera_l.yaml'
        if 'base' in name or '_b.' in name:
            return 'configs/sam2.1/sam2.1_hiera_b+.yaml'
        if 'small' in name or '_s.' in name:
            return 'configs/sam2.1/sam2.1_hiera_s.yaml'
        return 'configs/sam2.1/sam2.1_hiera_t.yaml'

    @property
    def is_initialized(self):
        return self._initialized

    def reset(self):
        self._initialized = False
        self._init_area_px = 0
        self._last_mask = None
        self._last_depth_med = None

    def initialize(self, rgb, mask, depth=None):
        mask_b = np.asarray(mask, dtype=bool)
        area = int(np.count_nonzero(mask_b))
        if area < self.min_area_px:
            self.reset()
            return
        self._init_area_px = area
        self._last_mask = mask_b.copy()
        if depth is not None:
            valid = mask_b & np.isfinite(depth) & (depth >= 0.05) & (depth <= 5.0)
            self._last_depth_med = float(np.median(depth[valid])) if np.any(valid) else None
        else:
            self._last_depth_med = None

        if self._backend == 'sam2_camera':
            import torch
            with torch.inference_mode():
                self._predictor.load_first_frame(rgb)
                self._predictor.add_new_mask(frame_idx=0, obj_id=1, mask=mask_b.astype(np.uint8))
        self._initialized = True

    def _update_meta_sam2(self, rgb):
        import torch
        with torch.inference_mode():
            _, out_logits = self._predictor.track(rgb)
        logits = out_logits[0, 0] if out_logits.ndim == 4 else out_logits[0]
        if hasattr(logits, 'detach'):
            logits_np = logits.detach().float().cpu().numpy()
        else:
            logits_np = np.asarray(logits, dtype=np.float32)
        h, w = rgb.shape[:2]
        if logits_np.shape != (h, w):
            logits_np = cv2.resize(logits_np, (w, h), interpolation=cv2.INTER_LINEAR)
        mask_b = logits_np > 0.0
        area = int(np.count_nonzero(mask_b))
        if area < self.min_area_px:
            return MaskTrackResult(None, False, 0.0, area, self.backend_name)
        mean_logit = float(logits_np[mask_b].mean())
        score = float(1.0 / (1.0 + np.exp(-np.clip(mean_logit, -10.0, 10.0))))
        present = score >= self.min_score and area <= max(self.min_area_px * 10, int(self._init_area_px * self.max_area_ratio))
        if present:
            self._last_mask = mask_b
        return MaskTrackResult(mask_b if present else None, present, score, area, self.backend_name)

    def _update_ultralytics_sam2(self, rgb, depth=None, hint_mask=None):
        ref_mask = hint_mask if (hint_mask is not None and np.count_nonzero(hint_mask) >= self.min_area_px) else self._last_mask
        if ref_mask is None:
            return MaskTrackResult(None, False, 0.0, 0, self.backend_name)
        bbox, pts, labels = _sample_prompt_points(ref_mask)
        if pts is None:
            return MaskTrackResult(None, False, 0.0, 0, self.backend_name)

        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        kwargs = dict(points=pts.tolist(), labels=labels.tolist(), bboxes=[bbox], verbose=False)
        if self.device is not None:
            kwargs['device'] = self.device
        results = self._predictor.predict(bgr, **kwargs)
        if not results or results[0].masks is None or len(results[0].masks.data) == 0:
            return MaskTrackResult(None, False, 0.0, 0, self.backend_name)

        h, w = rgb.shape[:2]
        raw = results[0].masks.data[0]
        if hasattr(raw, 'cpu'):
            raw = raw.cpu().numpy()
        if raw.shape != (h, w):
            raw = cv2.resize(raw.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)
        mask_b = raw > 0.5

        # Optional depth-layer cleaning to avoid bleeding onto background desk/wall
        if depth is not None and self._last_depth_med is not None:
            d = np.asarray(depth, dtype=np.float32)
            valid = np.isfinite(d) & (d >= 0.05) & (d <= 5.0)
            m_valid = mask_b & valid
            if np.count_nonzero(m_valid) >= 30:
                z_med = float(np.median(d[m_valid]))
                mask_b = mask_b & ((~valid) | (np.abs(d - z_med) <= 0.12))

        area = int(np.count_nonzero(mask_b))
        score = 1.0
        if getattr(results[0], 'boxes', None) is not None and len(results[0].boxes.conf) > 0:
            score = float(results[0].boxes.conf[0].item())
        max_allowed = max(self.min_area_px * 12, int(self._init_area_px * self.max_area_ratio))
        present = (self.min_area_px <= area <= max_allowed) and (score >= self.min_score)
        if present:
            self._last_mask = mask_b
            if depth is not None:
                valid = mask_b & np.isfinite(depth) & (depth >= 0.05) & (depth <= 5.0)
                if np.any(valid):
                    self._last_depth_med = float(np.median(depth[valid]))
        return MaskTrackResult(mask_b if present else None, present, score, area, self.backend_name)

    def update(self, rgb, depth=None, *, hint_mask=None):
        if not self._initialized:
            return MaskTrackResult(None, False, 0.0, 0, self.backend_name)
        try:
            if self._backend == 'sam2_camera':
                return self._update_meta_sam2(rgb)
            return self._update_ultralytics_sam2(rgb, depth=depth, hint_mask=hint_mask)
        except Exception as exc:
            logging.warning('SAM2MaskTracker update failed (%s): %s', type(exc).__name__, exc)
            return MaskTrackResult(None, False, 0.0, 0, self.backend_name)


def create_mask_tracker(mode='none', *, model_path=None, config_name=None, device='auto'):
    mode = str(mode or 'none').lower()
    if mode == 'none':
        return None
    if mode == 'sam2':
        return SAM2MaskTracker(
            model_path=model_path or 'sam2.1_t.pt',
            config_name=config_name,
            device=device,
        )
    raise ValueError(f'Unknown mask tracker mode: {mode!r} (expected none or sam2)')
