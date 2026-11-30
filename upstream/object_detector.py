"""Pluggable 2D object detectors for arbitrary-position cold-start and re-localization.

Detector modes:
- `cad` (zero-training, zero-extra-dependency cold-start):
  Full-frame RGB-D foreground proposals + 3D CAD metric size filter + multi-view
  CAD template matching (`CADTemplateBank`) + optional post-lock appearance boost.
- `sam` (CNOS / SAM-6D zero-training pipeline):
  FastSAM / SAM2 full-frame mask proposals + depth-layer cleaning + 3D CAD metric
  size filter + multi-view CAD template matching (DINOv2 or geometric shape).
- `yolo` (optional supervised/open-vocabulary detector):
  YOLO / YOLO-Seg / YOLOE via `ultralytics`.
- `auto` (legacy post-init RGB-D appearance detector, requires initial mask):
  Learned CIE Lab + 2D chromaticity histogram + depth-jump cutting + depth fallback.
"""
from dataclasses import dataclass
import logging
import math
from pathlib import Path
import cv2
import numpy as np


@dataclass
class DetectionCandidate:
    mask: np.ndarray          # (H, W) bool
    bbox_xyxy: tuple[int, int, int, int]
    score: float
    center_3d_m: np.ndarray   # (3,) float64 in camera frame
    median_depth_m: float
    metric_diag_m: float
    source: str = 'appearance'
    template_score: float | None = None


class ObjectDetector:
    """Base interface for 2D mask proposal detectors."""

    needs_initial_mask: bool = True

    def update_appearance(self, rgb, depth, mask):
        """Optionally adapt appearance model from a confirmed object mask."""

    def detect(self, rgb, depth, k, *, max_candidates=4):
        raise NotImplementedError


def _depth_center_and_diag(mask, depth, k):
    """Estimate 3D center and metric 2D diagonal of a binary mask."""
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None
    valid = mask & np.isfinite(depth) & (depth >= 0.05) & (depth <= 5.0)
    if np.count_nonzero(valid) < 10:
        return None
    z_vals = depth[valid]
    z_med = float(np.median(z_vals))
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    uc = (x0 + x1) / 2.0
    vc = (y0 + y1) / 2.0
    center = (np.linalg.inv(np.asarray(k, dtype=np.float64)) @ np.array([uc, vc, 1.0])) * z_med
    fx = float(k[0, 0])
    fy = float(k[1, 1])
    w_m = (x1 - x0 + 1) * z_med / fx
    h_m = (y1 - y0 + 1) * z_med / fy
    diag_m = math.hypot(w_m, h_m)
    iqr_m = float(np.percentile(z_vals, 75) - np.percentile(z_vals, 25))
    return dict(
        bbox=(x0, y0, x1 + 1, y1 + 1),
        center_3d_m=center,
        median_depth_m=z_med,
        metric_diag_m=diag_m,
        depth_iqr_m=iqr_m,
    )


def _depth_jump_mask(depth, valid_depth, edge_m):
    dx_jump = valid_depth[:, 1:] & valid_depth[:, :-1] & (np.abs(np.diff(depth, axis=1)) > edge_m)
    dy_jump = valid_depth[1:, :] & valid_depth[:-1, :] & (np.abs(np.diff(depth, axis=0)) > edge_m)
    grad = np.zeros_like(valid_depth, dtype=bool)
    grad[:, 1:] |= dx_jump
    grad[:, :-1] |= dx_jump
    grad[1:, :] |= dy_jump
    grad[:-1, :] |= dy_jump
    return grad


def _mask_iou(a, b):
    inter = np.count_nonzero(a & b)
    if inter == 0:
        return 0.0
    union = np.count_nonzero(a | b)
    return inter / max(1, union)


def _deduplicate_candidates(candidates, *, iou_threshold=0.65):
    """Non-maximum suppression over binary masks, preserving highest-scoring candidate."""
    ordered = sorted(candidates, key=lambda c: c.score, reverse=True)
    kept = []
    for cand in ordered:
        if all(_mask_iou(cand.mask, prev.mask) < iou_threshold for prev in kept):
            kept.append(cand)
    return kept


class RGBDAppearanceDetector(ObjectDetector):
    """Zero-dependency full-frame RGB-D detector supporting arbitrary position & lighting."""

    needs_initial_mask = True

    def __init__(
        self,
        object_diameter_m,
        *,
        min_depth_m=0.10,
        max_depth_m=2.0,
        depth_edge_m=0.035,
        lab_mahalanobis_threshold=3.0,
        min_pixels=150,
        min_size_ratio=0.25,
        max_size_ratio=2.2,
        enable_depth_fallback=True,
    ):
        self.diameter_m = float(object_diameter_m)
        self.min_depth_m = float(min_depth_m)
        self.max_depth_m = float(max_depth_m)
        self.depth_edge_m = float(depth_edge_m)
        self.lab_threshold = float(lab_mahalanobis_threshold)
        self.min_pixels = int(min_pixels)
        self.min_size_ratio = float(min_size_ratio)
        self.max_size_ratio = float(max_size_ratio)
        self.enable_depth_fallback = bool(enable_depth_fallback)

        self.lab_median = None
        self.lab_scale = None
        self.ab_hist = None

    def update_appearance(self, rgb, depth, mask, *, ema=0.25):
        """Learn or adapt CIE Lab statistics + (a, b) chromaticity histogram."""
        mask_u8 = np.asarray(mask, dtype=np.uint8)
        if mask_u8.ndim != 2 or np.count_nonzero(mask_u8) < 40:
            return
        kernel = np.ones((3, 3), np.uint8)
        interior = cv2.erode(mask_u8, kernel, iterations=1) > 0
        if np.count_nonzero(interior) < 30:
            interior = mask_u8 > 0
        valid_depth = np.isfinite(depth) & (depth >= self.min_depth_m) & (depth <= self.max_depth_m)
        sample_mask = interior & valid_depth
        if np.count_nonzero(sample_mask) < 30:
            sample_mask = interior

        lab_u8 = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
        lab = lab_u8.astype(np.float32)
        pixels = lab[sample_mask]
        median = np.median(pixels, axis=0)
        mad = np.median(np.abs(pixels - median), axis=0) * 1.4826
        # Generous lightness (L) floor tolerates shadow/angle shifts across the workspace,
        # while tighter chromaticity (a, b) rejects skin tones and colored clutter.
        scale = np.maximum(
            mad * np.array([3.0, 2.2, 2.2], dtype=np.float32),
            np.array([40.0, 6.5, 6.5], dtype=np.float32),
        )

        hist = cv2.calcHist([lab_u8], [1, 2], sample_mask.astype(np.uint8), [64, 64], [0, 256, 0, 256])
        hist = cv2.GaussianBlur(hist, (3, 3), 0.6)
        if hist.max() > 0:
            hist = hist / hist.max()

        if self.lab_median is None:
            self.lab_median = median
            self.lab_scale = scale
            self.ab_hist = hist
        else:
            self.lab_median = (1.0 - ema) * self.lab_median + ema * median
            self.lab_scale = (1.0 - ema) * self.lab_scale + ema * scale
            self.ab_hist = (1.0 - ema) * self.ab_hist + ema * hist

    def _extract_components(self, fg, valid_depth, depth, depth_grad, k, *, dist_map=None, source='appearance'):
        kernel = np.ones((3, 3), np.uint8)
        fg_clean = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
        fg_clean = cv2.morphologyEx(fg_clean, cv2.MORPH_OPEN, kernel) > 0
        fg_cut = (fg_clean & (~depth_grad)).astype(np.uint8)

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(fg_cut, connectivity=4)
        candidates = []
        for label in range(1, num_labels):
            area = int(stats[label, cv2.CC_STAT_AREA])
            if area < self.min_pixels:
                continue
            comp_mask = labels == label
            comp_z = float(np.median(depth[comp_mask & valid_depth]))
            same_depth = valid_depth & (np.abs(depth - comp_z) <= self.depth_edge_m)
            dilated = (cv2.dilate(comp_mask.astype(np.uint8), kernel, iterations=1) > 0) & fg & same_depth
            geom = _depth_center_and_diag(dilated, depth, k)
            if geom is None:
                continue
            ratio = geom['metric_diag_m'] / max(self.diameter_m, 1e-4)
            if not (self.min_size_ratio <= ratio <= self.max_size_ratio):
                continue

            if dist_map is not None:
                app_score = math.exp(-0.45 * float(dist_map[dilated].mean()))
            else:
                app_score = 0.35
            size_score = math.exp(-abs(ratio - 0.85) / 0.65)
            compact_score = math.exp(-geom['depth_iqr_m'] / max(self.diameter_m, 0.05))
            score = app_score * size_score * (0.5 + 0.5 * compact_score)
            candidates.append(DetectionCandidate(
                mask=dilated,
                bbox_xyxy=geom['bbox'],
                score=float(score),
                center_3d_m=geom['center_3d_m'],
                median_depth_m=geom['median_depth_m'],
                metric_diag_m=geom['metric_diag_m'],
                source=source,
            ))
        return candidates

    def detect(self, rgb, depth, k, *, max_candidates=4):
        depth = np.asarray(depth, dtype=np.float32)
        valid_depth = np.isfinite(depth) & (depth >= self.min_depth_m) & (depth <= self.max_depth_m)
        if np.count_nonzero(valid_depth) < self.min_pixels:
            return []

        depth_grad = _depth_jump_mask(depth, valid_depth, self.depth_edge_m)
        candidates = []

        if self.lab_median is not None:
            lab_u8 = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
            lab = lab_u8.astype(np.float32)
            norm_diff = (lab - self.lab_median[None, None, :]) / self.lab_scale[None, None, :]
            dist = np.sqrt(np.sum(norm_diff * norm_diff, axis=2))
            ab_prob = cv2.calcBackProject([lab_u8], [1, 2], self.ab_hist, [0, 256, 0, 256], 1.0)
            l_gate = np.abs(lab[:, :, 0] - self.lab_median[0]) <= max(self.lab_scale[0] * 3.0, 95.0)
            fg = valid_depth & ((dist <= self.lab_threshold) | ((ab_prob >= 0.35) & l_gate))
            candidates = self._extract_components(
                fg, valid_depth, depth, depth_grad, k, dist_map=dist, source='appearance'
            )

        if not candidates and self.enable_depth_fallback:
            z_valid = depth[valid_depth]
            bg_cut = min(self.max_depth_m, float(np.percentile(z_valid, 85)) - 0.04)
            fg_depth = valid_depth & (depth <= max(bg_cut, self.min_depth_m + 0.1))
            candidates = self._extract_components(
                fg_depth, valid_depth, depth, depth_grad, k, dist_map=None, source='depth_fallback'
            )

        candidates.sort(key=lambda c: c.score, reverse=True)
        return candidates[:max_candidates]


class RGBDForegroundProposer:
    """Zero-dependency class-agnostic foreground mask proposer using RGB-D depth discontinuities."""

    source_name = 'rgbd_fg'

    def __init__(
        self,
        object_diameter_m,
        *,
        min_depth_m=0.10,
        max_depth_m=2.0,
        depth_edge_m=0.035,
        min_pixels=150,
        min_size_ratio=0.25,
        max_size_ratio=2.2,
    ):
        self.diameter_m = float(object_diameter_m)
        self.min_depth_m = float(min_depth_m)
        self.max_depth_m = float(max_depth_m)
        self.depth_edge_m = float(depth_edge_m)
        self.min_pixels = int(min_pixels)
        self.min_size_ratio = float(min_size_ratio)
        self.max_size_ratio = float(max_size_ratio)

    def propose(self, rgb, depth, k, *, max_proposals=12):
        depth = np.asarray(depth, dtype=np.float32)
        valid_depth = np.isfinite(depth) & (depth >= self.min_depth_m) & (depth <= self.max_depth_m)
        if np.count_nonzero(valid_depth) < self.min_pixels:
            return []

        depth_grad = _depth_jump_mask(depth, valid_depth, self.depth_edge_m)
        z_valid = depth[valid_depth]
        bg_cut = min(self.max_depth_m, float(np.percentile(z_valid, 85)) - 0.04)
        fg = valid_depth & (depth <= max(bg_cut, self.min_depth_m + 0.1))

        kernel = np.ones((3, 3), np.uint8)
        fg_clean = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
        fg_clean = cv2.morphologyEx(fg_clean, cv2.MORPH_OPEN, kernel) > 0
        fg_cut = (fg_clean & (~depth_grad)).astype(np.uint8)

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(fg_cut, connectivity=4)
        proposals = []
        for label in range(1, num_labels):
            area = int(stats[label, cv2.CC_STAT_AREA])
            if area < self.min_pixels:
                continue
            comp_mask = labels == label
            comp_z = float(np.median(depth[comp_mask & valid_depth]))
            same_depth = valid_depth & (np.abs(depth - comp_z) <= max(self.depth_edge_m, self.diameter_m * 0.45))
            dilated = (cv2.dilate(comp_mask.astype(np.uint8), kernel, iterations=1) > 0) & fg & same_depth
            geom = _depth_center_and_diag(dilated, depth, k)
            if geom is None:
                continue
            ratio = geom['metric_diag_m'] / max(self.diameter_m, 1e-4)
            if not (self.min_size_ratio <= ratio <= self.max_size_ratio):
                continue
            size_score = math.exp(-abs(ratio - 0.85) / 0.65)
            compact_score = math.exp(-geom['depth_iqr_m'] / max(self.diameter_m, 0.05))
            proposals.append(DetectionCandidate(
                mask=dilated,
                bbox_xyxy=geom['bbox'],
                score=float(size_score * (0.5 + 0.5 * compact_score)),
                center_3d_m=geom['center_3d_m'],
                median_depth_m=geom['median_depth_m'],
                metric_diag_m=geom['metric_diag_m'],
                source=self.source_name,
            ))

        return _deduplicate_candidates(proposals)[:max_proposals]


class UltralyticsSAMProposer:
    """Class-agnostic FastSAM / SAM / SAM2 full-frame mask proposer with 3D metric filtering."""

    source_name = 'sam'

    def __init__(
        self,
        model_path='FastSAM-s.pt',
        object_diameter_m=0.2,
        *,
        conf=0.35,
        iou=0.7,
        imgsz=640,
        device=None,
        min_depth_m=0.10,
        max_depth_m=2.5,
        min_pixels=120,
        min_size_ratio=0.25,
        max_size_ratio=2.2,
    ):
        try:
            from ultralytics import FastSAM, SAM
        except ImportError as exc:
            raise RuntimeError(
                'ultralytics is not installed in the inference environment. '
                'Install it (`pip install ultralytics`) for `--detector sam`, '
                'or use `--detector cad` for zero-dependency RGB-D + CAD template cold-start.'
            ) from exc

        model_str = str(model_path or 'FastSAM-s.pt')
        self.is_fastsam = 'fastsam' in Path(model_str).name.lower()
        self.model = FastSAM(model_str) if self.is_fastsam else SAM(model_str)
        self.diameter_m = float(object_diameter_m)
        self.conf = float(conf)
        self.iou = float(iou)
        self.imgsz = int(imgsz)
        self.device = device
        self.min_depth_m = float(min_depth_m)
        self.max_depth_m = float(max_depth_m)
        self.min_pixels = int(min_pixels)
        self.min_size_ratio = float(min_size_ratio)
        self.max_size_ratio = float(max_size_ratio)

    def propose(self, rgb, depth, k, *, max_proposals=16):
        depth = np.asarray(depth, dtype=np.float32)
        h, w = rgb.shape[:2]
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        kwargs = dict(verbose=False)
        if self.device is not None:
            kwargs['device'] = self.device
        if self.is_fastsam:
            kwargs.update(retina_masks=True, imgsz=self.imgsz, conf=self.conf, iou=self.iou)
        results = self.model.predict(bgr, **kwargs)
        if not results or results[0].masks is None:
            return []

        raw_masks = results[0].masks.data
        if hasattr(raw_masks, 'cpu'):
            raw_masks = raw_masks.cpu().numpy()

        valid_depth = np.isfinite(depth) & (depth >= self.min_depth_m) & (depth <= self.max_depth_m)
        depth_band = max(0.05, self.diameter_m * 0.65)
        proposals = []
        for idx in range(len(raw_masks)):
            m = raw_masks[idx]
            if m.shape != (h, w):
                m = cv2.resize(m.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)
            mask = m > 0.5
            if np.count_nonzero(mask) < self.min_pixels:
                continue
            # Clean mask to its dominant depth layer so background bleed doesn't corrupt pose init
            m_valid = mask & valid_depth
            if np.count_nonzero(m_valid) < self.min_pixels // 2:
                continue
            z_med = float(np.median(depth[m_valid]))
            clean = mask & ((~valid_depth) | (np.abs(depth - z_med) <= depth_band))
            if np.count_nonzero(clean) < self.min_pixels:
                continue
            geom = _depth_center_and_diag(clean, depth, k)
            if geom is None:
                continue
            ratio = geom['metric_diag_m'] / max(self.diameter_m, 1e-4)
            if not (self.min_size_ratio <= ratio <= self.max_size_ratio):
                continue
            size_score = math.exp(-abs(ratio - 0.85) / 0.65)
            compact_score = math.exp(-geom['depth_iqr_m'] / max(self.diameter_m, 0.05))
            proposals.append(DetectionCandidate(
                mask=clean,
                bbox_xyxy=geom['bbox'],
                score=float(size_score * (0.5 + 0.5 * compact_score)),
                center_3d_m=geom['center_3d_m'],
                median_depth_m=geom['median_depth_m'],
                metric_diag_m=geom['metric_diag_m'],
                source=self.source_name,
            ))

        return _deduplicate_candidates(proposals)[:max_proposals]


class CADTemplateDetector(ObjectDetector):
    """Zero-training CAD-driven detector: class-agnostic mask proposals + CAD template matching.

    Works from cold start (`needs_initial_mask = False`) at arbitrary position & orientation.
    Once locked on, optionally adapts an appearance helper to further accelerate recovery.
    """

    needs_initial_mask = False

    def __init__(
        self,
        proposer,
        template_bank,
        object_diameter_m,
        *,
        min_template_score=0.20,
        top_k_views=5,
        enable_appearance_boost=True,
    ):
        self.proposer = proposer
        self.template_bank = template_bank
        self.diameter_m = float(object_diameter_m)
        self.min_template_score = float(min_template_score)
        self.top_k_views = int(top_k_views)
        self._appearance = (
            RGBDAppearanceDetector(object_diameter_m, enable_depth_fallback=False)
            if enable_appearance_boost else None
        )

    def update_appearance(self, rgb, depth, mask):
        if self._appearance is not None:
            self._appearance.update_appearance(rgb, depth, mask)

    def detect(self, rgb, depth, k, *, max_candidates=5):
        proposals = list(self.proposer.propose(rgb, depth, k, max_proposals=16))
        if self._appearance is not None and self._appearance.lab_median is not None:
            app_cands = self._appearance.detect(rgb, depth, k, max_candidates=4)
            proposals.extend(app_cands)

        proposals = _deduplicate_candidates(proposals, iou_threshold=0.65)
        if not proposals:
            return []

        if self.template_bank is not None:
            t_scores = self.template_bank.score_candidates(
                rgb, [c.mask for c in proposals], top_k=self.top_k_views
            )
        else:
            t_scores = np.ones(len(proposals), dtype=np.float32)

        ranked = []
        for cand, t_sim in zip(proposals, t_scores):
            t_sim_f = float(t_sim)
            if t_sim_f < self.min_template_score:
                continue
            # Combine CAD template similarity (dominant) with 3D geometric size prior
            geom_prior = max(0.15, min(1.0, float(cand.score)))
            app_bonus = 1.15 if cand.source == 'appearance' else 1.0
            combined = (0.72 * t_sim_f + 0.28 * geom_prior) * app_bonus
            ranked.append(DetectionCandidate(
                mask=cand.mask,
                bbox_xyxy=cand.bbox_xyxy,
                score=float(combined),
                center_3d_m=cand.center_3d_m,
                median_depth_m=cand.median_depth_m,
                metric_diag_m=cand.metric_diag_m,
                source=f'{cand.source}+cad',
                template_score=t_sim_f,
            ))

        ranked.sort(key=lambda c: c.score, reverse=True)
        return ranked[:max_candidates]


class UltralyticsDetector(ObjectDetector):
    """Optional neural detector/segmenter backed by ultralytics (YOLO/YOLO-Seg/YOLOE)."""

    needs_initial_mask = False

    def __init__(self, model_path, *, prompt=None, conf=0.25, object_diameter_m=None):
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError(
                'ultralytics is not installed in the inference environment. '
                'Install it (`pip install ultralytics`) or use `--detector cad`.'
            ) from exc
        self.model = YOLO(str(model_path))
        if prompt and hasattr(self.model, 'set_classes'):
            self.model.set_classes([prompt])
        self.conf = float(conf)
        self.diameter_m = float(object_diameter_m) if object_diameter_m else None

    def detect(self, rgb, depth, k, *, max_candidates=4):
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        results = self.model.predict(bgr, conf=self.conf, verbose=False)
        if not results:
            return []
        res = results[0]
        h, w = rgb.shape[:2]
        candidates = []
        boxes = res.boxes
        masks = res.masks
        if boxes is None or len(boxes) == 0:
            return []
        for idx in range(len(boxes)):
            score = float(boxes.conf[idx].item())
            x0, y0, x1, y1 = [int(round(v)) for v in boxes.xyxy[idx].tolist()]
            x0, y0 = max(0, x0), max(0, y0)
            x1, y1 = min(w, x1), min(h, y1)
            if x1 - x0 < 6 or y1 - y0 < 6:
                continue
            if masks is not None and idx < len(masks.data):
                raw_m = masks.data[idx].cpu().numpy()
                mask = cv2.resize(raw_m, (w, h), interpolation=cv2.INTER_NEAREST) > 0.5
            else:
                mask = np.zeros((h, w), dtype=bool)
                roi_d = depth[y0:y1, x0:x1]
                valid = np.isfinite(roi_d) & (roi_d >= 0.05) & (roi_d <= 5.0)
                if np.count_nonzero(valid) < 15:
                    continue
                med = float(np.median(roi_d[valid]))
                tol = max(0.05, self.diameter_m * 0.75) if self.diameter_m else 0.15
                mask[y0:y1, x0:x1] = valid & (np.abs(roi_d - med) <= tol)
            geom = _depth_center_and_diag(mask, depth, k)
            if geom is None:
                continue
            candidates.append(DetectionCandidate(
                mask=mask,
                bbox_xyxy=(x0, y0, x1, y1),
                score=score,
                center_3d_m=geom['center_3d_m'],
                median_depth_m=geom['median_depth_m'],
                metric_diag_m=geom['metric_diag_m'],
                source='yolo',
            ))
        candidates.sort(key=lambda c: c.score, reverse=True)
        return candidates[:max_candidates]


def create_detector(
    mode,
    object_diameter_m,
    *,
    model_path=None,
    prompt=None,
    conf=0.25,
    template_bank=None,
    mesh_triangles=None,
    mesh_color=(235, 235, 235),
    estimator=None,
    descriptor='auto',
    descriptor_model=None,
    device='auto',
):
    if mode == 'none':
        return None
    if mode == 'auto':
        return RGBDAppearanceDetector(object_diameter_m)
    if mode in ('cad', 'sam'):
        if template_bank is None and (mesh_triangles is not None or estimator is not None):
            from cad_templates import CADTemplateBank

            template_bank = CADTemplateBank.from_cad(
                triangles=mesh_triangles,
                diameter_m=object_diameter_m,
                mesh_color=mesh_color,
                estimator=estimator,
                descriptor=descriptor,
                descriptor_model=descriptor_model,
                device=device,
            )
            logging.info('CAD template bank ready (%d views, descriptor=%s).',
                         len(template_bank.templates_rgb), template_bank.descriptor_name)
        if mode == 'cad':
            proposer = RGBDForegroundProposer(object_diameter_m)
        else:
            proposer = UltralyticsSAMProposer(
                model_path=model_path or 'FastSAM-s.pt',
                object_diameter_m=object_diameter_m,
                conf=max(0.2, float(conf)),
                device=None if device == 'auto' else device,
            )
        return CADTemplateDetector(proposer, template_bank, object_diameter_m)
    if mode == 'yolo':
        if not model_path:
            raise ValueError('--detector yolo requires --detector-model <weights.pt>')
        return UltralyticsDetector(model_path, prompt=prompt, conf=conf, object_diameter_m=object_diameter_m)
    raise ValueError(f'Unknown detector mode: {mode!r} (expected cad, sam, yolo, auto, or none)')
