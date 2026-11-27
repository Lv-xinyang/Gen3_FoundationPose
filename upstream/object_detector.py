"""Pluggable 2D object detectors for automatic initialization and re-localization.

Includes:
- `RGBDAppearanceDetector` (default, zero extra dependencies): learns the target
  object's CIE Lab appearance model from the initial/tracked mask and proposes
  candidate masks using depth-edge-separated connected components filtered by
  the CAD mesh's known metric 3D diameter.
- `UltralyticsDetector` (optional): wraps YOLO / YOLO-Seg / YOLOE / FastSAM
  when `ultralytics` is installed.
"""
from dataclasses import dataclass
import math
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


class ObjectDetector:
    """Base interface for 2D mask proposal detectors."""

    needs_initial_mask: bool = True

    def update_appearance(self, rgb, depth, mask):
        """Optionally adapt appearance model from a confirmed object mask."""

    def detect(self, rgb, depth, k, *, max_candidates=2):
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


class RGBDAppearanceDetector(ObjectDetector):
    """Zero-dependency RGB-D re-detector using learned Lab appearance + depth edges + 3D size."""

    needs_initial_mask = True

    def __init__(
        self,
        object_diameter_m,
        *,
        min_depth_m=0.10,
        max_depth_m=2.0,
        depth_edge_m=0.035,
        lab_mahalanobis_threshold=3.2,
        min_pixels=150,
        min_size_ratio=0.25,
        max_size_ratio=2.2,
    ):
        self.diameter_m = float(object_diameter_m)
        self.min_depth_m = float(min_depth_m)
        self.max_depth_m = float(max_depth_m)
        self.depth_edge_m = float(depth_edge_m)
        self.lab_threshold = float(lab_mahalanobis_threshold)
        self.min_pixels = int(min_pixels)
        self.min_size_ratio = float(min_size_ratio)
        self.max_size_ratio = float(max_size_ratio)

        # Learned CIE Lab statistics (float32, OpenCV Lab range 0..255)
        self.lab_median = None
        self.lab_scale = None

    def update_appearance(self, rgb, depth, mask, *, ema=0.25):
        """Learn or gently update CIE Lab color distribution inside `mask`."""
        mask_u8 = np.asarray(mask, dtype=np.uint8)
        if mask_u8.ndim != 2 or np.count_nonzero(mask_u8) < 40:
            return
        # Erode slightly to avoid background bleeding at the mask silhouette
        kernel = np.ones((3, 3), np.uint8)
        interior = cv2.erode(mask_u8, kernel, iterations=1) > 0
        if np.count_nonzero(interior) < 30:
            interior = mask_u8 > 0
        valid_depth = np.isfinite(depth) & (depth >= self.min_depth_m) & (depth <= self.max_depth_m)
        sample_mask = interior & valid_depth
        if np.count_nonzero(sample_mask) < 30:
            sample_mask = interior

        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        pixels = lab[sample_mask]
        median = np.median(pixels, axis=0)
        mad = np.median(np.abs(pixels - median), axis=0) * 1.4826
        # Allow broader lightness (L) shift under changing shadows/lighting,
        # while keeping chromaticity (a, b) tighter to reject skin/clutter.
        scale = np.maximum(mad * 2.2, np.array([22.0, 9.0, 9.0], dtype=np.float32))

        if self.lab_median is None:
            self.lab_median = median
            self.lab_scale = scale
        else:
            self.lab_median = (1.0 - ema) * self.lab_median + ema * median
            self.lab_scale = (1.0 - ema) * self.lab_scale + ema * scale

    def detect(self, rgb, depth, k, *, max_candidates=2):
        if self.lab_median is None:
            return []
        depth = np.asarray(depth, dtype=np.float32)
        valid_depth = np.isfinite(depth) & (depth >= self.min_depth_m) & (depth <= self.max_depth_m)
        if np.count_nonzero(valid_depth) < self.min_pixels:
            return []

        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
        norm_diff = (lab - self.lab_median[None, None, :]) / self.lab_scale[None, None, :]
        dist = np.sqrt(np.sum(norm_diff * norm_diff, axis=2))
        fg = valid_depth & (dist <= self.lab_threshold)

        kernel = np.ones((3, 3), np.uint8)
        fg_clean = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_CLOSE, kernel)
        fg_clean = cv2.morphologyEx(fg_clean, cv2.MORPH_OPEN, kernel) > 0

        # Cut BOTH sides of sharp depth jumps AFTER closing so foreground objects
        # never merge with similarly colored backgrounds (e.g. white wall behind white part).
        dx_jump = valid_depth[:, 1:] & valid_depth[:, :-1] & (np.abs(np.diff(depth, axis=1)) > self.depth_edge_m)
        dy_jump = valid_depth[1:, :] & valid_depth[:-1, :] & (np.abs(np.diff(depth, axis=0)) > self.depth_edge_m)
        depth_grad = np.zeros_like(fg_clean, dtype=bool)
        depth_grad[:, 1:] |= dx_jump
        depth_grad[:, :-1] |= dx_jump
        depth_grad[1:, :] |= dy_jump
        depth_grad[:-1, :] |= dy_jump
        fg_cut = (fg_clean & (~depth_grad)).astype(np.uint8)

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(fg_cut, connectivity=4)
        candidates = []
        for label in range(1, num_labels):
            area = int(stats[label, cv2.CC_STAT_AREA])
            if area < self.min_pixels:
                continue
            comp_mask = labels == label
            comp_z = float(np.median(depth[comp_mask & valid_depth]))
            # Recover 1-px cut border only where depth stays consistent with this component
            same_depth = valid_depth & (np.abs(depth - comp_z) <= self.depth_edge_m)
            dilated = (cv2.dilate(comp_mask.astype(np.uint8), kernel, iterations=1) > 0) & fg & same_depth
            geom = _depth_center_and_diag(dilated, depth, k)
            if geom is None:
                continue
            ratio = geom['metric_diag_m'] / max(self.diameter_m, 1e-4)
            if not (self.min_size_ratio <= ratio <= self.max_size_ratio):
                continue

            mean_dist = float(dist[dilated].mean())
            app_score = math.exp(-0.5 * mean_dist)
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
            ))

        candidates.sort(key=lambda c: c.score, reverse=True)
        return candidates[:max_candidates]


class UltralyticsDetector(ObjectDetector):
    """Optional neural detector/segmenter backed by ultralytics (YOLO/YOLOE/FastSAM)."""

    needs_initial_mask = False

    def __init__(self, model_path, *, prompt=None, conf=0.25, object_diameter_m=None):
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError(
                'ultralytics is not installed in the inference environment. '
                'Install it (`pip install ultralytics`) or use `--detector auto`.'
            ) from exc
        self.model = YOLO(str(model_path))
        if prompt and hasattr(self.model, 'set_classes'):
            self.model.set_classes([prompt])
        self.conf = float(conf)
        self.diameter_m = float(object_diameter_m) if object_diameter_m else None

    def detect(self, rgb, depth, k, *, max_candidates=2):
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
                # Box-only detector: keep foreground depth cluster near median depth inside bbox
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
            ))
        candidates.sort(key=lambda c: c.score, reverse=True)
        return candidates[:max_candidates]


def create_detector(mode, object_diameter_m, *, model_path=None, prompt=None, conf=0.25):
    if mode == 'none':
        return None
    if mode == 'auto':
        return RGBDAppearanceDetector(object_diameter_m)
    if mode == 'yolo':
        if not model_path:
            raise ValueError('--detector yolo requires --detector-model <weights.pt>')
        return UltralyticsDetector(model_path, prompt=prompt, conf=conf, object_diameter_m=object_diameter_m)
    raise ValueError(f'Unknown detector mode: {mode!r}')
