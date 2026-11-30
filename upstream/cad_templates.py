"""Multi-view CAD template rendering and visual descriptor matching (CNOS / SAM-6D style).

Zero-training recognition of any CAD mesh (.stl / .obj):
1. Uniformly samples viewpoints on the unit sphere (Fibonacci lattice, default 42 views).
2. Renders centered CAD views via FoundationPose's CUDA `nvdiffrast_render` when
   available, or via a built-in pure-NumPy/OpenCV shaded rasterizer offline.
3. Embeds each rendered template and each live RGB mask crop using either:
   - `DINOv2Embedder` (CNOS standard ViT features on GPU when weights are available), or
   - `GeometricShapeEmbedder` (zero-dependency rotation-invariant silhouette + oriented
     edge-gradient + Lab chromaticity descriptor).
4. Scores live candidate masks by top-K mean cosine similarity against the CAD bank.
"""
import logging
import math
from pathlib import Path

import cv2
import numpy as np


def fibonacci_sphere_poses(n_views=42, distance_m=0.5):
    """Generate `n_views` object-to-camera poses uniformly around the origin (OpenCV axes)."""
    n_views = max(6, int(n_views))
    golden_angle = math.pi * (3.0 - math.sqrt(5.0))
    poses = np.zeros((n_views, 4, 4), dtype=np.float32)
    for i in range(n_views):
        y = 1.0 - (2.0 * (i + 0.5) / n_views)
        radius = math.sqrt(max(0.0, 1.0 - y * y))
        theta = golden_angle * i
        # Camera position in object frame looking toward object origin
        cam_pos = np.array([math.cos(theta) * radius, y, math.sin(theta) * radius], dtype=np.float64)
        cam_pos = cam_pos / max(np.linalg.norm(cam_pos), 1e-8) * float(distance_m)

        # OpenCV camera axes in object frame: +Z points from camera toward object origin
        z_axis = -cam_pos / max(np.linalg.norm(cam_pos), 1e-8)
        up_ref = np.array([0.0, 1.0, 0.0]) if abs(z_axis[1]) < 0.92 else np.array([1.0, 0.0, 0.0])
        x_axis = np.cross(up_ref, z_axis)
        x_axis /= max(np.linalg.norm(x_axis), 1e-8)
        y_axis = np.cross(z_axis, x_axis)
        y_axis /= max(np.linalg.norm(y_axis), 1e-8)

        # R_c_o transforms object points into camera frame (rows are camera axes in object frame)
        R_c_o = np.stack((x_axis, y_axis, z_axis), axis=0)
        t_c_o = -R_c_o @ cam_pos
        poses[i, :3, :3] = R_c_o.astype(np.float32)
        poses[i, :3, 3] = t_c_o.astype(np.float32)
        poses[i, 3, 3] = 1.0
    return poses


def _template_intrinsics(img_size, fov_deg=45.0):
    f = (img_size * 0.5) / math.tan(math.radians(fov_deg * 0.5))
    c = (img_size - 1) * 0.5
    return np.array([[f, 0.0, c], [0.0, f, c], [0.0, 0.0, 1.0]], dtype=np.float32)


def render_triangles_cpu(
    triangles,
    poses,
    *,
    img_size=160,
    mesh_color=(235, 235, 235),
    max_triangles=800,
):
    """Lightweight Lambertian-shaded CPU rasterizer for offline template rendering."""
    tris = np.asarray(triangles, dtype=np.float64)
    if tris.ndim != 3 or tris.shape[1:] != (3, 3) or len(tris) == 0:
        raise ValueError('triangles must be a non-empty (N, 3, 3) array')
    if len(tris) > max_triangles:
        idx = np.linspace(0, len(tris) - 1, max_triangles, dtype=int)
        tris = tris[idx]

    # Center mesh around bounding-box midpoint
    pts_flat = tris.reshape(-1, 3)
    center = 0.5 * (pts_flat.min(axis=0) + pts_flat.max(axis=0))
    tris = tris - center[None, None, :]

    e1 = tris[:, 1] - tris[:, 0]
    e2 = tris[:, 2] - tris[:, 0]
    normals = np.cross(e1, e2)
    n_len = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.divide(normals, np.maximum(n_len, 1e-12))

    base_rgb = np.asarray(mesh_color if mesh_color is not None else (235, 235, 235), dtype=np.float64)
    K = _template_intrinsics(img_size)
    light_dir = np.array([0.2, -0.3, -0.93], dtype=np.float64)
    light_dir /= np.linalg.norm(light_dir)

    rgbs = []
    masks = []
    lo, hi = -img_size, img_size * 2
    for pose in poses:
        R = pose[:3, :3].astype(np.float64)
        t = pose[:3, 3].astype(np.float64)
        verts_cam = np.einsum('ij,nkj->nki', R, tris) + t[None, None, :]
        z_vals = verts_cam[:, :, 2]
        valid = np.all(z_vals > 0.02, axis=1)
        rgb = np.zeros((img_size, img_size, 3), dtype=np.uint8)
        mask = np.zeros((img_size, img_size), dtype=np.uint8)
        if np.any(valid):
            vc = verts_cam[valid]
            nc = (normals[valid] @ R.T)
            mean_z = vc[:, :, 2].mean(axis=1)
            order = np.argsort(-mean_z)
            vc = vc[order]
            nc = nc[order]

            u = np.clip(vc[:, :, 0] * K[0, 0] / vc[:, :, 2] + K[0, 2], lo, hi)
            v = np.clip(vc[:, :, 1] * K[1, 1] / vc[:, :, 2] + K[1, 2], lo, hi)
            # Skip sub-pixel degenerate triangles
            area2 = np.abs((u[:, 1] - u[:, 0]) * (v[:, 2] - v[:, 0]) - (u[:, 2] - u[:, 0]) * (v[:, 1] - v[:, 0]))
            keep = area2 >= 0.5
            polys = np.rint(np.stack((u[keep], v[keep]), axis=2)).astype(np.int32)
            ndotl = np.abs(nc[keep] @ light_dir)
            shade = np.clip(0.35 + 0.65 * ndotl, 0.2, 1.0)
            for poly, s in zip(polys, shade):
                col = tuple(int(round(c)) for c in np.clip(base_rgb * s, 0, 255))
                pts = np.ascontiguousarray(poly, dtype=np.int32)
                cv2.fillPoly(rgb, [pts], col)
                cv2.fillPoly(mask, [pts], 1)
        rgbs.append(rgb)
        masks.append(mask > 0)
    return rgbs, masks


def render_cad_templates(
    *,
    triangles=None,
    diameter_m=None,
    mesh_color=(235, 235, 235),
    estimator=None,
    n_views=42,
    img_size=160,
):
    """Render uniform multi-view CAD templates using CUDA nvdiffrast or CPU fallback."""
    if diameter_m is None and estimator is not None:
        diameter_m = float(getattr(estimator, 'diameter', 0.2))
    if diameter_m is None or diameter_m <= 0:
        raise ValueError('Positive diameter_m is required to render CAD templates')

    # Distance chosen so the CAD object fills ~65% of the 45-deg template canvas
    distance_m = max(0.25, float(diameter_m) * 1.9)
    poses = fibonacci_sphere_poses(n_views=n_views, distance_m=distance_m)

    # Prefer FoundationPose's GPU nvdiffrast renderer when CUDA estimator is available
    if estimator is not None and getattr(estimator, 'mesh_tensors', None) is not None:
        try:
            import torch
            from inference_device import DEVICE
            from Utils import nvdiffrast_render

            if DEVICE == 'cuda':
                import nvdiffrast.torch as dr
                if getattr(estimator, 'glctx', None) is None:
                    estimator.glctx = dr.RasterizeCudaContext()
                K = _template_intrinsics(img_size)
                poses_t = torch.as_tensor(poses, device='cuda', dtype=torch.float32)
                color_t, depth_t, _ = nvdiffrast_render(
                    K=K,
                    H=img_size,
                    W=img_size,
                    ob_in_cams=poses_t,
                    glctx=estimator.glctx,
                    mesh_tensors=estimator.mesh_tensors,
                    mesh=getattr(estimator, 'mesh', None),
                    output_size=(img_size, img_size),
                    use_light=True,
                )
                colors = (color_t.detach().cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
                depths = depth_t.detach().cpu().numpy()
                rgbs = [colors[i] for i in range(len(poses))]
                masks = [(depths[i] > 0.01) for i in range(len(poses))]
                return rgbs, masks
        except Exception as exc:
            logging.warning('GPU template rendering fallback to CPU (%s): %s', type(exc).__name__, exc)

    if triangles is None and estimator is not None and hasattr(estimator, 'mesh_ori'):
        triangles = np.asarray(estimator.mesh_ori.triangles, dtype=np.float64)
    if triangles is None:
        raise ValueError('Either CUDA estimator or mesh triangles must be provided for template rendering')
    return render_triangles_cpu(triangles, poses, img_size=img_size, mesh_color=mesh_color)


def crop_masked_object(rgb, mask, *, out_size=224, pad_ratio=0.12, bg_value=0):
    """Square masked crop centered on the object (standard CNOS preprocessing)."""
    mask_b = np.asarray(mask, dtype=bool)
    ys, xs = np.where(mask_b)
    if len(xs) == 0:
        return (
            np.full((out_size, out_size, 3), bg_value, dtype=np.uint8),
            np.zeros((out_size, out_size), dtype=bool),
        )
    h, w = mask_b.shape
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    side = int(math.ceil(max(x1 - x0, y1 - y0) * (1.0 + 2.0 * pad_ratio)))
    side = max(side, 8)
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)
    sx0 = int(round(cx - side * 0.5))
    sy0 = int(round(cy - side * 0.5))
    sx1 = sx0 + side
    sy1 = sy0 + side

    canvas_rgb = np.full((side, side, 3), bg_value, dtype=np.uint8)
    canvas_mask = np.zeros((side, side), dtype=np.uint8)

    ix0, iy0 = max(0, sx0), max(0, sy0)
    ix1, iy1 = min(w, sx1), min(h, sy1)
    dx0, dy0 = ix0 - sx0, iy0 - sy0
    dx1, dy1 = dx0 + (ix1 - ix0), dy0 + (iy1 - iy0)

    if ix1 > ix0 and iy1 > iy0:
        sub_m = mask_b[iy0:iy1, ix0:ix1]
        sub_rgb = rgb[iy0:iy1, ix0:ix1]
        dst = canvas_rgb[dy0:dy1, dx0:dx1]
        dst[sub_m] = sub_rgb[sub_m]
        canvas_mask[dy0:dy1, dx0:dx1] = sub_m.astype(np.uint8)

    crop_rgb = cv2.resize(canvas_rgb, (out_size, out_size), interpolation=cv2.INTER_AREA)
    crop_mask = cv2.resize(canvas_mask, (out_size, out_size), interpolation=cv2.INTER_NEAREST) > 0
    return crop_rgb, crop_mask


class GeometricShapeEmbedder:
    """Zero-dependency rotation/scale-invariant shape + gradient + chromaticity embedder.

    Combines:
    - Silhouette geometry: normalized Hu moments, compactness, solidity, aspect ratio,
      and principal-axis-aligned radial contour signature (strong on CAD profiles).
    - Oriented edge-gradient histogram aligned to mask principal axis.
    - Mild CIE Lab (a, b) chromaticity cue (lighting-invariant, rejects wildly wrong colors).
    """

    name = 'shape'

    def __init__(self, *, crop_size=128, use_color=True):
        self.crop_size = int(crop_size)
        self.use_color = bool(use_color)

    def _embed_one(self, rgb, mask):
        crop_rgb, crop_mask = crop_masked_object(rgb, mask, out_size=self.crop_size, pad_ratio=0.14)
        mask_u8 = crop_mask.astype(np.uint8) * 255
        area = float(np.count_nonzero(crop_mask))
        if area < 16:
            return np.zeros(7 + 4 + 24 + 18 + 16, dtype=np.float32)

        # 1. Silhouette Hu moments + region shape metrics
        m = cv2.moments(mask_u8, binaryImage=True)
        hu = cv2.HuMoments(m).flatten()
        hu_log = -np.sign(hu) * np.log10(np.maximum(np.abs(hu), 1e-12))
        hu_feat = np.clip(hu_log / 10.0, -1.0, 1.0)

        contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cnt = max(contours, key=cv2.contourArea) if contours else None
        if cnt is not None and len(cnt) >= 5:
            perim = max(float(cv2.arcLength(cnt, True)), 1.0)
            circularity = min(1.0, 4.0 * math.pi * area / (perim * perim))
            hull_area = max(float(cv2.contourArea(cv2.convexHull(cnt))), 1.0)
            solidity = min(1.0, area / hull_area)
            (_, _), (rw, rh), _ = cv2.minAreaRect(cnt)
            r_max = max(rw, rh, 1.0)
            r_min = min(rw, rh)
            aspect = r_min / r_max
            extent = min(1.0, area / max(rw * rh, 1.0))

            # Principal axis angle for rotation-invariant radial & gradient descriptors
            pts = cnt.reshape(-1, 2).astype(np.float64)
            cx = m['m10'] / max(m['m00'], 1e-8)
            cy = m['m01'] / max(m['m00'], 1e-8)
            rel = pts - np.array([[cx, cy]])
            cov = (rel.T @ rel) / max(len(rel), 1)
            eigvals, eigvecs = np.linalg.eigh(cov)
            major = eigvecs[:, 1]
            theta0 = math.atan2(major[1], major[0])

            # 24-bin radial contour signature aligned to major axis (invariant to 180-deg flip via max-bin wrap)
            radii = np.linalg.norm(rel, axis=1)
            r_norm = radii / max(float(np.mean(radii)), 1e-6)
            angles = (np.arctan2(rel[:, 1], rel[:, 0]) - theta0) % (2.0 * math.pi)
            radial_hist = np.zeros(24, dtype=np.float64)
            radial_cnt = np.zeros(24, dtype=np.float64)
            bins = np.clip((angles / (2.0 * math.pi) * 24).astype(int), 0, 23)
            for b, rv in zip(bins, r_norm):
                radial_hist[b] += rv
                radial_cnt[b] += 1.0
            radial_hist = np.divide(radial_hist, np.maximum(radial_cnt, 1.0))
            # Fold 0..pi and pi..2pi symmetrically so major-axis sign ambiguity vanishes
            radial_sym = 0.5 * (radial_hist + np.roll(radial_hist, 12))
        else:
            circularity, solidity, aspect, extent = 0.5, 0.5, 0.5, 0.5
            theta0 = 0.0
            radial_sym = np.ones(24, dtype=np.float64)

        shape_stats = np.array([circularity, solidity, aspect, extent], dtype=np.float64)
        shape_centered = shape_stats - np.array([0.70, 0.88, 0.68, 0.72], dtype=np.float64)
        radial_dev = radial_sym - float(np.mean(radial_sym))
        radial_norm = float(np.linalg.norm(radial_dev))
        radial_feat = radial_dev / max(radial_norm, 0.08)

        # 2. Rotation-aligned oriented edge-gradient histogram inside dilated object region
        gray = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.hypot(gx, gy)
        ang = (np.arctan2(gy, gx) - theta0) % math.pi
        edge_region = cv2.dilate(mask_u8, np.ones((3, 3), np.uint8), iterations=1) > 0
        grad_hist, _ = np.histogram(ang[edge_region], bins=18, range=(0.0, math.pi), weights=mag[edge_region])
        grad_dev = grad_hist - float(np.mean(grad_hist))
        grad_feat = grad_dev / max(float(np.linalg.norm(grad_dev)), 1e-4)

        # 3. Lighting-invariant CIE Lab chromaticity distribution (a, b around neutral 128)
        if self.use_color:
            lab = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2LAB)
            a_hist, _ = np.histogram(lab[:, :, 1][crop_mask], bins=8, range=(64, 192))
            b_hist, _ = np.histogram(lab[:, :, 2][crop_mask], bins=8, range=(64, 192))
            color_raw = np.concatenate((a_hist, b_hist)).astype(np.float64)
            color_dev = color_raw - float(np.mean(color_raw))
            color_feat = color_dev / max(float(np.linalg.norm(color_dev)), 1e-6) * 0.75
        else:
            color_feat = np.zeros(16, dtype=np.float64)

        # Zero-mean block features ensure cosine similarity cleanly separates shapes & colors
        feat = np.concatenate((
            hu_feat * 0.35,
            shape_centered * 2.2,
            radial_feat * 1.4,
            grad_feat * 1.1,
            color_feat,
        )).astype(np.float32)
        norm = float(np.linalg.norm(feat))
        return feat / norm if norm > 1e-8 else feat

    def embed_batch(self, rgbs, masks):
        if not rgbs:
            return np.zeros((0, 69), dtype=np.float32)
        return np.stack([self._embed_one(rgb, mask) for rgb, mask in zip(rgbs, masks)], axis=0)


class DINOv2Embedder:
    """CNOS-style DINOv2 ViT visual descriptor for zero-training CAD template matching."""

    def __init__(
        self,
        model_name='dinov2_vits14',
        *,
        model_path=None,
        device='auto',
        crop_size=224,
        allow_download=True,
    ):
        import torch

        self.name = f'dinov2:{model_name}'
        self.model_name = str(model_name)
        self.crop_size = int(crop_size)
        if device == 'auto':
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = str(device)

        self.model = self._load_model(torch, model_name, model_path, allow_download)
        self.model.eval().to(self.device)
        self._mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        self._std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)

    @staticmethod
    def _load_model(torch, model_name, model_path, allow_download):
        if model_path is not None:
            p = Path(model_path)
            if p.is_dir():
                return torch.hub.load(str(p), model_name, source='local')
            if p.is_file():
                try:
                    return torch.jit.load(str(p), map_location='cpu')
                except Exception:
                    pass
        # Check existing torch.hub cache first so offline runs succeed without network
        hub_dir = Path(torch.hub.get_dir())
        cached_repos = sorted(hub_dir.glob('facebookresearch_dinov2_*'))
        if cached_repos:
            return torch.hub.load(str(cached_repos[-1]), model_name, source='local')
        if not allow_download:
            raise FileNotFoundError(
                f'DINOv2 cache not found under {hub_dir}. '
                'Run with `--descriptor dinov2` when online once to cache weights, '
                'or pass `--descriptor shape` for offline geometric template matching.'
            )
        return torch.hub.load('facebookresearch/dinov2', model_name)

    def embed_batch(self, rgbs, masks, *, batch_size=32):
        import torch

        if not rgbs:
            return np.zeros((0, 384), dtype=np.float32)
        crops = [crop_masked_object(rgb, mask, out_size=self.crop_size, pad_ratio=0.10)[0]
                 for rgb, mask in zip(rgbs, masks)]
        arr = np.stack(crops, axis=0).astype(np.float32) / 255.0  # (N, H, W, 3)
        feats = []
        with torch.no_grad():
            for start in range(0, len(arr), batch_size):
                batch = torch.from_numpy(arr[start:start + batch_size]).permute(0, 3, 1, 2).to(self.device)
                batch = (batch - self._mean) / self._std
                out = self.model(batch)
                if isinstance(out, dict):
                    out = out.get('x_norm_clstoken', next(iter(out.values())))
                out = torch.nn.functional.normalize(out.float(), dim=-1)
                feats.append(out.cpu().numpy())
        return np.concatenate(feats, axis=0).astype(np.float32)


def create_embedder(mode='auto', *, model_name='dinov2_vits14', model_path=None, device='auto'):
    """Create a CAD template visual embedder ('auto', 'dinov2', or 'shape')."""
    mode = str(mode or 'auto').lower()
    if mode == 'shape':
        return GeometricShapeEmbedder()
    if mode == 'dinov2':
        return DINOv2Embedder(
            model_name=model_name, model_path=model_path, device=device, allow_download=True
        )
    if mode == 'auto':
        try:
            return DINOv2Embedder(
                model_name=model_name, model_path=model_path, device=device, allow_download=False
            )
        except Exception:
            return GeometricShapeEmbedder()
    raise ValueError(f'Unknown descriptor mode: {mode!r} (expected auto, dinov2, or shape)')


class CADTemplateBank:
    """Pre-rendered multi-view CAD template bank with top-K cosine similarity scoring."""

    def __init__(self, templates_rgb, templates_mask, embedder):
        if not templates_rgb or len(templates_rgb) != len(templates_mask):
            raise ValueError('templates_rgb and templates_mask must be non-empty and same length')
        self.embedder = embedder
        self.templates_rgb = list(templates_rgb)
        self.templates_mask = [np.asarray(m, dtype=bool) for m in templates_mask]
        self.embeddings = np.asarray(
            self.embedder.embed_batch(self.templates_rgb, self.templates_mask),
            dtype=np.float32,
        )

    @property
    def descriptor_name(self):
        return getattr(self.embedder, 'name', type(self.embedder).__name__)

    @classmethod
    def from_cad(
        cls,
        *,
        triangles=None,
        diameter_m=None,
        mesh_color=(235, 235, 235),
        estimator=None,
        descriptor='auto',
        descriptor_model=None,
        n_views=42,
        img_size=160,
        device='auto',
    ):
        rgbs, masks = render_cad_templates(
            triangles=triangles,
            diameter_m=diameter_m,
            mesh_color=mesh_color,
            estimator=estimator,
            n_views=n_views,
            img_size=img_size,
        )
        embedder = create_embedder(descriptor, model_path=descriptor_model, device=device)
        return cls(rgbs, masks, embedder)

    def score_candidates(self, rgb, masks, *, top_k=5):
        """Return CNOS top-K mean cosine similarity in [0, 1] for each candidate mask."""
        if not masks:
            return np.zeros((0,), dtype=np.float32)
        feats = np.asarray(self.embedder.embed_batch([rgb] * len(masks), masks), dtype=np.float32)
        sims = feats @ self.embeddings.T  # (M, N_views)
        k = max(1, min(int(top_k), sims.shape[1]))
        top_sims = np.sort(sims, axis=1)[:, -k:]
        scores = np.clip(top_sims.mean(axis=1), 0.0, 1.0)
        return scores.astype(np.float32)

    def score_candidate(self, rgb, mask, *, top_k=5):
        return float(self.score_candidates(rgb, [mask], top_k=top_k)[0])
