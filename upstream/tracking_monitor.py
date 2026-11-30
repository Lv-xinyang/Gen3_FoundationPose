"""Fast tracking quality monitor using CAD silhouette visibility and depth consistency.

Evaluates whether a predicted 6D pose still matches the live RGB-D observation
using:
1. 3D bounding-box visibility in the camera image;
2. Sparse ray-casting against the CAD mesh compared to measured RGB-D depth.

Runs on CPU (NumPy) in ~1-3 ms per frame with no CUDA dependency, making it
usable both on DGX Spark and in offline unit tests.
"""
from itertools import product
import numpy as np

from surface_depth import ray_depth


def _select_representative_triangles(triangles, max_triangles=1000):
    """Keep all triangles if small, else keep the largest-area triangles."""
    tris = np.asarray(triangles, dtype=np.float64)
    if tris.ndim != 3 or tris.shape[1:] != (3, 3) or not len(tris):
        raise ValueError('triangles must be a non-empty (N, 3, 3) array')
    if len(tris) <= max_triangles:
        return tris
    areas = 0.5 * np.linalg.norm(
        np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1
    )
    top_idx = np.argpartition(areas, -max_triangles)[-max_triangles:]
    return tris[top_idx]


def project_cad_mask(pose, k, image_size, triangles, scale_factor=1):
    """Rasterize a fast convex/triangle silhouette mask in image coordinates."""
    import cv2
    w, h = int(image_size[0]), int(image_size[1])
    pose = np.asarray(pose, dtype=np.float64)
    k = np.asarray(k, dtype=np.float64)
    pts = triangles.reshape(-1, 3) @ pose[:3, :3].T + pose[:3, 3]
    front = pts[:, 2] > 1e-4
    if not np.any(front):
        return np.zeros((h, w), dtype=bool)
    uv = (pts[front] @ k.T)
    uv = uv[:, :2] / uv[:, 2:3]
    valid = np.isfinite(uv).all(axis=1)
    uv = uv[valid]
    if len(uv) < 3:
        return np.zeros((h, w), dtype=bool)
    hull = cv2.convexHull(np.rint(uv / scale_factor).astype(np.int32))
    mh, mw = max(1, h // scale_factor), max(1, w // scale_factor)
    mask = np.zeros((mh, mw), dtype=np.uint8)
    cv2.fillConvexPoly(mask, hull, 1)
    if scale_factor > 1:
        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
    return mask > 0


class TrackingMonitor:
    """Assess per-frame 6D pose quality against live depth and image bounds."""

    def __init__(
        self,
        mesh_triangles,
        bounds,
        box_to_object=None,
        *,
        min_visible_fraction=0.20,
        depth_tolerance_m=0.03,
        min_depth_inlier_fraction=0.30,
        min_depth_valid_fraction=0.20,
        min_cad_hits=10,
        grid_size=9,
        max_triangles=1000,
    ):
        self.triangles = _select_representative_triangles(mesh_triangles, max_triangles=max_triangles)
        self.bounds = np.asarray(bounds, dtype=np.float64)
        if self.bounds.shape != (2, 3) or np.any(self.bounds[1] <= self.bounds[0]):
            raise ValueError('bounds must be (2, 3) increasing min/max coordinates')
        self.box_to_object = np.eye(4, dtype=np.float64) if box_to_object is None else np.asarray(box_to_object, dtype=np.float64)
        self.corners_local = np.array(list(product(*zip(self.bounds[0], self.bounds[1]))), dtype=np.float64)
        self.center_local = self.bounds.mean(axis=0)
        self.min_visible_fraction = float(min_visible_fraction)
        self.depth_tolerance_m = float(depth_tolerance_m)
        self.min_depth_inlier_fraction = float(min_depth_inlier_fraction)
        self.min_depth_valid_fraction = float(min_depth_valid_fraction)
        self.min_cad_hits = int(min_cad_hits)
        self.grid_size = int(grid_size)

    def assess(self, pose, depth, k):
        """Evaluate whether `pose` (T_C_O) is consistent with `depth` and camera `k`."""
        pose = np.asarray(pose, dtype=np.float64)
        depth = np.asarray(depth, dtype=np.float64)
        k = np.asarray(k, dtype=np.float64)
        h, w = depth.shape[:2]

        result = dict(
            passed=False,
            reason='INVALID_POSE',
            visible_fraction=0.0,
            center_in_view=False,
            center_z_m=0.0,
            cad_hits=0,
            depth_valid_fraction=0.0,
            depth_inlier_fraction=0.0,
            occluded_fraction=0.0,
            behind_fraction=0.0,
            partially_occluded=False,
            median_depth_error_m=None,
            roi_px=None,
        )
        if pose.shape != (4, 4) or not np.isfinite(pose).all():
            return result

        box_tf = pose @ self.box_to_object
        center = box_tf[:3, :3] @ self.center_local + box_tf[:3, 3]
        result['center_z_m'] = float(center[2])
        if center[2] <= 0.02:
            result['reason'] = 'OBJECT_BEHIND_CAMERA'
            return result

        corners = self.corners_local @ box_tf[:3, :3].T + box_tf[:3, 3]
        if np.min(corners[:, 2]) <= 0.01:
            result['reason'] = 'BOX_CROSSES_CAMERA_PLANE'
            return result

        proj = corners @ k.T
        px = proj[:, :2] / proj[:, 2:3]
        if not np.isfinite(px).all():
            return result
        lower, upper = px.min(axis=0), px.max(axis=0)
        span = upper - lower
        overlap = np.maximum(0.0, np.minimum(upper, [w - 1, h - 1]) - np.maximum(lower, [0.0, 0.0]))
        visible_fraction = float(np.prod(np.divide(overlap, span, out=np.zeros(2), where=span > 0)))
        result['visible_fraction'] = visible_fraction

        center_px = (k @ center)[:2] / center[2]
        center_in_view = bool(0 <= center_px[0] < w and 0 <= center_px[1] < h)
        result['center_in_view'] = center_in_view

        if visible_fraction < self.min_visible_fraction:
            result['reason'] = 'OBJECT_OUT_OF_VIEW'
            return result

        x0 = max(0, int(np.floor(lower[0])))
        y0 = max(0, int(np.floor(lower[1])))
        x1 = min(w - 1, int(np.ceil(upper[0])))
        y1 = min(h - 1, int(np.ceil(upper[1])))
        result['roi_px'] = [x0, y0, x1 + 1, y1 + 1]
        if x1 - x0 < 4 or y1 - y0 < 4:
            result['reason'] = 'PROJECTED_BOX_TOO_SMALL'
            return result

        # Sample a grid of rays inside the visible projected bounding box
        xs, ys = np.meshgrid(
            np.rint(np.linspace(x0, x1, self.grid_size)).astype(int),
            np.rint(np.linspace(y0, y1, self.grid_size)).astype(int),
        )
        u_flat, v_flat = xs.ravel(), ys.ravel()
        rays = np.column_stack((u_flat, v_flat, np.ones(u_flat.size))) @ np.linalg.inv(k).T

        tri = self.triangles @ pose[:3, :3].T + pose[:3, 3]
        front_tri = tri[:, :, 2].min(axis=1) > 0.01
        tri = tri[front_tri]
        if not len(tri):
            result['reason'] = 'NO_VISIBLE_CAD_TRIANGLES'
            return result

        # Cull triangles outside the visible ROI
        tri_proj = tri @ k.T
        tri_px = tri_proj[:, :, :2] / tri_proj[:, :, 2:3]
        t_low, t_high = tri_px.min(axis=1), tri_px.max(axis=1)
        keep = (t_high[:, 0] >= x0) & (t_low[:, 0] <= x1) & (t_high[:, 1] >= y0) & (t_low[:, 1] <= y1)
        tri = tri[keep]
        if not len(tri):
            result['reason'] = 'NO_CAD_TRIANGLES_IN_ROI'
            return result

        predicted = ray_depth(tri, rays)
        hit = np.isfinite(predicted) & (predicted > 0.01)
        cad_hits = int(hit.sum())
        result['cad_hits'] = cad_hits
        if cad_hits < self.min_cad_hits:
            result['reason'] = 'INSUFFICIENT_CAD_RAYS'
            return result

        measured = depth[v_flat[hit], u_flat[hit]]
        pred_hit = predicted[hit]
        valid = np.isfinite(measured) & (measured >= 0.05) & (measured <= 5.0)
        valid_fraction = float(valid.mean())
        result['depth_valid_fraction'] = valid_fraction
        if valid_fraction < self.min_depth_valid_fraction:
            result['reason'] = 'INSUFFICIENT_VALID_DEPTH'
            return result

        signed_err = measured[valid] - pred_hit[valid]
        errors = np.abs(signed_err)
        inlier_fraction = float((errors <= self.depth_tolerance_m).mean())
        occluded_fraction = float((signed_err < -self.depth_tolerance_m).mean())
        behind_fraction = float((signed_err > self.depth_tolerance_m).mean())
        result['depth_inlier_fraction'] = inlier_fraction
        result['occluded_fraction'] = occluded_fraction
        result['behind_fraction'] = behind_fraction
        result['partially_occluded'] = bool(
            occluded_fraction >= 0.25 and inlier_fraction >= self.min_depth_inlier_fraction
        )
        result['median_depth_error_m'] = float(np.median(errors))
        if inlier_fraction < self.min_depth_inlier_fraction:
            result['reason'] = 'OCCLUDED' if occluded_fraction >= 0.50 else 'DEPTH_MISMATCH'
            return result

        result['passed'] = True
        result['reason'] = 'PARTIALLY_OCCLUDED' if result['partially_occluded'] else 'OK'
        return result
