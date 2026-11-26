"""Pose-aware metric depth correction using the actual CAD surface, CPU only.

Sparse rays inside the projected center patch avoid a full-frame render.
This is not hand segmentation or an independent orientation estimator.
"""
from itertools import product
import numpy as np


def ray_depth(triangles, rays):
    """Nearest two-sided triangle hit; ray z=1 makes distance optical depth."""
    result = np.full(len(rays), np.inf)
    for begin in range(0, len(triangles), 128):
        tri = triangles[begin:begin+128]
        a, e1, e2 = tri[:, 0], tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0]
        p = np.cross(rays[:, None, :], e2[None, :, :])
        determinant = np.einsum('rtk,tk->rt', p, e1)
        inv = np.zeros_like(determinant)
        np.divide(1., determinant, out=inv, where=np.abs(determinant) > 1e-12)
        u = np.einsum('tk,rtk->rt', -a, p)*inv
        q = np.cross(-a, e1)
        v = np.einsum('rk,tk->rt', rays, q)*inv
        z = np.einsum('tk,tk->t', e2, q)[None, :]*inv
        hit = (np.abs(determinant) > 1e-12) & (u >= -1e-8) & (v >= -1e-8) & (u+v <= 1+1e-8) & (z > 0)
        result = np.minimum(result, np.min(np.where(hit, z, np.inf), axis=1))
    return result


class SurfaceDepthPosition:
    def __init__(self, triangles):
        self.triangles = np.asarray(triangles, dtype=float)
        if (self.triangles.ndim != 3 or self.triangles.shape[1:] != (3, 3)
                or not len(self.triangles) or not np.isfinite(self.triangles).all()):
            raise ValueError('Surface depth needs finite CAD triangles in original object coordinates')

    def observe(self, depth, k, pose, bounds, box_to_object):
        result = dict(method='cad_surface_depth_position_v1', valid=False)
        pose, k = np.asarray(pose), np.asarray(k)
        transform = pose @ box_to_object
        center = transform[:3, :3] @ np.mean(bounds, axis=0) + transform[:3, 3]
        corners = np.array(list(product(*zip(*np.asarray(bounds)))))
        corners = corners @ transform[:3, :3].T + transform[:3, 3]
        if not np.isfinite(corners).all() or np.min(corners[:, 2]) <= 0:
            return dict(result, reason='MODEL_NOT_IN_FRONT')
        pixels = corners @ k.T
        pixels = pixels[:, :2] / pixels[:, 2:]
        uv = k @ center
        uv = uv[:2]/uv[2]
        radius = int(np.clip(np.min(np.ptp(pixels, axis=0))*.08, 6, 18))
        u, v = map(int, np.rint(uv))
        x0, x1, y0, y1 = u-radius, u+radius, v-radius, v+radius
        h, w = depth.shape
        if x0 < 0 or y0 < 0 or x1 >= w or y1 >= h:
            return dict(result, reason='DEPTH_PATCH_OUTSIDE_VIEW')
        xs, ys = np.meshgrid(np.rint(np.linspace(x0, x1, 9)).astype(int),
                             np.rint(np.linspace(y0, y1, 9)).astype(int))
        rays = np.column_stack((xs.ravel(), ys.ravel(), np.ones(xs.size))) @ np.linalg.inv(k).T
        tri = self.triangles @ pose[:3, :3].T + pose[:3, 3]
        if tri[:, :, 2].min() <= 0:
            return dict(result, reason='MODEL_NOT_IN_FRONT')
        projected = tri @ k.T
        projected = projected[:, :, :2]/projected[:, :, 2:]
        lower, upper = projected.min(axis=1), projected.max(axis=1)
        keep = (upper[:, 0] >= x0) & (lower[:, 0] <= x1) & (upper[:, 1] >= y0) & (lower[:, 1] <= y1)
        predicted = ray_depth(tri[keep], rays)
        measured = np.asarray(depth)[ys.ravel(), xs.ravel()]
        good = np.isfinite(predicted) & np.isfinite(measured) & (measured >= .1) & (measured <= 3.)
        result.update(samples=int(good.sum()), valid_fraction=float(good.mean()),
                      roi_px=[x0, y0, x1+1, y1+1], tested_triangles=int(keep.sum()))
        if good.sum() < 20 or good.mean() < .6:
            return dict(result, reason='INSUFFICIENT_SURFACE_DEPTH')
        residual = measured[good]-predicted[good]
        correction = float(np.median(residual))
        inliers = np.abs(residual-correction) <= .008
        result['inlier_fraction'] = float(inliers.mean())
        if inliers.mean() < .7:
            return dict(result, reason='INCONSISTENT_CAD_SURFACE')
        correction = float(np.median(residual[inliers]))
        if abs(correction) > .08 or center[2]+correction <= 0:
            return dict(result, reason='SURFACE_DEPTH_DISAGREES_WITH_POSE')
        corrected_center = center*((center[2]+correction)/center[2])
        corrected = np.array(pose, dtype=float, copy=True)
        corrected[:3, 3] += corrected_center-center
        return dict(result, valid=True, reason='CAD_SURFACE_DEPTH', correction_m=correction,
                    pose_center_z_m=float(center[2]), center_C_m=corrected_center.tolist(),
                    T_C_O=corrected.tolist())
