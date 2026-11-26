"""Metric depth assistance for fixed-attitude position following, without I/O.

Keep the model center's image ray, use an interior patch of measured depth,
and preserve the initial surface-to-center offset. This is not segmentation
or a substitute for pose tracking; occlusion and object rotation can bias it.
"""
from itertools import product
import numpy as np


class DepthPosition:
    def __init__(self):
        self.offset = None

    def observe(self, depth, k, pose, bounds, box_to_object):
        result = dict(method='interior_depth_position_v1', valid=False)
        transform = np.asarray(pose) @ np.asarray(box_to_object)
        bounds = np.asarray(bounds)
        center = transform[:3, :3] @ bounds.mean(axis=0) + transform[:3, 3]
        corners = np.array(list(product(*zip(*bounds)))) @ transform[:3, :3].T + transform[:3, 3]
        if not np.isfinite(corners).all() or corners[:, 2].min() <= 0:
            return dict(result, reason='MODEL_NOT_IN_FRONT')
        projected = corners @ np.asarray(k).T
        pixels = projected[:, :2] / projected[:, 2:]
        uv = np.asarray(k) @ center
        uv = uv[:2] / uv[2]
        # Small central patch avoids CAD-box background at the silhouette.
        radius = int(np.clip(np.min(np.ptp(pixels, axis=0)) * .08, 6, 18))
        u, v = map(int, np.rint(uv))
        x0, x1, y0, y1 = u-radius, u+radius+1, v-radius, v+radius+1
        h, w = depth.shape
        if x0 < 0 or y0 < 0 or x1 > w or y1 > h:
            return dict(result, reason='DEPTH_PATCH_OUTSIDE_VIEW')
        values = np.asarray(depth)[y0:y1, x0:x1].ravel()
        good = np.isfinite(values) & (values >= .1) & (values <= 3.)
        result.update(roi_px=[x0, y0, x1, y1], samples=int(good.sum()),
                      valid_fraction=float(good.mean()))
        if good.sum() < 40 or good.mean() < .6:
            return dict(result, reason='INSUFFICIENT_INTERIOR_DEPTH')
        values = values[good]
        median = float(np.median(values))
        inliers = values[np.abs(values-median) <= .008]
        if len(inliers) / len(values) < .7:
            return dict(result, reason='MIXED_INTERIOR_DEPTH')
        surface = float(np.median(inliers))
        if self.offset is None:
            offset = float(center[2]-surface)
            if abs(offset) > .06:
                return dict(result, reason='INITIAL_DEPTH_DISAGREES_WITH_MODEL')
            self.offset = offset
        z = surface + self.offset
        # Do not drive from an unrelated foreground/background surface.
        if abs(z-center[2]) > .12 or z <= 0:
            return dict(result, reason='DEPTH_DISAGREES_WITH_TRACKED_CENTER')
        corrected_center = center * (z / center[2])
        corrected_pose = np.array(pose, dtype=float, copy=True)
        corrected_pose[:3, 3] += corrected_center - center
        return dict(result, valid=True, reason='METRIC_DEPTH', surface_depth_m=surface,
                    surface_to_center_m=self.offset, center_C_m=corrected_center.tolist(),
                    pose_center_z_m=float(center[2]), correction_m=float(z-center[2]),
                    inlier_fraction=float(len(inliers)/len(values)),
                    T_C_O=corrected_pose.tolist())
