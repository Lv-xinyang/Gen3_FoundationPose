"""Metric depth registration into the rectified color camera (no robot I/O)."""
import cv2
import numpy as np


def camera_parameters(sensor):
    intr = sensor['intrinsics']
    size = tuple(map(int, sensor['settings']['resolution'].removeprefix('RESOLUTION_').split('x')))
    if intr['resolution'] != sensor['settings']['resolution'] or min(size) <= 0:
        raise ValueError('Calibration resolution does not match the sensor settings.')
    k = np.array([[intr['focal_length_x'], 0, intr['principal_point_x']],
                  [0, intr['focal_length_y'], intr['principal_point_y']], [0, 0, 1]], dtype=np.float64)
    d = np.array([intr['distortion_coeffs'][name] for name in ('k1', 'k2', 'p1', 'p2', 'k3')])
    if not np.isfinite(k).all() or not np.isfinite(d).all() or min(k[0, 0], k[1, 1]) <= 0:
        raise ValueError('Invalid camera calibration.')
    return size, k, d


class DepthToColor:
    """Project depth pixel footprints, keeping the nearest color-camera Z.

    Each source pixel represents a small constant-Z patch in the depth camera.
    Rasterizing its footprint avoids the checkerboard holes of projecting only
    pixel centers when the target has higher resolution. No neighboring depth
    values are averaged and genuinely unobserved pixels remain zero.
    """
    def __init__(self, snapshot, min_depth=0.1, max_depth=3.0):
        vision = snapshot['vision']
        self.depth_size, self.kd, self.dd = camera_parameters(vision['depth'])
        self.color_size, self.kc, self.dc = camera_parameters(vision['color'])
        self.scale = float(snapshot['depth_unit_m'])
        extr = vision['extrinsics_raw']
        self.rotation = np.array([[extr['rotation'][f'row{i}'][f'column{j}']
                                   for j in (1, 2, 3)] for i in (1, 2, 3)], dtype=np.float64)
        self.translation = np.array([extr['translation'][f't_{axis}'] for axis in 'xyz'], dtype=np.float64)
        if (not np.isfinite(self.rotation).all() or not np.isfinite(self.translation).all()
                or not np.allclose(self.rotation.T @ self.rotation, np.eye(3), atol=1e-4)
                or not np.isclose(np.linalg.det(self.rotation), 1, atol=1e-4)):
            raise ValueError('Depth-to-color extrinsics are not a finite rigid transform.')
        if not np.isfinite(self.scale) or not 0 < self.scale <= 0.1:
            raise ValueError('Invalid depth scale.')
        if not np.isfinite([min_depth, max_depth]).all() or not 0 < min_depth < max_depth:
            raise ValueError('Require finite 0 < min_depth < max_depth.')
        self.min_depth, self.max_depth = min_depth, max_depth
        self.rectilinear = not np.any(self.dd) and np.allclose(self.rotation, np.eye(3), atol=1e-12, rtol=0)
        dw, dh = self.depth_size
        v, u = np.indices((dh, dw), dtype=np.float64)
        self.source_uv = np.stack((u.ravel(), v.ravel()), axis=1)
        corners = self.source_uv[:, None, :] + np.array([[-.5, -.5], [.5, -.5], [.5, .5], [-.5, .5]])
        rays = cv2.undistortPoints(corners.reshape(-1, 1, 2), self.kd, self.dd).reshape(-1, 4, 2)
        self.corner_rays = np.concatenate((rays, np.ones((*rays.shape[:2], 1))), axis=2)
        cw, ch = self.color_size
        cv, cu = np.indices((ch, cw), dtype=np.float64)
        color_rays = np.stack(((cu.ravel() - self.kc[0, 2]) / self.kc[0, 0],
                               (cv.ravel() - self.kc[1, 2]) / self.kc[1, 1], np.ones(cw * ch)), axis=1)
        # For row vectors: q_D = q_C R; C's origin expressed in D is -R^T t.
        self.color_rays_in_depth = color_rays @ self.rotation
        self.color_origin_in_depth = -self.rotation.T @ self.translation
        self.color_maps = None
        if np.any(self.dc != 0):
            self.color_maps = cv2.initUndistortRectifyMap(self.kc, self.dc, None, self.kc,
                                                        self.color_size, cv2.CV_32FC1)

    def rectify_color(self, bgr):
        if bgr.dtype != np.uint8 or bgr.shape != (self.color_size[1], self.color_size[0], 3):
            raise ValueError('Color frame shape/type differs from calibration.')
        rectified = cv2.remap(bgr, *self.color_maps, cv2.INTER_LINEAR) if self.color_maps else bgr
        return cv2.cvtColor(rectified, cv2.COLOR_BGR2RGB)

    def align(self, raw_depth):
        if raw_depth.dtype != np.uint16 or raw_depth.shape != (self.depth_size[1], self.depth_size[0]):
            raise ValueError('Depth frame shape/type differs from calibration.')
        z_all = raw_depth.ravel().astype(np.float64) * self.scale
        valid = ((raw_depth.ravel() > 0) & (raw_depth.ravel() < 65535)
                 & (z_all >= self.min_depth) & (z_all <= self.max_depth))
        source = np.flatnonzero(valid)
        cw, ch = self.color_size
        result = np.full(cw * ch, np.inf, dtype=np.float32)
        if not source.size:
            return np.zeros((ch, cw), dtype=np.float32)
        if self.rectilinear:
            return self._align_rectilinear(source, z_all[source])
        z = z_all[source]
        pc = (self.corner_rays[source] * z[:, None, None]) @ self.rotation.T + self.translation
        front = (pc[:, :, 2] > 1e-6).all(axis=1)
        source, z, pc = source[front], z[front], pc[front]
        if not source.size:
            return np.zeros((ch, cw), dtype=np.float32)
        uv = pc[:, :, :2] / pc[:, :, 2:3]
        uv = uv * np.array([self.kc[0, 0], self.kc[1, 1]]) + self.kc[:2, 2]
        # Bounds are clipped before conversion to integer, even for off-image points.
        low = np.ceil(np.clip(uv.min(axis=1), [-1, -1], [cw, ch])).astype(np.int32)
        high = np.floor(np.clip(uv.max(axis=1), [-1, -1], [cw, ch])).astype(np.int32)
        low = np.maximum(low, [0, 0]); high = np.minimum(high, [cw - 1, ch - 1])
        visible = (high >= low).all(axis=1)
        source, z, low, high = source[visible], z[visible], low[visible], high[visible]
        if not source.size:
            return np.zeros((ch, cw), dtype=np.float32)
        spans = high - low + 1
        if spans.max() > 32:
            raise ValueError('Excessive depth pixel footprint; check calibration and working distance.')
        origin = self.color_origin_in_depth
        centers = self.source_uv[source]
        for dy in range(int(spans[:, 1].max())):
            for dx in range(int(spans[:, 0].max())):
                candidates = (dx < spans[:, 0]) & (dy < spans[:, 1])
                indices = np.flatnonzero(candidates)
                xy = low[indices] + [dx, dy]
                flat = xy[:, 1] * cw + xy[:, 0]
                ray = self.color_rays_in_depth[flat]
                good = np.abs(ray[:, 2]) > 1e-9
                indices, flat, ray = indices[good], flat[good], ray[good]
                # Intersect the color ray with this source pixel's constant-Z plane.
                zc = (z[indices] - origin[2]) / ray[:, 2]
                pd = origin + zc[:, None] * ray
                if np.any(self.dd != 0):
                    sd = cv2.projectPoints(pd.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), self.kd, self.dd)[0].reshape(-1, 2) if pd.size else np.empty((0, 2))
                else:
                    sd = pd[:, :2] / z[indices, None]
                    sd = sd * [self.kd[0, 0], self.kd[1, 1]] + self.kd[:2, 2]
                delta = sd - centers[indices]
                inside = (delta >= -.5 - 1e-7).all(axis=1) & (delta < .5 - 1e-7).all(axis=1)
                inside &= (zc > 1e-6) & np.isfinite(zc)
                np.minimum.at(result, flat[inside], zc[inside].astype(np.float32))
        result[~np.isfinite(result)] = 0
        return result.reshape(ch, cw)

    def _align_rectilinear(self, source, z):
        """Exact rectangle rasterization for this arm's zero-rotation calibration."""
        cw, ch = self.color_size
        zc = z + self.translation[2]
        front = zc > 1e-6
        source, z, zc = source[front], z[front], zc[front]
        output = np.full(cw * ch, np.inf, np.float32)
        if not source.size:
            return np.zeros((ch, cw), np.float32)
        d_focal = np.array([self.kd[0, 0], self.kd[1, 1]])
        c_focal = np.array([self.kc[0, 0], self.kc[1, 1]])
        center = ((self.source_uv[source] - self.kd[:2, 2]) / d_focal * z[:, None]
                  + self.translation[:2]) / zc[:, None] * c_focal + self.kc[:2, 2]
        half_width = .5 * c_focal / d_focal * (z / zc)[:, None]
        low = np.ceil(np.clip(center - half_width - 1e-7, [-1,-1], [cw,ch])).astype(np.int32)
        high = np.ceil(np.clip(center + half_width - 1e-7, [-1,-1], [cw+1,ch+1])).astype(np.int32) - 1
        low = np.maximum(low, [0,0]); high = np.minimum(high, [cw-1,ch-1])
        visible = (high >= low).all(axis=1)
        low, high, zc = low[visible], high[visible], zc[visible]
        if not zc.size:
            return np.zeros((ch, cw), np.float32)
        spans = high - low + 1
        if spans.max() > 32:
            raise ValueError('Excessive depth pixel footprint; check calibration and working distance.')
        for dy in range(int(spans[:,1].max())):
            for dx in range(int(spans[:,0].max())):
                use = (dx < spans[:,0]) & (dy < spans[:,1])
                xy = low[use] + [dx,dy]
                np.minimum.at(output, xy[:,1] * cw + xy[:,0], zc[use].astype(np.float32))
        output[~np.isfinite(output)] = 0
        return output.reshape(ch, cw)
