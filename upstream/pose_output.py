"""Atomic pose publication; this process never commands the robot."""
from itertools import product
import json
import os
from pathlib import Path
import time
import uuid
import threading

import numpy as np
from local_json import write_snapshot
from depth_position import DepthPosition
from surface_depth import SurfaceDepthPosition


def normalize_pose(pose):
    """Remove small accumulated float32 drift; reject scale/reflections/bad data."""
    result = np.array(pose, dtype=np.float64, copy=True)
    if (result.shape != (4, 4) or not np.isfinite(result).all() or
            not np.allclose(result[3], [0, 0, 0, 1], rtol=0, atol=1e-6)):
        raise ValueError('Invalid estimated homogeneous pose')
    rotation = result[:3, :3]
    if (np.max(np.abs(rotation.T @ rotation - np.eye(3))) > .001 or
            abs(np.linalg.det(rotation) - 1) > .001):
        raise ValueError('Estimated rotation has excessive non-rigid distortion')
    left, _, right = np.linalg.svd(rotation)
    result[:3, :3] = left @ right
    result[3] = [0, 0, 0, 1]
    return result


def depth_support(depth, k, pose, bounds, box_to_object):
    """Coarse depth agreement inside the projected CAD box, not confidence.

    This deliberately cheap screen catches missing depth/gross depth mismatch.
    It cannot distinguish a hand or background at the same distance, symmetry,
    or an incorrect orientation. It is NOT a rendered surface residual.
    """
    import cv2
    corners = np.array(list(product(*zip(*np.asarray(bounds)))))
    transform = np.asarray(pose) @ np.asarray(box_to_object)
    corners = corners @ transform[:3, :3].T + transform[:3, 3]
    result = dict(method='cad_box_depth_band_v1', samples=0,
                  valid_fraction=0., support_fraction=0., tolerance_m=.02)
    if not np.isfinite(corners).all() or np.min(corners[:, 2]) <= 0:
        return result
    pixels = corners @ np.asarray(k).T
    pixels = pixels[:, :2] / pixels[:, 2:]
    if not np.isfinite(pixels).all() or np.max(np.abs(pixels)) > 1e6:
        return result
    # Downsample only the screen: no depth interpolation or hole filling.
    sampled = np.asarray(depth)[::4, ::4]
    mask = np.zeros(sampled.shape, dtype=np.uint8)
    hull = cv2.convexHull(np.rint(pixels / 4).astype(np.int32))
    cv2.fillConvexPoly(mask, hull, 1)
    values = sampled[mask > 0]
    if not len(values):
        return result
    valid = np.isfinite(values) & (values > 0)
    supported = valid & (values >= corners[:, 2].min() - .02) & (values <= corners[:, 2].max() + .02)
    return dict(result, samples=int(len(values)), valid_fraction=float(valid.mean()),
                support_fraction=float(supported.mean()))


class PosePublisher:
    def __init__(self, directory, bounds=None, box_to_object=None, mesh_triangles=None):
        self.path = Path(directory) / 'latest_pose.json'
        self.session = uuid.uuid4().hex
        self.sequence = 0
        self.bounds = bounds
        self.box_to_object = np.eye(4) if box_to_object is None else box_to_object
        self.lock = threading.RLock()
        self.closed = False
        self.depth_position = DepthPosition()
        self.surface_position = SurfaceDepthPosition(mesh_triangles) if mesh_triangles is not None else None

    def write(self, payload):
        packet = dict(schema='foundationpose-preview-v1', pose_session=self.session,
                      sequence=self.sequence, published_monotonic_ns=time.monotonic_ns(),
                      **payload)
        write_snapshot(self.path, packet)

    def reset_depth_offset(self):
        """Reset cached surface-to-center offset after relocalization to a new orientation."""
        with self.lock:
            self.depth_position.offset = None

    def publish(self, frame, pose, stage, *, health=None):
        with self.lock:
            if not self.closed:
                self._publish(frame, normalize_pose(pose), stage, health=health)

    def publish_lost(self, frame, reason, *, health=None):
        with self.lock:
            if not self.closed:
                frame_id, rgb, _, k, _ = frame
                self.sequence += 1
                self.write(dict(
                    status='lost',
                    frame=str(frame_id),
                    stage='lost',
                    reason=str(reason),
                    health=health,
                    source=getattr(frame_id, 'source_metadata', None),
                    K=np.asarray(k).tolist(),
                    image_size=[int(rgb.shape[1]), int(rgb.shape[0])],
                    convention='object_to_camera; OpenCV axes; translation in metres',
                ))

    def _publish(self, frame, pose, stage, *, health=None):
        frame_id, rgb, depth, k, _ = frame
        self.sequence += 1
        quality = (depth_support(depth, k, pose, self.bounds, self.box_to_object)
                   if self.bounds is not None else None)
        position = None
        surface = None
        if self.bounds is not None:
            position = self.depth_position.observe(depth, k, pose, self.bounds, self.box_to_object)
            if position['valid']:
                position['quality'] = depth_support(depth, k, position['T_C_O'], self.bounds, self.box_to_object)
            if self.surface_position is not None:
                surface = self.surface_position.observe(depth, k, pose, self.bounds, self.box_to_object)
                if surface['valid']:
                    surface['quality'] = depth_support(depth, k, surface['T_C_O'], self.bounds, self.box_to_object)
        self.write(dict(status='pose', frame=str(frame_id), stage=stage,
                        quality=quality, position=position, surface_position=surface,
                        health=health,
                        source=getattr(frame_id, 'source_metadata', None),
                        T_C_O=np.asarray(pose).tolist(), K=np.asarray(k).tolist(),
                        image_size=[int(rgb.shape[1]), int(rgb.shape[0])],
                        convention='object_to_camera; OpenCV axes; translation in metres'))

    def close(self):
        with self.lock:
            self.closed = True
            self.sequence += 1
            self.write(dict(status='closed'))
