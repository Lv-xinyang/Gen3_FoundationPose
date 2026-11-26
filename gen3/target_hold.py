"""Object-space stationary hold; no prediction, robot IO or timestamp refresh."""
from collections import deque
import math

import numpy as np
from scipy.spatial.transform import Rotation

from follow_core import rigid


class TargetHold:
    """Hold position/rotation independently, before rotating the tool offset.

    Release after two fresh samples outside the anchored band. The anchor does
    not creep with each sample: slow cumulative motion can still release it.
    Once moving, pass samples through until a 350 ms window settles. Small
    genuine motions and measurement noise are indistinguishable in that band.
    """
    def __init__(self, position_m=.003, rotation_rad=math.radians(1.2)):
        if any(not math.isfinite(v) or v < 0 for v in (position_m, rotation_rad)):
            raise ValueError('Hold thresholds must be finite and nonnegative')
        self.thresholds = (position_m, rotation_rad)
        self.reset()

    def reset(self, pose=None):
        self.pose = None if pose is None else rigid(pose)
        self.stamp = None
        self.moving = [False, False]
        self.outside = [0, 0]
        self.windows = [deque(), deque()]

    @staticmethod
    def distance(a, b, angular):
        if angular:
            return (Rotation.from_matrix(a) * Rotation.from_matrix(b).inv()).magnitude()
        return float(np.linalg.norm(a-b))

    def update(self, value, stamp):
        value = rigid(value)
        if not math.isfinite(stamp) or (self.stamp is not None and stamp <= self.stamp):
            raise ValueError('Target hold requires a new source timestamp')
        if self.pose is None:
            self.pose = value.copy()
        for channel, selection in enumerate(((slice(0, 3), 3), (slice(0, 3), slice(0, 3)))):
            sample, anchor = value[selection], self.pose[selection]
            threshold = self.thresholds[channel]
            window = self.windows[channel]
            window.append((stamp, sample.copy()))
            # Keep the sample just before the window boundary.
            while len(window) > 1 and window[1][0] <= stamp - .35:
                window.popleft()
            if threshold == 0:
                self.pose[selection] = sample
                self.moving[channel] = True
                continue
            if not self.moving[channel]:
                beyond = self.distance(sample, anchor, channel) > threshold
                self.outside[channel] = self.outside[channel]+1 if beyond else 0
                if self.outside[channel] >= 2:
                    self.moving[channel] = True
                    window.clear()
                    window.append((stamp, sample.copy()))
            if self.moving[channel]:
                self.pose[selection] = sample
                quiet_band = min(threshold*.2, math.radians(.2) if channel else .0006)
                if (stamp-window[0][0] >= .35-1e-9 and
                        max(self.distance(sample, v, channel) for _, v in window) <= quiet_band):
                    self.moving[channel] = False
                    self.outside[channel] = 0
        self.stamp = stamp
        return self.pose.copy()

    def describe(self, value):
        return dict(position_held=not self.moving[0], rotation_held=not self.moving[1],
                    position_residual_mm=self.distance(value[:3, 3], self.pose[:3, 3], False)*1000,
                    rotation_residual_deg=math.degrees(self.distance(value[:3, :3], self.pose[:3, :3], True)))
