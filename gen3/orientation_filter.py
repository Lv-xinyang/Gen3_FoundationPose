"""Small SO(3) filter for base-frame object orientation, not robot feedback."""
from collections import deque
import math
import numpy as np
from scipy.spatial.transform import Rotation


class OrientationFilter:
    def __init__(self, tau_s=.08):
        self.tau_s = tau_s
        self.reset()

    def reset(self):
        self.samples = deque(maxlen=3)
        self.rotation = self.stamp = None

    def update(self, matrix, stamp):
        if self.stamp is not None and stamp <= self.stamp:
            raise ValueError('Orientation filter requires a new source timestamp')
        value = Rotation.from_matrix(matrix)
        if self.tau_s == 0:
            self.rotation, self.stamp = value, stamp
            return value.as_matrix()
        self.samples.append(value)
        # A three-sample geodesic medoid rejects an isolated angular spike.
        # Unlike component-wise Euler averaging, it handles angle wrapping.
        scores = [sum((candidate * other.inv()).magnitude() for other in self.samples)
                  for candidate in self.samples]
        chosen = self.samples[int(np.argmin(scores))]
        if self.rotation is None:
            self.rotation = value
        else:
            alpha = -math.expm1(-(stamp-self.stamp)/self.tau_s)
            delta = (chosen * self.rotation.inv()).as_rotvec()
            self.rotation = Rotation.from_rotvec(alpha*delta) * self.rotation
        self.stamp = stamp
        return self.rotation.as_matrix()
