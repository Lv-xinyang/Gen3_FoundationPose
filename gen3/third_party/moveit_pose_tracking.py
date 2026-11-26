# Software License Agreement (BSD License)
#
# Copyright (c) 2020, PickNik Inc.
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# * Redistributions of source code must retain the above copyright notice,
#   this list of conditions and the following disclaimer.
# * Redistributions in binary form must reproduce the above copyright notice,
#   this list of conditions and the following disclaimer in the documentation
#   and/or other materials provided with the distribution.
# * Neither the name of PickNik Inc. nor the names of its contributors may be
#   used to endorse or promote products derived from this software without
#   specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
# ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
# LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
# CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
# SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
# INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
# CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
# ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
# POSSIBILITY OF SUCH DAMAGE.

"""P-only adaptation of MoveIt Humble PoseTracking::calculateTwistCommand.

Source snapshot and SHA256: references/sources.json. This ports only position
error and quaternion angle-axis orientation error, using SciPy instead of Eigen.
PID integration/derivative, ROS, IK, collision and singularity handling are NOT
ported. Both matrices must first be validated as rigid transforms by the caller.
Output coordinates: common base frame; position metres, rotation radians.
"""

import numpy as np
from scipy.spatial.transform import Rotation


def pose_error(desired: np.ndarray, current: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    position = desired[:3, 3] - current[:3, 3]
    # q_error = q_desired * inverse(q_current), as in the upstream controller.
    # as_rotvec chooses the shortest angle in [0, pi], avoiding Euler wrapping.
    orientation = (Rotation.from_matrix(desired[:3, :3]) *
                   Rotation.from_matrix(current[:3, :3]).inv()).as_rotvec()
    return position, orientation
