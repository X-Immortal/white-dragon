"""Drawing coordinates and pose landmarks shared by the model and First Light."""

import numpy as np
from numpy import cos, sin

from .geometry import profile, xyz

GROUND = 4408
UNIT = 0.00036

# Correct the lash depth while it rounds the steep outer eye socket.
LID_POSES = (0.0, 0.13, 0.24, 0.34, 0.44, 0.56, 0.69, 1.0)

# Height, lateral position, depth, transverse width and sagittal depth.
ARM = [
    (907, 229, 14, 49, 56),
    (938, 241, 16, 71, 80),
    (986, 249, 13, 82, 91),
    (1033, 261, 10, 82, 89),
    (1105, 285, 4, 78, 84),
    (1189, 320, -2, 75, 78),
    (1273, 360, -7, 69, 72),
    (1398, 420, -21, 59, 59),
    (1458, 446, -38, 54, 58),
    (1516, 478, -37, 57, 62),
    (1574, 511, -36, 61, 65),
    (1666, 565, -36, 56, 57),
    (1783, 628, -38, 44, 46),
    (1880, 682, -41, 35, 38),
    (1936, 716, -45, 35, 34),
    (1987, 748, -48, 36, 31),
]


def arm(a, y, margin=0):
    x, z, w, d = np.moveaxis(profile(ARM, y), -1, 0)
    tilt = profile([(894, 0), (1003, 0), (1150, 0.24), (1384, 0.425), (1570, 0.48), (1936, 0.55)], y)[
        ..., 0
    ]
    side = (w + margin) * sin(a)
    return xyz(x + side * cos(tilt), y - side * sin(tilt), z + (d + margin) * cos(a))
