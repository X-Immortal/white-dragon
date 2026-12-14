"""Swept, ridged ivory horns with overlapping growth bands."""

import numpy as np
from numpy import cos, pi, sin

from mesh import Finish, Sculpture, angles, bell, mix, smooth, spline, unit


def horns(model: Sculpture):
    model.group = "Horns"
    start = len(model.parts)
    path = np.array(
        [
            (269, 52, -168, 0.09),
            (246, 81, -143, 16),
            (227, 117, -125, 23),
            (215, 160, -108, 30),
            (216, 202, -97, 37),
            (231, 241, -95, 40),
            (252, 277, -83, 47),
            (265, 318, -82, 61),
            (272, 359, -83, 64),
            (246, 398, -73, 64),
            (202, 425, -58, 62),
            (154, 446, -32, 41),
        ]
    )
    # Each row of plates has a distinct lip, pale bevel and recessed joint.
    a = angles(60)
    ring = np.array([0, 0.035, 0.13, 0.32, 0.54, 0.72, 0.852, 0.926, 0.965, 0.989])
    t = np.r_[np.concatenate([i + ring for i in range(len(path) - 1)]), len(path) - 1][:, None]
    facet = a * 5 + 0.15 * t
    chevron = (2 / pi) * np.arcsin(sin(facet))
    p = (t + (0.176 * chevron + 0.018 * sin(facet * 2)) * smooth(0, 1.1, t) * smooth(11, 10, t)) / (
        len(path) - 1
    )
    curve = spline(path, p)
    # Average the axis across adjacent plates to keep the rings open around the bend.
    span = 1.3 / (len(path) - 1)
    T = unit(spline(path, p + span)[..., :3] - spline(path, p - span)[..., :3])
    U = unit(np.cross(T, np.array([0, 0, 1.0])))
    V = unit(np.cross(U, T))
    lip = np.interp(t % 1, ring, [0.98, 1.006, 1, 0.985, 0.986, 1, 1.04, 1.07, 1.035, 0.98])
    peak = smooth(0.65, 1, t % 1) * smooth(0.23, 0.98, chevron)
    # Flatten the raised edges on the inside of the lower turn.
    relief = 1 - 0.8 * smooth(-0.15, -0.83, sin(a)) * smooth(4.5, 6.5, t)
    r = curve[..., 3] * (1 + relief * (lip - 1 + 0.078 * peak + 0.011 * chevron))
    center = curve[..., :3]
    grid = center + r[..., None] * (U * sin(a)[..., None] + V * cos(a)[..., None])
    color = mix("fffcff", "beaed7", 0.17 + 0.13 * chevron + 0.06 * sin(2 * a + t * 0.31))
    color = mix(color, "fffaff", 0.65 * bell(t % 1, 0.79, 0.18))
    join = np.interp(t % 1, ring, [0.50, 0.09, 0.01, 0, 0.005, 0.01, 0, 0.01, 0.18, 0.71])
    color = mix(color, "6b526f", join * smooth(0.27, 1, t) + 0.18 * smooth(0.83, 1.0, chevron))
    color = mix(color, "8a73a4", 0.66 * smooth(8.9, 10.6, t))
    model.surface("Ivory spiral", grid, color, Finish.HORN, loop=True)
    model.reflect(start)
