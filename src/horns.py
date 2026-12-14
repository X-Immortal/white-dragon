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
            (229, 241, -88, 43),
            (256, 275, -80, 49),
            (270, 317, -65, 58),
            (269, 359, -39, 62),
            (243, 401, -12, 65),
            (209, 430, 14, 68),
            (159, 462, 54, 45),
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
    T = unit(spline(path, p + 0.0005)[..., :3] - spline(path, p - 0.0005)[..., :3])
    U = unit(np.cross(T, np.array([0, 0, 1.0])))
    V = unit(np.cross(U, T))
    lip = np.interp(t % 1, ring, [0.98, 1.006, 1, 0.985, 0.986, 1, 1.04, 1.07, 1.035, 0.98])
    peak = smooth(0.65, 1, t % 1) * smooth(0.23, 0.98, chevron)
    r = curve[..., 3] * (lip + 0.078 * peak + 0.011 * chevron)
    center = curve[..., :3]
    grid = center + r[..., None] * (U * sin(a)[..., None] + V * cos(a)[..., None])
    color = mix("fffcff", "beaed7", 0.17 + 0.13 * chevron + 0.06 * sin(2 * a + t * 0.31))
    color = mix(color, "fffaff", 0.65 * bell(t % 1, 0.79, 0.18))
    join = np.interp(t % 1, ring, [0.50, 0.09, 0.01, 0, 0.005, 0.01, 0, 0.01, 0.18, 0.71])
    color = mix(color, "6b526f", join * smooth(0.27, 1, t) + 0.18 * smooth(0.83, 1.0, chevron))
    color = mix(color, "8a73a4", 0.66 * smooth(8.9, 10.6, t))
    model.surface("Ivory spiral", grid, color, Finish.HORN, loop=True)
    model.reflect(start)
