"""Tapered dragon tail with individually curved lozenge scales and a dorsal crest."""

import numpy as np
from numpy import cos, pi, sin

from mesh import Finish, Sculpture, angles, bell, mix, samples, smooth, spline, unit

# Arc through the back of the sash, over the train and into the upturned tip.
CURVE = [
    (0, 1955, -172, 64),
    (9, 2191, -362, 152),
    (51, 2412, -548, 172),
    (145, 2608, -687, 175),
    (334, 2771, -744, 172),
    (612, 2943, -769, 165),
    (855, 3111, -736, 157),
    (1024, 3292, -664, 143),
    (1099, 3494, -552, 126),
    (1050, 3694, -487, 112),
    (905, 3873, -490, 98),
    (683, 3994, -615, 83),
    (437, 4057, -721, 68),
    (201, 4090, -773, 52),
    (22, 4055, -788, 39),
    (-63, 3967, -751, 29),
    (-53, 3886, -678, 19),
    (11, 3862, -619, 9),
    (48, 3901, -598, 0.08),
]


class Tail:
    def __init__(self):
        self.t = np.linspace(0, 1, 1801)
        r = spline(CURVE, self.t)
        # Integrate length in scale rows so spacing contracts with the local radius.
        step = np.linalg.norm(np.diff(r[:, :3], axis=0), axis=1)
        self.rows = np.r_[0, np.cumsum(step / (0.398 * r[:-1, 3] + 6))]

    def frame(self, s):
        t = np.interp(s, self.rows, self.t)
        path = spline(CURVE, t)
        tangent = unit(spline(CURVE, t + 0.0001)[..., :3] - spline(CURVE, t - 0.0001)[..., :3])
        side = unit(np.cross(tangent, [0, 0, 1]))
        front = np.cross(side, tangent)
        return path[..., :3], path[..., 3], tangent, side, front

    def point(self, s, a, lift=0):
        center, r, _, side, front = self.frame(s)
        direction = side * sin(a)[..., None] + front * cos(a)[..., None]
        return center + direction * ((1 + lift) * r)[..., None]


def scales(model, curve):
    count = 14
    rows = int(curve.rows[-1])
    # The edges of adjacent diamonds meet on the skin. Only the lower lips stand proud.
    u, v = np.meshgrid(np.linspace(-1, 1, 7), np.linspace(-1, 1, 7))
    length = 0.5 * (u + v)
    width = 0.5 * (u - v)
    relief = (1 - u * u) * (1 - v * v)
    for start in range(1, rows - 1, 65):
        i, j = np.mgrid[start : min(start + 65, rows - 1), :count]
        i, j = (a.reshape(-1, 1, 1) for a in (i, j))
        a = (j + 0.5 * (i % 2) + 0.5 * width) * 2 * pi / count
        s = i + length - 0.097 * sin(2 * pi * length) ** 2
        curl = (0.051 * relief + 0.012 * (1 + length)) * smooth(rows, rows - 6, s)
        grid = curve.point(s, a, curl)
        # Light runs down the bevel, leaving a fine violet line below each scale.
        gleam = bell(width, -0.14, 0.21) * bell(length, 0.18, 0.57)
        edge = np.maximum(abs(u), abs(v))
        shade = 0.035 + 0.13 * abs(sin(a)) + 0.17 * smooth(0.70, 1, edge)
        shade += 0.19 * smooth(0.15, 0.96, length) * edge + 0.11 * smooth(-0.2, -0.86, length)
        shade += 0.064 * sin(a * 3 - i * 0.41) * bell(length, 0, 0.53)
        tint = mix("fffbff", "8772b2", shade)
        tint = mix(tint, "fffaff", 0.56 * gleam)
        model.surface("Pearlescent scales", grid, tint, Finish.HORN)


def crest(model, curve):
    for s in np.arange(9.94, curve.rows[-1] - 16, 2.34):
        center, r, tangent, side, front = curve.frame(s)
        a = 2.88 - 1.19 * smooth(13, 29, s) + 0.45 * smooth(44, 60, s)
        out = side * sin(a) + front * cos(a)
        width = side * cos(a) - front * sin(a)
        rows = np.array(
            [
                [-0.25, 0.83, 0.133, 0.11],
                [-0.09, 0.976, 0.174, 0.136],
                [0.08, 1.08, 0.159, 0.123],
                [0.29, 1.184, 0.106, 0.075],
                [0.49, 1.244, 0.052, 0.036],
                [0.7, 1.294, 0.002, 0.002],
            ]
        )
        along, h, w, d = rows.T
        pts = center + (tangent * along[:, None] + out * h[:, None]) * r
        model.sweep(
            "Dorsal spine", np.c_[pts, w * r, d * r], "eddef9", Finish.HORN, axis=width, n=12, steps=3
        )


def tail(model: Sculpture):
    model.group = "Tail"
    curve = Tail()
    core = curve.point(samples(236) * curve.rows[-1], angles(70), -0.006)
    model.surface("Tail core", core, "c1addb", Finish.HORN, loop=True)
    scales(model, curve)
    crest(model, curve)
