"""Detached sleeves with an inner cuff, a flared overcuff and a long open fall."""

import numpy as np
from numpy import cos, pi, sin

from arms import arm
from brocade import brocade
from mesh import Finish, Sculpture, angles, bell, mix, profile, samples, smooth, spline, xyz


def border(model, name, points, radius, color, finish=Finish.SILK, closed=False):
    if closed:
        points = np.vstack([points, points[0]])
    model.stroke(
        name, np.c_[points, np.full(len(points), radius)], color, finish, n=8, steps=1, closed=closed
    )


def armlet(model):
    model.group = "Armlets"
    a = angles(72)
    t = samples(19)
    flare = bell(sin(a), 0.22, 0.52)
    y = 1133 - 37 * flare + t * (104 - 5 * flare)
    points = arm(a, y, 10 + 4 * sin(t * pi))
    color = mix(
        "fffbff",
        "b59ccf",
        0.1 + 0.27 * bell(t, 0.094, 0.09) + 0.4 * bell(t, 0.88, 0.094) + 0.17 * sin(6 * a) ** 2,
    )
    model.surface("Folded band", points, color, Finish.SILK, loop=True)
    for idx, r, c in [(0, 3, "756083"), (3, 1.9, "dbcee9"), (-4, 2.1, "b59fca"), (-1, 3.6, "87769a")]:
        border(model, "Cuff piping", points[idx], r, c, Finish.SILVER, closed=True)


def cuffs(model):
    model.group = "Sleeves"
    a = angles(72)
    t = samples(42)
    y = 1242 + t * (475 + 18 * cos(3 * a) + 12 * sin(5 * a))
    d = 11 + 31 * smooth(0.3, 1, t) + 6 * cos(6 * a) * t
    grid = arm(a, y, d)
    c = mix("fffaff", "b9a3d8", 0.16 + 0.32 * bell(t, 0.68, 0.19) + 0.17 * sin(2 * a + t * 4) ** 2)
    model.surface("Inner cuff", grid, c, Finish.SILK, loop=True)
    border(model, "Turned edge", grid[-1], 2.7, "886f9f", closed=True)
    border(model, "Thread", grid[-3], 1.8, "d4c2df", closed=True)
    # The outside of the bell fans over the elbow, then curls up to reveal the cuff.
    x, z = sin(a), cos(a)
    rows = [
        (1185, 309, 0, 78, 79, 0),
        (1265, 333, -8, 88, 89, 4),
        (1355, 365, -14, 108, 108, 8),
        (1418, 398, -21, 131, 123, 13),
        (1495, 429, -26, 146, 137, 16),
        (1562, 473, -30, 161, 143, 20),
        (1623, 501, -32, 184, 145, 23),
    ]
    h, cx, cz, w, d, flute = np.moveaxis(spline(rows, t), -1, 0)
    ridge = cos(5 * a + 1.4 * t) + 0.28 * cos(9 * a - 2 * t)
    px = cx + x * (w + flute * ridge)
    py = h - x * (13 + 59 * t**2) - t**2 * (49 * cos(2 * a + 0.45) + 26 * sin(3 * a - 0.4))
    pz = cz + z * (d + flute * ridge)
    fold = smooth(0.3, 1, t) * smooth(0.48, -0.85, x)
    pt = xyz(px - 14 * fold, py + 71 * fold, pz)
    shoulder = arm(a, 1181 - 28 * bell(sin(a), 0.22, 0.52) + 425 * t, 6.5 + 54 * t)
    pt += (shoulder - pt) * smooth(0.43, 0.16, t)[..., None]
    shade = 0.08 + 0.13 * (1 - ridge) + 0.22 * bell(t, 0.15, 0.14) + 0.16 * bell(x, -0.67, 0.27)
    # Taper the sleeve folds as they run up towards the clasp.
    seam = sin(7 * a + 1.7 * t)
    shade += t * (0.33 * smooth(-0.41, -0.9, seam) - 0.16 * bell(seam, 0.39, 0.49))
    tint = mix("fffcff", "bda5d8", np.clip(shade, 0, 0.93))
    model.surface("Bell sleeve", pt, tint, Finish.SILK, loop=True)
    border(model, "Turned hem", pt[-1], 2.4, "9582ac", closed=True)
    border(model, "Pale seam", pt[-3], 1.8, "d8c9e8", closed=True)


# The inner edge stays close to the skirt; the outermost fold clears the wrist.
FALL = [
    (1410, 316, 351, -18, 43),
    (1504, 305, 373, -19, 69),
    (1564, 313, 407, -25, 82),
    (1665, 334, 477, -23, 108),
    (1780, 352, 536, -26, 111),
    (1946, 386, 607, -30, 109),
    (2157, 422, 683, -45, 126),
    (2373, 450, 768, -70, 131),
    (2588, 462, 800, -51, 137),
    (2866, 508, 873, -36, 141),
    (3122, 563, 949, -33, 167),
    (3400, 611, 1007, -28, 174),
    (3571, 683, 1037, -20, 172),
    (3750, 719, 1049, -9, 148),
    (3960, 796, 1000, -12, 112),
]


def fall_grid(t, u):
    v = pi * u
    spread = sin(v)
    turn = cos(v)
    bottom = 3685 - 276 * spread + 128 * u + 55 * sin(3 * v + 0.1) + 52 * cos(5 * v) + 36 * cos(6 * v)
    y = 1440 + 2118 * t + (bottom - 3558) * smooth(0.58, 1, t)
    lo, hi, middle, d = np.moveaxis(profile(FALL, y), -1, 0)
    r = 2 * pi * (y - 1654) / 472 + 0.43 * sin((y - 1610) / 162) + u * 2.3
    f = (np.exp(-6.5 * u) + np.exp(-6.5 * (1 - u))) * smooth(1505, 1816, y)
    ripple = cos(7 * v + 0.83 * sin(y * 0.004)) + 0.5 * sin(12 * v - 2 * t)
    width = hi - lo
    strength = 51 + 13 * sin(y * 0.003)
    x = lo + width * spread + strength * f * sin(r) + 12 * spread * ripple
    z = middle + turn * (d + 16 * ripple + 59 * f * cos(r))
    room = smooth(1690, 1928, y) * smooth(2920, 2540, y)
    x += room * (49 - 18 * smooth(2146, 2494, y)) * (0.59 * f + 0.41 * (1 - spread))
    z += 58 * bell(y, 2510, 311) * smooth(0.61, 0.97, u)
    roll = smooth(2020, 2210, y) * f * smooth(3595, 3270, y)
    flare = sin(r)
    x += roll * (13 * flare - 20 * cos(2 * r + 0.6) - 7 * sin(8 * v))
    z += turn * roll * (31 * cos(r) - 11 * cos(2 * r) + 36 * sin(9 * v))
    return xyz(x, y, z), ripple, f, r


def drapes(model):
    t, u = samples(158), samples(101).T
    grid, ripple, f, r = fall_grid(t, u)
    shade = (
        0.043
        + 0.081 * (1 - ripple)
        + 0.14 * bell(ripple, -0.63, 0.29)
        + 0.19 * f * bell(sin(r), -0.74, 0.4)
        + 0.21 * bell(t, 0.18, 0.15)
    )
    shade += 0.15 * bell(u, 0.03, 0.012) + 0.15 * bell(u, 0.965, 0.014)
    # A narrow line of light on each fold opens up towards the embroidered hem.
    glint = sin(10 * pi * u + 1.3 * t + 0.4 * sin(7 * t))
    shade += f * (0.32 * smooth(-0.33, 0.45, cos(r + 1.14)) - 0.12 * bell(sin(r), 0.39, 0.4))
    crease = 6 * pi * u + t * 3 + 0.3 * sin(9 * t)
    width = 0.26 + 0.25 * (1 + cos(9 * t + 2 * u))
    shade += 0.26 * smooth(-0.27, 0.0, sin(crease)) * smooth(width, 0, sin(crease))
    shade += 0.16 * bell(glint, -0.90, 0.15) - 0.22 * bell(glint, -0.03, 0.58)
    shade += 0.13 * smooth(0.05, 0.0, glint) * bell(u, 0.08, 0.12) * bell(t, 0.54, 0.36)
    tint = mix("fffeff", "bba2d9", np.clip(shade, 0, 0.92))
    model.surface("Water sleeve", grid, tint, Finish.SILK)
    brocade(model, grid, 145)
    for j in [0, -1]:
        border(model, "Frill", grid[:, j], 2.3, "836d92")
    for j, r, c in [(-1, 2.6, "88769f"), (-4, 2.1, "d7c6e3"), (-10, 3, "cdb9d9"), (-12, 2.4, "b5a0c8")]:
        border(model, "Ribbon", grid[j], r, c)


def sleeves(model: Sculpture):
    first = len(model.parts)
    armlet(model)
    cuffs(model)
    drapes(model)
    model.reflect(first)
