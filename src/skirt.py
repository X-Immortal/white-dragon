"""The gored wrap runs from one free edge of the slit around the train to the other."""

import numpy as np
from numpy import cos, pi, sin

from bodice import BODY
from brocade import brocade
from mesh import GROUND, Finish, Sculpture, bell, mix, profile, samples, smooth, xyz

# Height, half breadth, front depth, rear depth and the angles of the two free edges.
SECTIONS = [
    (1680, 270, 292, -180, -0.83, -0.83),
    (1780, 310, 306, -215, -0.83, -0.83),
    (1930, 334, 319, -252, -0.83, -0.83),
    (2070, 350, 345, -264, -0.8, -0.8),
    (2228, 366, 362, -263, -0.783, -0.783),
    (2330, 377, 378, -257, -0.56, -1.08),
    (2502, 393, 391, -248, -0.48, -1.14),
    (2633, 404, 396, -241, -0.318, -1.18),
    (2780, 417, 398, -236, -0.331, -1.195),
    (2970, 442, 398, -240, -0.219, -1.16),
    (3216, 478, 396, -268, -0.18, -1.083),
    (3518, 538, 401, -319, -0.139, -0.97),
    (3733, 616, 404, -378, -0.015, -0.8),
    (3906, 692, 409, -441, 0.095, -0.695),
    (4070, 804, 412, -513, 0.18, -0.566),
    (4248, 957, 427, -699, 0.283, -0.482),
    (4350, 1098, 469, -843, 0.306, -0.452),
    (4408, 1152, 511, -922, 0.32, -0.448),
]


def belt_height(a):
    return 1845 + 109 * sin(a) + 43 * cos(a)


def skirt_grid(t, u):
    a0 = 2 * pi * u - 0.83
    s = 1845 + (GROUND - 1845) * t
    y = s + (belt_height(a0) - 1845) * smooth(2100, 1845, s)
    w, front, back, start, end = np.moveaxis(profile(SECTIONS, y), -1, 0)
    a = start + u * (2 * pi + end - start)
    edge = smooth(2280, 2540, y)
    # Gather the train progressively, keeping the fitted portion continuous at the girdle.
    top = smooth(1930, 1760, y)
    width, chest, rear = np.moveaxis(profile(BODY, y), -1, 0)
    w = w + (width + 11 - w) * top
    front = front + (chest + 11 - front) * top
    back = back + (rear - 11 - back) * top
    b = a + 0.30 * sin(a - 0.5) * sin(t * 3.3) + 0.045 * sin(t * 7 + 2 * a)
    flutes = 0.64 * cos(13 * b) + 0.31 * sin(19 * b + 0.5) + 0.22 * cos(8 * b - 0.32)
    low = smooth(3300, 4390, y)
    pleat = (8 + 17 * t + 30 * low) * smooth(1800, 2180, y) * flutes
    hem = smooth(3915, 4408, y)
    wave = 20.5 * a + 1.22 * cos(6 * a) + 0.44 * sin(t * 11 + 3 * a)
    ruffle = (0.82 * sin(wave) + 0.19 * cos(2 * wave - 0.7) + 0.11 * sin(9 * a)) * hem
    pleat += 52 * ruffle
    x = (w + pleat) * sin(a)
    v = cos(a)
    depth = (front - back) * 0.5
    cut = smooth(1810, 2090, y) * smooth(2680, 2250, y) * smooth(0.07, 0.5, v) * smooth(0.3, -0.2, sin(a))
    z = (front + back) * 0.5 + (depth * (1 + cut * 0.45 * sin(a) ** 2) + pleat) * v
    # Separate ruffles travel down either edge from the head of the slit.
    free = np.exp(-10 * u) + np.exp(-12 * (1 - u))
    fold = 0.0181 * (y - 2220) + 0.5 * sin(y * 0.004) + 5.8 + 2.2 * free
    amplitude = (30 + 13 * sin(t * 8.9)) * edge * free
    x += amplitude * cos(fold) * (0.75 + 0.25 * cos(a))
    z += amplitude * sin(fold) * 0.88
    y -= hem * (29.6 + 23 * cos(wave + 0.65) + 4 * sin(5 * a))
    return xyz(x, y, z), a, flutes, ruffle, fold, free


def skirt(model: Sculpture):
    model.group = "Skirt"
    t, u = samples(193), samples(295).T
    points, a, flutes, ruffle, fold, free = skirt_grid(t, u)
    x, y = points[..., 0], points[..., 1]
    shade = 0.055 + 0.074 * (1 - flutes) + 0.10 * bell(flutes, -0.8, 0.30) + 0.105 * ruffle
    shade += 0.07 * bell(sin(a), 0.92, 0.22) + 0.17 * bell(y, 1893, 120)
    shade += 0.17 * free * bell(cos(fold), -0.58, 0.4)
    # A fan of long creases spreads from the waist into the train.
    side = smooth(-0.18, 0.75, cos(a))
    axis = 9.8 * a + 0.49 + 1.1 * t + 0.31 * sin(6 * t + 4 * a)
    shade += (1 - side) * (0.23 * bell(sin(axis), -0.87, 0.17) - 0.15 * bell(sin(axis), -0.36, 0.43))
    spread = smooth(1960, 2470, y) * smooth(4286, 3915, y)
    for origin, slope, width in [(-215, -0.046, 46), (-132, 0.139, 35), (17, 0.23, 58), (211, 0.18, 48)]:
        across = x - origin - (y - 1980) * slope
        breadth = width * (0.49 + 1.4 * t) * (0.71 + 0.33 * sin(6 * t + origin))
        crease = smooth(-0.26, 0.19, across / breadth) * smooth(1.7, 0.12, across / breadth)
        shade += side * spread * (0.245 * crease - 0.12 * bell(across, -breadth, breadth))
    # The sash casts a series of tapering V-shaped shadows on the silk.
    offset = x - (20 + 0.16 * (y - 1970))
    glints = smooth(1815, 1905, y) * smooth(2750, 2220, y) * smooth(0.08, 0.77, cos(a))
    for level, width, slope in [(1974, 34, 0.91), (2087, 42, 1.1), (2236, 49, 1.3), (2420, 58, 1.64)]:
        pitch = y - 0.18 * x + slope * abs(offset)
        crease = smooth(level - 1.6 * width, level, pitch) * smooth(level + width, level - 14, pitch)
        shade += glints * (0.335 * crease - 0.1 * bell(pitch, level + width, width))
    tint = mix("fffeff", "bfa7dc", np.clip(shade, 0, 0.92))
    train = model.surface("Open train", points, tint, Finish.SILK)
    # Share the vertices above the split so the seam closes even in silhouette.
    seam = np.flatnonzero(y[:, 0] <= 2228)
    train.close_seam(seam, u.size)
    for side in [0, -1]:
        for j, thickness, material, col in [
            (0, 2.1, Finish.SILK, "8a779e"),
            (1, 1.5, Finish.SILK, "d8c5e4"),
        ]:
            path = points[0 if side == 0 else len(seam) - 1 :, side + j * (1 if side == 0 else -1)]
            model.stroke(
                "Selvedge", np.c_[path, np.full(len(path), thickness)], col, material, n=7, steps=1
            )
    for idx, r, tone in [
        (-1, 2.8, "78638d"),
        (-4, 2.6, "c5b2d7"),
        (-10, 3, "cfb9df"),
        (-12, 1.8, "dbccea"),
    ]:
        line = points[idx]
        model.stroke("Hem braid", np.c_[line, np.full(len(line), r)], tone, Finish.SILK, n=7, steps=1)
    brocade(model, points, 172)
    side_panels(model)


# Two pleated side panels part at the back, leaving an opening over the tail.
PANELS = [
    # Height, outer and inner edges, centre back of the return, outer depth.
    (1750, 231, 188, -142, -97),
    (1880, 289, 163, -219, -137),
    (2060, 367, 166, -265, -187),
    (2221, 452, 244, -299, -221),
    (2450, 514, 245, -324, -226),
    (2711, 589, 245, -336, -243),
    (3104, 662, 246, -364, -250),
    (3460, 727, 241, -389, -256),
    (3729, 775, 218, -432, -279),
    (3997, 869, 219, -521, -263),
    (4236, 1009, 178, -727, -265),
    (4386, 1198, 222, -964, -236),
]


def side_panels(model):
    first = len(model.parts)
    t, u = samples(146), samples(57).T
    y = 1762 + 2586 * t - t**3 * (38 * cos(u * 2 * pi) + 15 * sin(7 * pi * u))
    outside, inside, back, side = np.moveaxis(profile(PANELS, y), -1, 0)
    back -= 43 * smooth(4130, 4250, y)
    theta = u * 1.48
    flutes = cos(8 * pi * u + 0.47 * sin(7 * t)) + 0.38 * cos(11 * pi * u - 2 * t)
    spread = smooth(2170, 2570, y)
    roll = (0.96 + 0.18 * cos(5 * t)) * sin((y - 1880) * 0.014)
    width = outside - inside
    x = inside + width * sin(theta)
    z = back + (side - back) * (1 - cos(theta))
    x += spread * (6 * flutes * sin(theta) + 39 * roll * bell(u, 0, 0.162))
    z -= spread * (17 * flutes + 23 * bell(u, 0, 0.15) * cos((y - 1880) * 0.014))
    grid = xyz(x, y, z)
    shade = 0.078 + 0.16 * (1 - flutes) + 0.24 * bell(u, 0.98, 0.16) + 0.2 * bell(u, 0.09, 0.05)
    folds = sin(11 * pi * u + 0.7 * sin(t * 4))
    shade += 0.18 * bell(folds, -0.77, 0.2) - 0.1 * bell(folds, -0.04, 0.38)
    tint = mix("fffcff", "bba3d8", np.clip(shade, 0, 0.96))
    model.surface("Side train", grid, tint, Finish.SILK, reverse=True)
    for edge in [0, -1]:
        path = grid[:, edge]
        model.stroke(
            "Rolled edge", np.c_[path, np.full(len(path), 2.4)], "a58ebd", Finish.SILK, n=7, steps=1
        )
    model.reflect(first)
