"""Silver cord, knotted silk, pendants and pleated tassels on the costume."""

import numpy as np
from numpy import cos, pi, sin

from arms import arm
from legs import SUPPORT, TRAIL, foot_basis, shin
from mesh import Finish, Sculpture, angles, bell, mix, samples, spline, unit, xyz
from ornaments import stone, weave
from skirt import skirt_grid


def mounting(normal):
    n = unit(np.array(normal))
    lateral = unit(np.cross([0, 1, 0], n))
    return np.array([lateral, np.cross(n, lateral), n])


def clasp(model, center, r, normal=(0, 0, 1)):
    basis = mounting(normal)
    origin = np.asarray(center)
    model.sphere(
        "Clasp",
        origin - basis[2] * r * 0.21,
        (r * 0.86, r * 0.85, r * 0.34),
        "c0aed4",
        Finish.SILK,
        basis=basis,
        n=24,
        m=13,
    )
    model.sphere(
        "Knot ground",
        origin - basis[2] * r * 0.054,
        (r * 0.97, r * 0.956, r * 0.18),
        "533d68",
        Finish.THREAD,
        basis=basis,
        n=24,
        m=11,
    )
    weave(model, origin, basis, (r / 78, r / 66, r / 68), steps=29, segments=16)
    model.sphere(
        "Centre pearl",
        origin + basis[2] * r * 0.20,
        (r * 0.16, r * 0.16, r * 0.11),
        "fff5fd",
        Finish.CRYSTAL,
        basis=basis,
        n=12,
        m=8,
    )


def cord(model, points, r=3, color="705784", finish=Finish.SILVER, closed=False):
    p = np.array(points)
    if closed:
        p = np.vstack([p, p[0]])
    model.stroke(
        "Silver cord", np.c_[p, np.broadcast_to(r, len(p))], color, finish, n=8, steps=1, closed=closed
    )


def bead(model, center, r, tint="c9b4df"):
    model.sphere("Pearl", center, (r, r * 1.12, r), tint, Finish.CRYSTAL, n=10, m=7)


def pendant(model, center, r, normal=(0, 0, 1), tint="aa82d2"):
    basis = mounting(normal)
    a = angles(24).T
    u, v = cos(a), sin(a)
    w = 0.97 / (abs(u) + abs(v))
    path = xyz(r * u * w, r * 1.54 * v * w, 0) @ basis + center
    cord(model, path[:, 0], r * 0.17, "7b618c", closed=True)
    stone(
        model,
        "Faceted drop",
        np.array(center) + basis[2] * 0.16 * r,
        (0.79 * r, 1.25 * r, 0.5 * r),
        basis,
        tint=tint,
        count=4,
    )
    model.sphere(
        "Pinpoint",
        np.array(center) + np.array([-0.15, -0.33, 0.54]) @ basis * r,
        (r * 0.103,) * 3,
        "fffaff",
        Finish.INK,
        n=8,
        m=6,
    )


def fringe(model, anchor, length, r, drift=(0, 0)):
    x, y, z = anchor
    dx, dz = drift
    row = np.array(
        [
            (0, 0.06),
            (0.06, 0.39),
            (0.13, 0.62),
            (0.22, 0.74),
            (0.55, 0.91),
            (0.89, 1),
            (0.97, 1.01),
            (0.998, 0.95),
            (1, 0.75),
            (1, 0.06),
        ]
    )
    t, w = row.T[:, :, None]
    a = angles(36)
    strands = 0.92 + 0.08 * cos(12 * a)
    d = w * r * strands
    grid = xyz(x + t * dx + d * sin(a), y + length * t, z + t * dz + d * cos(a))
    tint = mix(
        "fffcff",
        "9177ac",
        0.15 + 0.21 * cos(12 * a) + 0.46 * bell(t, 0.114, 0.12) + 0.48 * bell(t, 0.988, 0.052),
    )
    model.surface("Silk tassel", grid, tint, Finish.SILK, loop=True)
    model.sphere(
        "Ferrule",
        [x + 0.09 * dx, y + 0.09 * length, z + 0.09 * dz],
        (r * 0.65, r * 0.5, r * 0.65),
        "9982ac",
        Finish.SILVER,
        n=14,
        m=8,
    )
    for j in [0.91, 0.964]:
        radius = r * (0.93 if j == 0.91 else 0.96)
        p = xyz(x + j * dx + radius * sin(a), y + length * j, z + j * dz + radius * cos(a))
        cord(model, p[0], r * 0.065, "aa94b5", closed=True)


def link(model, points, r=3.3):
    path = spline(points, np.linspace(0, 1, len(points) * 4))
    cord(model, path, r)


def sash(model: Sculpture):
    model.group = "Sash"
    u = np.linspace(0, 1, 181)

    def on_cord(v):
        pt, a, *_ = skirt_grid(0.0, np.asarray(v))
        return pt + xyz(12 * sin(a), 0, 12 * cos(a))

    path = on_cord(u)
    cord(model, path[:-1], 7.8, "67507a", closed=True)
    cord(model, path[:-1] + [0, -4, 2], 4.7, "dad2ec", closed=True)
    for a in np.linspace(-1.42, 1.42, 25):
        bead(model, on_cord((a + 0.83) / (2 * pi) % 1), 9.1 if abs(a) > 0.54 else 8.7, "f5eaff")

    for center, yaw in [((-222, 1743, 246), -0.5), ((297, 1789, 174), 0.78)]:
        clasp(model, center, 83, (sin(yaw), -0.067, cos(yaw)))

    model.group = "Girdle pendants"
    # The chain is carried across the front from the laced edge to the trailing hip.
    link(model, [(138, 1699, 255), (149, 1778, 290), (142, 1860, 302), (145, 1960, 320)], 4.2)
    for i, p in enumerate(
        [
            (144, 1704, 268),
            (149, 1782, 292),
            (145, 1947, 310),
            (253, 1972, 238),
            (330, 1978, 152),
            (-309, 1810, 158),
            (-262, 1834, 227),
        ]
    ):
        pendant(model, p, [17, 17, 24, 18, 24, 19, 18][i], (p[0] * 0.0015, 0, 1))
    for x, y, z, dx, dz, h, w in [
        (-319, 1843, 163, -30, 30, 117, 23),
        (-270, 1884, 263, -14, 34, 117, 22),
        (147, 1998, 340, 0, 15, 125, 24),
        (253, 2012, 291, 7, 33, 132, 24),
        (380, 2007, 186, 16, 36, 111, 19),
    ]:
        attach = on_cord((np.arcsin(np.clip(x / 342, -1, 1)) + 0.83) / (2 * pi) % 1)
        link(model, [attach, (x, y - 22, z - 4), (x, y, z)], 3.6)
        bead(model, [x, y - 5, z], 8.6)
        fringe(model, (x, y, z), h, w, (dx, dz))

    path = [(307, 1856, 164), (331, 1977, 156), (345, 2074, 152), (353, 2204, 172), (360, 2303, 193)]
    link(model, path, 4.4)
    for p in path[2:4]:
        pendant(model, p, 31, (0.54, 0, 0.84), "9472bc")
    for p in [(342, 2022, 155), (349, 2141, 165), (357, 2267, 182)]:
        bead(model, p, 10)
    bead(model, path[-1], 11)
    fringe(model, path[-1], 172, 30, (7, 27))


def band(model, path, height, points, depth):
    a = angles(points * 12)
    t = samples(9)
    corner = 2 * abs(np.mod(a * points / (2 * pi) + 0.5, 1) - 0.5)
    y = (t - 0.5) * height * (1 - 0.49 * corner) + 0.086 * height * sin(2 * a)
    grid = path(a, y, depth + 2 * sin(pi * t))
    tint = mix("fffaff", "9b84c4", 0.16 + 0.62 * corner + 0.23 * bell(t, 0.9, 0.13))
    model.surface("Silver lace", grid, tint, Finish.SILK, loop=True)
    for index in [0, -1]:
        inside = path(a, y[index], -0.65)
        rim = np.stack([inside[0], grid[index]])
        model.surface("Band lining", rim, "ad99c6", Finish.SILK, loop=True, reverse=index < 0)
    for row in (0, -1):
        cord(model, grid[row], 2.2, "705885", closed=True)
    for index in range(0, points * 12, 12):
        origin = grid[4, index]
        normal = unit(origin - grid[4, index - points * 6])
        stone(
            model,
            "Inlaid crystal",
            origin + normal * 1.6,
            (0.238 * height, 0.42 * height, 0.083 * height),
            mounting(normal),
            tint="baa2e2",
            count=4,
        )


def arm_jewels(model):
    first = len(model.parts)
    model.group = "Sleeve pendants"
    model.sphere("Armlet fastener", [333, 1137, 92], (25, 32, 19), "806493", Finish.SILVER, n=16, m=12)
    pendant(model, [337, 1135, 108], 26, (0.42, 0, 1))
    bead(model, [345, 1105, 104], 9.5)
    link(
        model,
        [
            (310, 1096, 106),
            (326, 1089, 101),
            (352, 1103, 105),
            (376, 1139, 94),
            (358, 1171, 105),
            (347, 1204, 117),
            (371, 1250, 121),
            (377, 1279, 130),
        ],
        4.5,
    )
    pendant(model, [353, 1195, 121], 17)
    for j in range(3):
        bead(model, [361 + j * 6, 1228 + 18 * j, 121 + j * 3], 7)
    bead(model, [377, 1272, 130], 7)
    fringe(model, [377, 1274, 130], 101, 16, (9, 14))

    model.group = "Bracelets"
    band(model, lambda a, y, d: arm(a, 1935 + y, d), 50, 6, 8)
    anchor = arm(-1.14, 1943, 11)
    link(model, [anchor, anchor + [-8, 41, 4], anchor + [-9, 65, 9]], 2.7)
    pendant(model, anchor + [-8, 38, 4], 11)
    fringe(model, anchor + [-10, 62, 6], 76, 11, (-4, 6))
    model.reflect(first)


def leg_jewels(model):
    model.group = "Garter"

    def crossed(a, y, d):
        return shin(SUPPORT, a, 2483 + y + 39 * sin(a), d)

    band(model, crossed, 41, 10, 4)
    a = angles(88)[0]
    line = shin(SUPPORT, a, 2565 + 53 * sin(a + 0.47), 5.5)
    cord(model, line, 6.2, "765984", closed=True)
    cord(model, shin(SUPPORT, a, 2561 + 53 * sin(a + 0.47), 10), 3, "fffaff", Finish.SILK, closed=True)
    for i in (-11, -6, 0):
        p = line[i]
        normal = [sin(a[i]), 0, cos(a[i])]
        bead(model, p + np.array(normal) * 3, 9)
    p = line[-1] + np.array([0, 0, 13])
    pendant(model, p, 15)
    pendant(model, p + [1, 41, 0], 11)
    bead(model, p + [1, 24, 0], 5.6)

    model.group = "Anklets"
    band(model, lambda a, y, d: shin(SUPPORT, a, 3727 + y, d), 62, 8, 4)
    anchor = shin(SUPPORT, -1.18, 3741, 7)
    link(model, [anchor, anchor + [-11, 34, 13], anchor + [-17, 90, 28], anchor + [-19, 122, 34]], 3.4)
    pendant(model, anchor + [-16, 68, 20], 15, [-0.614, 0, 1])
    bead(model, anchor + [-16, 108, 31], 8.2)
    fringe(model, anchor + [-20, 118, 37], 160, 22, (-7, 19))
    link(model, [(-162, 3734, 340), (-161, 3775, 350), (-160, 3830, 364)], 3)
    bead(model, [-161, 3782, 356], 7)
    fringe(model, [-161, 3785, 356], 96, 12, (1, 17))
    for section in [SUPPORT, TRAIL]:
        anklet = shin(section, a, 3998 - 21 * cos(a) + 10 * sin(2 * a), 5.3)
        cord(model, anklet, 5.9, "77678f", closed=True)
        cord(model, anklet + [0, -3, 1], 2.85, "fffbff", Finish.SILK, closed=True)
        pendant(model, anklet[0] + [0, 0, 5], 18)
        pendant(model, anklet[0] + [0, 41, 9], 10)
        bead(model, anklet[0] + [0, 24, 8], 5)
        for i in [6, -6]:
            bead(model, anklet[i] + [0, 0, 4], 8)
    model.group = "Shoe ornaments"
    for section in [SUPPORT, TRAIL]:
        origin, basis = foot_basis(section)
        clasp(model, origin + [0, 4292, 308] @ basis, 38, [0, -0.63, 0.78] @ basis)
        pendant(model, origin + [0, 4326, 332] @ basis, 10, [0, -0.46, 0.89] @ basis)


def gown_knots(model):
    model.group = "Sleeve knots"
    first = len(model.parts)
    clasp(model, [807, 3228, 115], 69, [-0.09, -0.06, 1])
    clasp(model, [865, 3372, -190], 63, [0.45, -0.21, -1])
    model.reflect(first)
    model.group = "Hem knots"
    for center, r, normal in [
        ([44, 3672, 459], 64, [-0.17, 0, 1]),
        ([156, 3911, 474], 62, [0.43, -0.13, 1]),
        ([594, 4108, 318], 77, [0.39, -0.22, 1]),
    ]:
        clasp(model, center, r, normal)


def jewelry(model: Sculpture):
    sash(model)
    arm_jewels(model)
    leg_jewels(model)
    gown_knots(model)
