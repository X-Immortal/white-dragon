"""Fitted silk collar and bodice. The panel seams and beadwork use the same cross sections."""

import numpy as np
from numpy import arcsin, cos, pi, sin

from mesh import (
    Finish,
    Sculpture,
    angles,
    bell,
    mix,
    profile,
    samples,
    smooth,
    spline,
    unit,
    xyz,
)
from ornaments import stone

# Height, half breadth, front and rear extents.
BODY = [
    (645, 59, 86, -58),
    (718, 58, 83, -55),
    (770, 59, 79, -55),
    (814, 61, 80, -59),
    (847, 66, 84, -66),
    (862, 76, 91, -78),
    (875, 123, 102, -93),
    (890, 190, 117, -107),
    (901, 237, 127, -110),
    (919, 255, 142, -116),
    (949, 264, 158, -121),
    (986, 251, 187, -128),
    (1024, 228, 238, -132),
    (1074, 220, 306, -135),
    (1127, 228, 342, -134),
    (1165, 230, 347, -130),
    (1206, 224, 338, -123),
    (1240, 208, 309, -113),
    (1272, 193, 288, -100),
    (1336, 176, 282, -80),
    (1414, 163, 278, -64),
    (1466, 171, 277, -72),
    (1515, 190, 274, -90),
    (1586, 223, 276, -123),
    (1670, 259, 282, -166),
    (1752, 290, 293, -196),
    (1818, 307, 298, -221),
    (1925, 319, 300, -236),
    (2030, 320, 298, -242),
]


def torso(a, y, extra=0):
    width, front, back = np.moveaxis(profile(BODY, y), -1, 0)
    x = (width + extra) * sin(a)
    z = (front + back) / 2 + ((front - back) / 2 + extra) * cos(a)
    cup = bell(y, 1164, 119) * smooth(0.08, 0.78, cos(a))
    z += cup * (39 * bell(abs(x), 128, 83) - 12 * bell(x, 0, 54))
    z += 7 * bell(y, 943, 37) * bell(abs(x), 122, 61) * smooth(0.22, 1, cos(a))
    return xyz(x, y, z)


def neckline(y):
    # Angle from centre front to the open shoulder, measured around the rib cage.
    return profile(
        [
            (851, 1.57),
            (866, 1.27),
            (880, 0.703),
            (905, 0.407),
            (931, 0.452),
            (966, 0.568),
            (1006, 0.80),
            (1038, 1.035),
            (1064, 1.266),
            (1100, pi / 2),
            (1514, pi / 2),
            (1546, 1.22),
            (1593, 0.952),
            (1651, 0.8),
            (1699, 0.749),
            (1740, 0.915),
            (1776, 1.34),
            (1786, pi / 2),
            (2030, pi / 2),
        ],
        y,
    )[..., 0]


def bodice(model: Sculpture) -> None:
    model.group = "Torso"
    a = angles(112)
    y = np.linspace(1480, 1810, 37)[:, None]
    model.surface("Hip openings", torso(a, y), mix("fff0eb", "de999c", 0.16), Finish.SKIN, loop=True)

    # Skin revealed along the inner edge of each armhole.
    y = np.linspace(907, 1120, 44)[:, None]
    armhole = torso(a, y)
    armhole[..., 0] *= 1 - 0.38 * smooth(1015, 916, y)
    armhole[..., 2] *= 1 - 0.27 * smooth(978, 919, y)
    model.surface(
        "Armholes",
        armhole,
        mix("ffefe8", "e29b9e", 0.13 + 0.14 * bell(y, 1055, 40)),
        Finish.SKIN,
        loop=True,
    )
    model.group = "Silk"
    # The opaque lining overlaps the tops of the thighs under the sash.
    h = np.linspace(1802, 1996, 14)[:, None]
    model.surface(
        "Hip lining", torso(a, h, -30 - 28 * smooth(1860, 1960, h)), "e3d3ee", Finish.SILK, loop=True
    )
    y = np.unique(np.r_[np.linspace(851, 2030, 144), np.arange(851, 920, 3), 1100, 1514, 1786])[:, None]
    extent = neckline(y)
    for rotation, label in [(0, "Halter"), (pi, "Back")]:
        arc = rotation + np.linspace(-1, 1, 89)[None, :] * extent
        grid = torso(arc, y, 5.2)
        color = mix("fffafe", "bdabdc", 0.23 * abs(sin(arc)))
        color = mix(color, "ddd3ef", 0.43 * bell(y, 870, 74))
        # Soft inverted scallops at the lower edge of the fitted bust.
        x = abs(grid[..., 0])
        seam = 1225 + 43 * bell(x, 144, 89)
        shade = 0.21 * smooth(1161, 1182, y) * smooth(1327, 1217, y)
        shade = shade + 0.18 * bell(y, seam, 21) + 0.09 * bell(x, 0, 9) * bell(y, 1406, 84)
        # Tension at the two laced seams gathers the silk above the diagonal sash.
        fold = y + 0.68 * abs(grid[..., 0] - 37) - 0.18 * grid[..., 0]
        for height, width in [(1720, 27), (1815, 33), (1886, 19)]:
            shade += 0.205 * smooth(height - 1.65 * width, height, fold) * smooth(height + 17, height, fold)
            shade -= 0.064 * bell(fold, height + 23, 19)
        dart = x - (143 - 0.22 * (y - 1280))
        shade += 0.17 * bell(dart, 0, 13) * bell(y, 1420, 142)
        shade += 0.085 * bell(x, 205, 32) * bell(y, 1070, 91)
        shade -= 0.12 * bell(y, 1118 - 0.35 * x, 15) * bell(x, 125, 65)
        color = mix(color, "ac96cd", shade * smooth(0.07, 0.7, cos(arc)))
        panel = model.surface(label, grid, color, Finish.SILK)
        along = torso(arc + 0.001, y, 5.2) - torso(arc - 0.001, y, 5.2)
        down = torso(arc, y + 0.1, 5.2) - torso(arc, y - 0.1, 5.2)
        panel.normals[:] = unit(np.cross(along, down)).reshape(-1, 3)
    start = len(model.parts)
    for section in [(865, 1100), (1514, 1786)]:
        h = np.linspace(*section, 70)
        a_edge = neckline(h)
        for name, da, extra, r, col, mat in [
            ("Violet edge", 0, 6, 3.6, "8e789e", Finish.SILVER),
            ("Piping", 0.018, 7, 2.7, "fffcfe", Finish.SILK),
            ("Fine trim", 0.061, 6, 1.3, "c5afd6", Finish.SILVER),
        ]:
            for u in [a_edge - da, pi - a_edge + da]:
                points = torso(u, h, extra)
                model.stroke(name, np.c_[points, np.full(len(h), r)], col, mat, n=8, steps=1)
    model.reflect(start)

    # Folded neck band, with the central notch cut into the leading edge.
    t = samples(32)
    v = cos(a)
    top = 789 + 43 * bell(sin(a), 0, 0.39) * smooth(0.45, 1, v) + 4 * sin(a) ** 2
    y = top + (867 - 7 * smooth(0.8, 1, v) - top) * t
    w = 69 + 8 * (1 - t) ** 4 + 12 * t**4 + 16 * t**7
    d = 77 + 5 * (1 - t) ** 4 + 10 * t**3 + 4 * t**7
    grid = xyz(w * sin(a), y, 9 + d * v)
    c = mix("eee7ff", "aa98c9", 0.18 + 0.37 * smooth(0.84, 0.07, t) + 0.21 * bell(t, 0.985, 0.04))
    model.surface("Stand collar", grid, c, Finish.SILK, loop=True)
    for name, j, r, col, mat in [
        ("Rim", 0, 4.3, "81709a", Finish.SILVER),
        ("Fold", 3, 2.7, "f6f1ff", Finish.SILK),
        ("Collar seam", -1, 2.6, "ac9dc8", Finish.SILVER),
    ]:
        rim = grid[j]
        model.stroke(
            name,
            [(x, y, z, r) for x, y, z in np.vstack((rim, rim[0]))],
            col,
            mat,
            n=8,
            steps=1,
            closed=True,
        )

    def relief(x, y, depth=0):
        w = profile(BODY, y)[..., 0]
        a = arcsin(np.clip(x / (w + 5.2), -0.997, 0.997))
        return torso(a, y, 5.2) + [0, 0, depth]

    def stitch(name, keys, color, mat, offset=4):
        u = spline(keys, np.linspace(0, 1, len(keys) * 5))
        line = relief(u[:, 0], u[:, 1], offset)
        model.stroke(name, np.column_stack([line, u[:, 2]]), color, mat, n=8, steps=1)

    start = len(model.parts)
    # Brooch and the embroidered V at the base of the collar.
    stitch(
        "Band edging",
        [(1, 886, 1), (24, 909, 6), (66, 943, 6), (94, 964, 5), (107, 973, 1)],
        "9281a6",
        Finish.SILVER,
    )
    stitch(
        "Band",
        [(0, 889, 4), (23, 909, 10), (64, 945, 10), (89, 961, 11), (101, 967, 6)],
        "fffbff",
        Finish.SILK,
        9,
    )
    stitch(
        "Filigree",
        [(1, 920, 1.3), (24, 946, 2.2), (62, 972, 2), (130, 1016, 1.4), (167, 1041, 0.2)],
        "b29ac3",
        Finish.SILVER,
    )
    stitch(
        "Shoulder seam",
        [(106, 956, 0.15), (145, 1008, 1.2), (169, 1093, 1.9), (172, 1193, 1.9), (155, 1265, 1.2)],
        "c4b2d7",
        Finish.SILK,
        1.1,
    )
    for i in range(5):
        h = 992 + i * 42
        stitch(
            "Silk lacing",
            [(-2, h - 15, 0.1), (24, h + 2, 2.8), (0, h + 18, 2.05), (-28, h + 28, 0.1)],
            "cdbada",
            Finish.SILK,
            1.45 + i * 0.09,
        )
    model.reflect(start)
    model.group = "Brooch"
    start = len(model.parts)
    model.stroke(
        "Butterfly frame",
        [
            (0, 846, 93, 3),
            (13, 829, 92, 3),
            (28, 823, 89, 3.5),
            (34, 838, 87, 3.5),
            (32, 856, 90, 3.5),
            (18, 861, 99, 3.5),
            (0, 848, 102, 3),
        ],
        "9885b4",
        Finish.SILVER,
        n=10,
        steps=5,
    )
    stone(model, "Lavender cabochon", np.array([18, 843, 95]), (14.1, 15.8, 7.6), tint="8772b0", count=8)
    model.stroke(
        "Brooch vine",
        [
            (0, 850, 102, 1.6),
            (15, 871, 123, 2.5),
            (31, 887, 136, 2.6),
            (13, 904, 152, 2.7),
            (0, 895, 153, 1.5),
        ],
        "9281a6",
        Finish.SILVER,
    )
    model.reflect(start)
    model.sphere("Knot", (0, 846, 105), (7, 13, 7), "765685", Finish.SILVER)
    stitch(
        "Centre seam",
        [(0, 897, 1.5), (0, 957, 1.7), (0, 1043, 1.6), (0, 1136, 1.7), (0, 1182, 0.5)],
        "d2bfdc",
        Finish.SILK,
        1.4,
    )
    for y, r in [
        (891, 17),
        (931, 12),
        (968, 6),
        (1000, 4.3),
        (1044, 4.5),
        (1085, 4.6),
        (1126, 4.8),
        (1164, 4.6),
    ]:
        center = relief(0, y, 3)
        if r >= 10:
            center[2] += 3
            model.stroke(
                "Diamond setting",
                [
                    (*center + [dx * r * 1.20, dy * r * 1.36, dy * r * 0.86], 2.45)
                    for dx, dy in [(0, -1), (1, 0), (0, 1), (-1, 0), (0, -1)]
                ],
                "a18cb8",
                Finish.SILVER,
                n=10,
                steps=3,
                closed=True,
            )
        stone(model, "Pendant", center, (r, 1.26 * r, 0.60 * r), tint="a690ca", count=4 if r > 10 else 8)

    model.group = "Bodice embroidery"
    start = len(model.parts)
    stitch(
        "Underbust piping",
        [(0, 1236, 1), (75, 1254, 1.6), (132, 1266, 1.9), (176, 1255, 1.3), (199, 1234, 0.2)],
        "b4a0ca",
        Finish.SILK,
        1.4,
    )
    for i in range(2):
        y = 1254 + i * 79
        stitch(
            "Vine",
            [(0, y - 35, 0.5), (14, y - 16, 2.2), (24, y, 3.2), (15, y + 15, 2.3), (0, y + 39, 1)],
            "9b84b4",
            Finish.SILVER,
        )
        stone(model, "Vine stone", relief(4, y, 1.9), (6.3, 13, 4), tint="c3a1e8", count=4)
    for off, r, col in [(0, 5, "9b84b8"), (0.026, 4, "f3eeff"), (0.075, 2, "d3bfe0")]:
        h = np.linspace(1260, 1728, 69)
        u = (
            profile(
                [(1260, 0.84), (1350, 0.97), (1410, 0.74), (1528, 0.61), (1630, 0.522), (1728, 0.521)], h
            )[:, 0]
            + off
        )
        line = torso(u, h, 7.6)
        model.stroke("Laced seam", np.c_[line, np.full(len(line), r)], col, Finish.SILK, n=8, steps=1)
    for i in range(5):
        y = 1406 + i * 60
        w = profile(BODY, y)[0]
        x = (w + 5.2) * sin([0.73, 0.69, 0.61, 0.57, 0.56][i])
        dx = [1, 5, 11, 13, 15][i]
        for side in [-1, 1]:
            stitch(
                "Cross stitch",
                [(x + side * (dx + 8), y - 30, 1), (x, y, 2.9), (x - side * (dx - 1) + 9, y + 30, 2)],
                "b39acc",
                Finish.SILK,
                5,
            )
        stone(model, "Lace pearl", relief(x, y, 7), (6, 8, 6), tint="dac4f6", count=6)
    model.reflect(start)
    for y in [1219, 1294, 1370]:
        stone(model, "Drop", relief(0, y, 5), (6.4, 12, 5.8), tint="9176b4", count=6)
