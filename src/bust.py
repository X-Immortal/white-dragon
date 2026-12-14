"""Shoulder study with a stand collar, stitched silk panels and a detachable plinth."""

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

# Breadth and front/back extents at the neck, deltoids and cut of the bust.
BODY = [
    (645, 59, 86, -58),
    (718, 58, 83, -55),
    (770, 59, 79, -55),
    (814, 61, 80, -59),
    (847, 66, 84, -66),
    (862, 76, 91, -78),
    (875, 123, 102, -93),
    (890, 187, 117, -107),
    (901, 238, 129, -113),
    (920, 273, 144, -124),
    (953, 301, 165, -139),
    (1000, 316, 193, -149),
    (1050, 322, 218, -153),
    (1101, 329, 231, -153),
    (1129, 321, 231, -149),
    (1156, 297, 228, -144),
    (1182, 253, 216, -134),
    (1200, 205, 187, -119),
    (1210, 161, 152, -107),
]


def torso(a, y, extra=0):
    width, front, back = np.moveaxis(profile(BODY, y), -1, 0)
    x = (width + extra) * sin(a)
    z = (front + back) / 2 + ((front - back) / 2 + extra) * cos(a)
    z -= 33 * smooth(935, 1065, y) * bell(abs(x), 195, 30) * smooth(0.05, 0.72, cos(a))
    z += 5 * smooth(917, 963, y) * bell(abs(x), 90, 85) * smooth(0.37, 0.92, cos(a))
    return xyz(x, y, z)


def bodice(model):
    model.group = "Shoulders"
    a = angles(160)
    y = np.unique(np.r_[np.linspace(645, 1210, 112), np.arange(837, 931, 3)])[:, None]
    grid = torso(a, y)
    color = mix("fff0eb", "de999c", 0.16 + 0.35 * bell(y, 855, 55) + 0.23 * smooth(905, 1062, y))
    color = mix(color, "fffafa", 0.74 * bell(grid[..., 0], -243, 11) * bell(y, 944, 18))
    model.surface("Neck and shoulders", grid, color, Finish.SKIN, loop=True)
    model.group = "Silk"
    # The outer panel wraps around the arms. Its upper seam dips over the shoulder.
    # A continuous band rises from the neckline behind each cut-out.
    # Parametrize the front and rear panels by height so the shoulder openings
    # can narrow independently above and below the deltoid.
    y = np.r_[
        np.linspace(851, 876, 24, endpoint=False),
        np.linspace(876, 1075, 82, endpoint=False),
        np.linspace(1075, 1209, 46),
    ][:, None]
    ratio = profile(
        [
            (851, 1),
            (863, 1),
            (866, 0.97),
            (872, 0.80),
            (881, 0.61),
            (895, 0.47),
            (912, 0.432),
            (932, 0.445),
            (976, 0.482),
            (1022, 0.54),
            (1030, 0.59),
            (1042, 0.73),
            (1054, 0.86),
            (1063, 0.925),
            (1072, 0.98),
            (1075, 1),
            (1209, 1),
        ],
        y,
    )[..., 0]
    extent = arcsin(ratio)
    extent = np.where(y > 1053, pi / 2 - (pi / 2 - arcsin(0.86)) * smooth(1075, 1053, y) ** 0.67, extent)
    for rotation, label in [(0, "Halter"), (pi, "Back")]:
        arc = rotation + np.linspace(-1, 1, 89)[None, :] * extent
        grid = torso(arc, y, 5.2)
        color = mix("fffafe", "c7b5e2", 0.21 * abs(sin(arc)) + 0.2 * bell(y, 1190, 98))
        color = mix(color, "ddd3ef", 0.43 * bell(y, 870, 74))
        panel = model.surface(label, grid, color, Finish.SILK)
        along = torso(arc + 0.001, y, 5.2) - torso(arc - 0.001, y, 5.2)
        down = torso(arc, y + 0.1, 5.2) - torso(arc, y - 0.1, 5.2)
        panel.normals[:] = unit(np.cross(along, down)).reshape(-1, 3)
    # Rejoin across the cuff but leave the shoulder free.
    keep = ratio[:, 0] < 1
    h = np.r_[864.0, y[keep, 0], 1074.8]
    u = np.interp(h, y[:, 0], extent[:, 0])
    start = len(model.parts)
    for name, delta, extra, r, col, mat in [
        ("Violet edge", 0, 6, 4.3, "807097", Finish.SILVER),
        ("Front piping", 0.02, 7, 2.9, "fffcfe", Finish.SILK),
        ("Fine trim", 0.074, 7, 1.1, "b6a0d0", Finish.SILVER),
    ]:
        dy = delta * 110 * (smooth(994, 1034, h) - smooth(899, 873, h))
        da = delta * (0.35 + 0.65 * bell(h, 951, 69)) * smooth(1075, 1042, h) * smooth(865, 881, h)
        pts = torso(np.r_[u - da, pi - u[::-1] + da[::-1]], np.r_[h + dy, (h + dy)[::-1]], extra)
        model.stroke(
            name,
            [(x, y, z, r) for x, y, z in np.vstack((pts, pts[0]))],
            col,
            mat,
            n=9,
            steps=2,
            closed=True,
        )
    model.reflect(start)
    # Folded neck band, with the central notch cut into the leading edge.
    t = samples(40)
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
        [(1, 920, 1.3), (24, 946, 2.2), (62, 972, 2), (130, 1016, 1.4), (166, 1052, 0.2)],
        "b29ac3",
        Finish.SILVER,
    )
    stitch(
        "Shoulder seam",
        [(68, 907, 0.15), (88, 963, 1.1), (137, 1016, 1.8), (162, 1083, 2.3), (152, 1174, 0.15)],
        "c4b2d7",
        Finish.SILK,
        1.1,
    )
    for i in range(4):
        h = 996 + i * 42
        stitch(
            "Silk lacing",
            [(-2, h - 15, 0.1), (24, h + 2, 3.4), (0, h + 18, 2.3), (-28, h + 28, 0.1)],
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
    for y, r in [(891, 17), (931, 12), (968, 6), (1000, 4.3), (1044, 4.5), (1085, 4.6), (1126, 4.8)]:
        center = relief(0, y, 4)
        if r >= 10:
            center[2] += 6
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


def plinth(model):
    model.group = "Plinth"

    def lathe(name, profile, color, finish):
        # Listed from the top surface across the rim and back under the foot.
        a = angles(108)
        y, w, d, z = np.array(profile).T[:, :, None]
        model.surface(name, xyz(w * sin(a), y, z + d * cos(a)), color, finish, loop=True)

    lathe(
        "Bust edge",
        [
            (1188, 0.03, 0.03, 36),
            (1197, 216, 161, 36),
            (1198, 220, 165, 36),
            (1204, 214, 160, 36),
            (1212, 185, 142, 35),
            (1215, 165, 135, 35),
            (1216, 158, 130, 35),
            (1216, 0.05, 0.05, 35),
        ],
        "aa93c8",
        Finish.SILVER,
    )
    lathe(
        "Porcelain stem",
        [
            (1208, 0.04, 0.04, 35),
            (1208, 169, 128, 35),
            (1209, 177, 132, 35),
            (1223, 141, 110, 35),
            (1244, 111, 95, 35),
            (1267, 101, 88, 35),
            (1281, 104, 92, 35),
            (1296, 126, 105, 35),
            (1306, 158, 126, 35),
            (1307, 152, 121, 35),
            (1307, 0.04, 0.04, 35),
        ],
        "f6eeff",
        Finish.SILK,
    )
    lathe(
        "Amethyst inlay",
        [(1258, 104, 90, 35), (1260, 108, 94, 35), (1270, 108, 94, 35), (1272, 101, 87, 35)],
        "7f5f9e",
        Finish.ENAMEL,
    )
    lathe(
        "Foot",
        [
            (1294, 0.025, 0.025, 35),
            (1294, 150, 126, 35),
            (1302, 158, 142, 35),
            (1314, 180, 158, 35),
            (1318, 205, 173, 35),
            (1329, 223, 195, 35),
            (1340, 226, 198, 35),
            (1344, 218, 187, 35),
            (1344, 0.05, 0.05, 35),
        ],
        "e3d9f3",
        Finish.SILK,
    )
    lathe(
        "Silver edge",
        [(1324, 216, 187, 35), (1327, 224, 195, 35), (1332, 226, 198, 35), (1336, 226, 198, 35)],
        "ac96c5",
        Finish.SILVER,
    )


def bust(model: Sculpture):
    bodice(model)
    plinth(model)
