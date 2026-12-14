"""Layered locks with an anchored parting, tapered flyaways and hand-placed shine bands."""

import numpy as np
from numpy import cos, pi, sin

from mesh import (
    Finish,
    Sculpture,
    angles,
    bell,
    mix,
    samples,
    smooth,
    spline,
    unit,
    xyz,
)


def lock(model: Sculpture, name, points, *, tone=0, thin=False, steps=7, shine=1):
    # Each key controls position, half width, thickness and angle around the head.
    knots = np.array(points, dtype=float)
    t = samples(steps * (len(knots) - 1) + 1)
    curve = spline(knots, t[:, 0])
    center = curve[:, :3]
    roll = np.radians(curve[:, 5])
    tangent = unit(np.gradient(center, axis=0))
    radial = unit(np.cross(xyz(cos(roll), 0, -sin(roll)), tangent))
    lateral = unit(np.cross(tangent, radial))
    a = angles(12 if thin else 40)
    s = sin(a)
    c = cos(a)
    width = np.maximum(0.045, curve[:, 3:4])
    depth = np.maximum(0.045, curve[:, 4:5])
    # Flatten the edge of the lock and roll its central ridge under the part.
    cross = c * (0.82 + 0.18 * c * c)
    cross = cross + 0.028 * c * bell(s, 0.49 - 0.15 * cos(6 * t), 0.16)
    grid = (
        center[:, None, :]
        + lateral[:, None, :] * (s * width)[..., None]
        + radial[:, None, :] * (cross * depth)[..., None]
    )
    x, y, z = np.moveaxis(grid, -1, 0)
    # The comb holds the left side against the temple, leaving room for the pearl knot.
    comb = smooth(149, 258, x) * bell(y, 492, 162) * smooth(-172, -18, z)
    x -= 32 * comb
    z -= 13 * comb
    if model.group == "Fringe":
        z -= 23 * smooth(225, 317, z) * bell(y, 538, 107)
        z -= 15 * smooth(223, 329, z) * bell(y, 391, 115)
        # The centre locks follow the recessed bridge down to the brow.
        bend = smooth(406, 611, y) * smooth(780, 700, y)
        z -= 31 * bend * smooth(163, 244, z) * bell(x, 0, 142)
        y += 3 * bell(x, 0, 105) * smooth(200, 242, z) * smooth(470, 604, y)
    base = mix("fffaff", "baa2e0", 0.14 + tone * 0.39 + 0.27 * smooth(0.73, -0.24, c))
    shade = 0.32 * smooth(0.18, 1.0, s) * smooth(0.06, 0.24, t) + 0.08 * bell(s, -0.8, 0.16)
    shade += 0.20 * bell(s, 0.69 + 0.22 * sin(t * 5), 0.16) * smooth(0.5, 0.94, t)
    shade += 0.26 * bell(t, 0.035, 0.13)
    shade += 0.17 * bell(s, 0.70 - 0.13 * cos(6 * t), 0.075) * bell(t, 0.53, 0.34)
    shade += 0.16 * bell(s, -0.51 + 0.07 * cos(5 * t), 0.13) * bell(t, 0.72, 0.29)
    shade += 0.15 * bell(y, 350, 68) + 0.12 * bell(y, 544, 62)
    shade += 0.04 * bell(y, 879, 112)
    pigment = mix(base, "c2acdf", shade)
    if model.group == "Fringe":
        # At the roots, light rolls off the two arches either side of the part.
        arch = 267 + 0.008 * (abs(x) - 24) ** 2
        arch_shadow = bell(y, arch, 15) * bell(abs(x), 41, 32) * smooth(125, 202, z)
        pigment = mix(pigment, "967aca", 0.27 * arch_shadow)
    # The broad broken specular stripe lands at the same height across adjacent locks.
    high = 428 - 24 * abs(s) - 14 * cos(s * 6.1 + roll[:, None] * 2.3) - 0.09 * abs(grid[..., 0])
    ribbon = 0.95 * bell(y, high, 30) * smooth(1.0, 0.52, abs(s))
    ribbon += 0.49 * bell(s, -0.13, 0.065) * bell(y, high + 24, 47)
    ribbon += 0.54 * bell(y, high + 32, 8) * bell(s, 0.06, 0.49)
    ribbon += 0.45 * bell(s, 0.32 + 0.13 * cos(7 * t), 0.056) * bell(y, 420, 122)
    ribbon += 0.66 * bell(s, -0.32 + 0.15 * sin(t * 4), 0.12) * bell(y, 891, 264)
    pigment = mix(pigment, "ffffff", np.minimum(1, ribbon * shine))
    pigment += 0.10 * np.maximum(0, ribbon * shine - 0.28)[..., None]
    pigment = mix(pigment, "9986bd", 0.30 * smooth(0.9, 1.0, abs(s)) + 0.18 * smooth(0.88, 1.0, t))
    model.surface(name, grid, pigment, Finish.HAIR, loop=True)
    if not thin and tone < 0.9 and name not in ("Centre underlock", "Crest curl"):
        # Embed tapered highlights and fine grooves along the same mesh meridians.
        for index, from_t, to_t, radius, tint in [
            (5, 0.23, 0.9, 0.84, "b9a6d2"),
            (-2, 0.28, 0.67, 1.12, "fffdff"),
        ]:
            mask = (t[:, 0] > from_t) & (t[:, 0] < to_t)
            width_t = smooth(from_t, from_t + 0.17, t) * smooth(to_t, to_t - 0.19, t)
            if tint == "fffdff":
                width_t *= 0.9 + 0.65 * bell(y[:, index, None], 400, 102)
            path = np.column_stack([grid[mask, index], width_t[mask] * radius])
            model.stroke("Glaze" if index < 0 else "Fine strand", path, tint, Finish.INK, n=6, steps=1)


def cap(model):
    # The crown closes at the part. The front edge dives into the fringe.
    a = angles(112)
    t = samples(62)
    arc = t * (pi * 0.52 - 0.39 * smooth(0.0, 1.0, cos(a))) + 0.0002
    x = 239 * sin(arc) * sin(a)
    y = 534 - 332 * cos(arc)
    z = -24 + 287 * sin(arc) * cos(a)
    paint = mix("fffaff", "c6b6e1", 0.11 + 0.22 * smooth(350, 530, y) + 0.05 * cos(15 * a + 1.5 * t))
    model.surface("Crown", xyz(x, y, z), paint, Finish.HAIR, loop=True)


def fringe(model: Sculpture):
    model.group = "Fringe"
    lock(
        model,
        "Centre underlock",
        [
            (6, 231, 119, 1, 1, 0),
            (8, 279, 194, 41, 31, 0),
            (7, 373, 249, 53, 36, 1),
            (10, 450, 268, 49, 32, 2),
            (10, 524, 270, 33, 20, 4),
            (5, 580, 257, 18, 11, 5),
            (-30, 622, 237, 0, 0, 6),
        ],
        tone=0.35,
    )
    lock(
        model,
        "Sickle",
        [
            (2, 238, 155, 1, 1, 0),
            (16, 275, 218, 26, 17, 2),
            (22, 338, 267, 41, 24, 3),
            (22, 429, 293, 43, 23, 8),
            (24, 507, 289, 30, 16, 8),
            (21, 550, 275, 15, 9, 7),
            (5, 588, 264, 0, 0, 7),
        ],
    )
    lock(
        model,
        "Centre fringe",
        [
            (-5, 247, 183, 1, 1, 0),
            (-13, 288, 239, 16, 13, -2),
            (-27, 361, 284, 33, 20, -3),
            (-29, 439, 297, 39, 23, -4),
            (-24, 517, 303, 31, 18, -7),
            (-12, 571, 295, 22, 14, -7),
            (13, 600, 279, 10, 6, -10),
            (36, 621, 252, 0.03, 0.03, -10),
        ],
    )
    lock(
        model,
        "Crossing wisp",
        [
            (-7, 270, 204, 0.2, 0.2, -4),
            (-23, 349, 282, 7, 6, -7),
            (-31, 426, 315, 10, 6, -5),
            (-20, 493, 324, 9, 5, 0),
            (3, 535, 311, 5, 3, 5),
            (33, 561, 292, 0, 0, 6),
        ],
        thin=True,
    )
    lock(
        model,
        "Fringe fibre",
        [
            (-47, 375, 268, 0.1, 0.1, -12),
            (-65, 450, 290, 7, 5, -14),
            (-65, 512, 291, 7, 5, -17),
            (-54, 558, 276, 4, 3, -13),
            (-34, 592, 257, 0, 0, -7),
        ],
        thin=True,
    )
    for sign in [1, -1]:

        def strand(name, keys, sign=sign, **params):
            lock(model, name, [(x * sign, y, z, w, d, r * sign) for x, y, z, w, d, r in keys], **params)

        lift = 9 if sign == 1 else 0
        strand(
            "Temple arch",
            [
                (6, 250, 119, 1, 1, 7),
                (38, 249, 173, 32, 26, 10),
                (86, 305, 230, 48, 29, 17),
                (113, 386, 252, 49, 25, 25),
                (129, 472, 251, 42, 19, 28),
                (147, 530, 221, 29, 14, 30),
                (162, 567 - lift, 179, 13, 7, 36),
                (179, 581 - lift, 150, 0.05, 0.06, 43),
            ],
        )
        strand(
            "Parting curl",
            [
                (3, 241, 168, 0.04, 0.04, 0),
                (40, 278, 213, 19, 10, 9),
                (65, 340, 266, 18, 12, 13),
                (79, 426, 283, 17, 10, 18),
                (101, 506, 268, 9, 7, 21),
                (121, 566 - lift, 238, 0.1, 0.1, 26),
            ],
            thin=True,
        )
        strand(
            "Brow wisp",
            [
                (107, 365, 242, 0.05, 0.05, 23),
                (106, 453, 265, 10, 6, 25),
                (119, 511, 249, 9, 7, 23),
                (130, 555, 231, 6, 4, 24),
                (135, 581 - lift, 204, 0.03, 0.03, 26),
            ],
            thin=True,
            tone=0.23,
        )
        strand(
            "Cheek frame",
            [
                (3, 258, 99, 0.08, 0.08, 3),
                (59, 237, 142, 24, 20, 12),
                (110, 272, 179, 44, 30, 22),
                (160, 355, 208, 50, 29, 31),
                (191, 455, 184, 48, 28, 40),
                (207, 537, 102, 45, 24, 50),
                (202, 586, 79, 41, 23, 57),
                (187, 621, 80, 36, 22, 51),
                (163, 649, 103, 28, 15, 46),
                (141, 675 + sign * 4, 138, 16 + sign * 2, 8, 39),
                (121, 688 + sign * 5, 162, 6 + sign, 4, 35),
                (100 - sign * 4, 693 + sign * 4, 180 + sign * 3, 0.03, 0.03, 32),
            ],
        )
        strand(
            "Cheek flick",
            [
                (182, 449, 199, 0.1, 0.1, 39),
                (188, 541, 131, 15, 10, 40),
                (180, 592, 103, 11, 7, 52),
                (154, 637, 131, 5, 4, 49),
                (116, 667 - sign * 2, 165, 0.1, 0.1, 32),
            ],
            thin=True,
        )
        strand(
            "Long side curl",
            [
                (6, 245, 72, 0.12, 0.12, 10),
                (85, 233, 119, 24, 19, 21),
                (160, 293, 149, 45, 36, 29),
                (218, 385, 127, 52, 32, 42),
                (234, 507, 86, 56, 35, 52),
                (221, 619, 58, 49, 36, 59),
                (191, 718, 94, 38, 26, 46),
                (151, 779, 112, 16, 11, 38),
                (103 - sign * 8, 798, 125, 0.04, 0.04, 35),
            ],
            tone=0.10,
        )
        strand(
            "Side curl fibre",
            [
                (223, 415, 140, 0.02, 0.02, 41),
                (245, 518, 104, 9, 6, 48),
                (242, 620, 88, 10, 6, 47),
                (221, 698, 114, 6, 4, 47),
                (178, 754, 147, 0.04, 0.04, 40),
            ],
            thin=True,
        )
        strand(
            "Shoulder curl",
            [
                (159, 309, 42, 0.1, 0.1, 38),
                (220, 428, 28, 44, 33, 52),
                (239, 568, 8, 49, 32, 62),
                (244, 669, 25, 44, 34, 61),
                (229, 746, 73, 43, 31, 54),
                (191, 828, 129, 36, 24, 41),
                (185 + sign * 8, 902, 157, 27, 22, 26),
                (205 + sign * 9, 968, 169, 16, 13, 22),
                (231 + sign * 11, 1011, 161, 0.02, 0.02, 18),
            ],
            tone=0.13,
        )
        strand(
            "Shoulder fibre",
            [
                (221, 693, 74, 0.03, 0.03, 49),
                (198, 762, 116, 11, 7, 51),
                (174, 825, 151, 11, 7, 44),
                (157, 903, 167, 7, 4, 33),
                (171 + sign * 7, 970, 166, 0.08, 0.08, 18),
            ],
            thin=True,
        )
        strand(
            "Outward tip",
            [
                (226, 526, 20, 0.02, 0.02, 64),
                (254, 625, 30, 13, 10, 63),
                (259, 704, 78, 13, 9, 56),
                (246, 794, 99, 8, 6, 48),
                (259, 867, 97, 0.05, 0.04, 39),
            ],
            thin=True,
        )


def cowlick(model):
    model.group = "Parting"
    # The small return curl rises out of the central seam.
    lock(
        model,
        "Crest curl",
        [
            (0, 248, 111, 1.6, 1.6, 0),
            (0, 226, 115, 6, 6, 8),
            (13, 205, 134, 12, 10, 24),
            (34, 176, 145, 17.5, 13.5, 37),
            (44, 145, 139, 20, 15.5, 40),
            (35, 118, 121, 18, 14, 40),
            (12, 102, 99, 15, 11.5, 38),
            (-16, 98, 78, 11.5, 8.5, 37),
            (-39, 107, 59, 6, 4.7, 36),
            (-55, 120, 48, 0.055, 0.055, 35),
        ],
        steps=10,
    )


def hair(model: Sculpture):
    model.group = "Hair"
    cap(model)
    fringe(model)
    cowlick(model)

    back(model)


def back(model):
    model.group = "Underlayer"
    lock(
        model,
        "Nape",
        [
            (0, 277, -73, 35, 22, 180),
            (0, 430, -156, 191, 92, 180),
            (0, 573, -179, 202, 93, 180),
            (0, 724, -177, 213, 99, 180),
            (0, 853, -191, 225, 91, 180),
            (0, 1015, -206, 204, 73, 180),
            (0, 1111, -222, 114, 53, 180),
            (0, 1184, -220, 0, 0, 180),
        ],
        tone=1.1,
        shine=0.1,
    )
    inner = len(model.parts)
    lock(
        model,
        "Under curl",
        [
            (111, 409, -49, 2, 2, 96),
            (179, 558, -72, 94, 44, 113),
            (172, 665, -117, 85, 48, 125),
            (154, 791, -84, 87, 47, 131),
            (169, 903, -68, 81, 41, 132),
            (137, 1042, -103, 48, 35, 145),
            (141, 1123, -107, 0, 0, 152),
        ],
        tone=1.18,
        shine=0.2,
    )
    lock(
        model,
        "Ear veil",
        [
            (174, 413, -8, 0.2, 0.2, 88),
            (203, 530, -28, 60, 37, 92),
            (176, 616, -113, 49, 19, 107),
            (206, 696, -42, 49, 26, 95),
            (187, 788, 38, 34, 21, 78),
            (202, 884, 69, 0.04, 0.04, 61),
        ],
        tone=0.77,
    )
    lock(
        model,
        "Shoulder underlayer",
        [
            (160, 541, -105, 0.08, 0.08, 108),
            (188, 677, -116, 44, 36, 128),
            (231, 799, -126, 69, 54, 138),
            (273, 930, -116, 81, 55, 151),
            (311, 1040, -101, 73, 43, 146),
            (290, 1120, -116, 48, 29, 139),
            (230, 1171, -150, 0.03, 0.03, 140),
        ],
        tone=0.86,
        shine=0.26,
    )
    model.reflect(inner)

    model.group = "Back hair"
    lock(
        model,
        "Centre back",
        [
            (0, 229, 119, 2, 2, 180),
            (-4, 212, 10, 69, 21, 180),
            (-19, 237, -159, 103, 32, 180),
            (-18, 334, -249, 106, 34, 180),
            (-8, 494, -293, 104, 37, 179),
            (6, 657, -300, 94, 38, 178),
            (21, 798, -282, 78, 34, 179),
            (9, 923, -251, 60, 26, 180),
            (-18, 1011, -249, 32, 20, 183),
            (-64, 1102, -255, 0.04, 0.04, 180),
        ],
    )
    for side in [1, -1]:

        def strand(name, keys, side=side, **params):
            lock(model, name, [(x * side, y, z, w, d, r * side) for x, y, z, w, d, r in keys], **params)

        phase = side * 37
        strand(
            "Crown to nape",
            [
                (1.4, 232, 119, 1, 1, 143),
                (43, 222, 46, 48, 24, 149),
                (100, 235, -78, 74, 25, 151),
                (135, 281, -184, 86, 35, 151),
                (153, 415, -247, 84, 40, 148),
                (158, 584, -261, 85, 41, 149),
                (148, 719, -271, 87, 39, 157),
                (107, 856, -287, 83, 38, 163),
                (58 + phase, 981, -307 - 27 * side, 72, 33, 172),
                (8 + phase, 1094, -295 - 21 * side, 53, 27, 181),
                (5 + phase, 1180, -246 - 21 * side, 30, 21, 187),
                (61 + phase, 1243 + phase, -193, 0.05, 0.05, 194),
            ],
        )
        strand(
            "Mantle",
            [
                (3, 232, 117, 0.5, 0.5, 99),
                (96, 231, 56, 59, 22, 112),
                (173, 287, -47, 78, 32, 124),
                (212, 398, -102, 94, 38, 125),
                (213, 545, -151, 79, 32, 123),
                (231, 688, -175, 85, 41, 128),
                (242, 808, -211, 96, 54, 131),
                (234, 950, -236, 101, 53, 137),
                (185, 1030, -283, 83, 43, 144),
                (127, 1124 + phase * 0.38, -311, 67, 36, 158),
                (119, 1218 + phase * 0.3, -289, 43, 25, 169),
                (148, 1267 + phase * 0.2, -230, 15, 10, 171),
                (189, 1269 + phase * 0.2, -207, 0.04, 0.04, 163),
            ],
            tone=0.14,
        )
        strand(
            "Outer wave",
            [
                (146, 282, 36, 0.1, 0.1, 106),
                (214, 376, -15, 65, 30, 100),
                (221, 511, -72, 50, 27, 105),
                (216, 628, -131, 43, 24, 117),
                (253, 740, -137, 52, 29, 110),
                (315, 831, -162, 69, 36, 120),
                (374, 925, -146, 89, 40, 121),
                (382, 1018, -161, 82, 39, 126),
                (313, 1119, -180, 65, 37, 146),
                (231, 1214 + phase * 0.35, -167, 37, 27, 149),
                (242, 1261 + phase * 0.35, -125, 17, 13, 132),
                (274, 1268 + phase * 0.35, -102, 0, 0, 128),
            ],
        )
        strand(
            "Outer ribbon",
            [
                (215, 431, -52, 0.2, 0.2, 100),
                (244, 551, -66, 17, 12, 105),
                (251, 655, -186, 24, 17, 120),
                (298, 747, -152, 21, 15, 121),
                (373, 813, -91, 21, 15, 96),
                (430, 897, -38, 21, 15, 79),
                (465, 975 + phase * 0.6, -53, 13, 9, 81),
                (432, 1060 + phase * 0.6, -97, 6, 5, 106),
                (343, 1074 + phase * 0.6, -146, 0.02, 0.02, 138),
            ],
            tone=0.1,
        )
        strand(
            "Rear fibre",
            [
                (178, 390, -203, 0.1, 0.1, 135),
                (212, 551, -264, 18, 10, 133),
                (226, 722, -280, 20, 12, 134),
                (202, 812, -293, 19, 11, 144),
                (142, 908, -330, 17, 10, 156),
                (94, 992, -354, 8, 6, 165),
                (82, 1099, -321, 0.03, 0.03, 173),
            ],
            thin=True,
        )
        strand(
            "Wind curl",
            [
                (156, 311, -56, 0.02, 0.02, 92),
                (225, 452, -87, 26, 14, 93),
                (249, 569, -141, 26, 16, 100),
                (289, 689, -168, 30, 17, 112),
                (333, 770, -199, 29, 17, 118),
                (399, 805, -225, 16, 11, 131),
                (458, 797 + phase * 0.12, -244, 7, 5, 143),
                (477, 778 + phase * 0.12, -265, 0, 0, 151),
            ],
        )
        strand(
            "Trailing filament",
            [
                (218, 443, -13, 0.02, 0.02, 77),
                (286, 515, -116, 9, 7, 95),
                (315, 624, -191, 8, 5, 107),
                (337, 743, -193, 6, 4, 119),
                (395, 791, -220, 4, 3, 137),
                (459, 791, -229, 0.03, 0.03, 132),
            ],
            thin=True,
            tone=0.18,
        )
        strand(
            "Arc",
            [
                (214, 413, 44, 0.03, 0.03, 81),
                (249, 466, 33, 23, 12, 76),
                (290, 511, -86, 20, 12, 106),
                (353, 567, -151, 14, 11, 123),
                (409, 623, -209, 8, 6, 127),
                (452, 632, -212, 0.04, 0.04, 129),
            ],
            tone=0.07,
        )
        strand(
            "Loose loop",
            [
                (221, 452, 8, 0.03, 0.03, 95),
                (299, 489, -90, 7, 6, 104),
                (370, 564, -187, 6, 5, 116),
                (376, 664, -189, 5, 4, 113),
                (325, 748, -154, 6, 4, 123),
                (285, 760, -159, 0.04, 0.04, 137),
            ],
            thin=True,
            tone=0.32,
        )
        strand(
            "Spill",
            [
                (178, 346, -131, 0.04, 0.04, 119),
                (225, 484, -176, 18, 11, 124),
                (241, 625, -214, 29, 19, 130),
                (261, 745, -217, 32, 20, 134),
                (289, 831, -235, 29, 16, 143),
                (295, 931, -266, 17, 11, 150),
                (260, 1010, -291, 11, 7, 160),
                (181, 1087, -318, 0.03, 0.03, 165),
            ],
            tone=0.05,
        )
        strand(
            "Parted wave",
            [
                (7, 209, -63, 0.1, 0.1, 172),
                (41, 235, -156, 26, 14, 173),
                (75, 318, -256, 36, 18, 170),
                (96, 461, -307, 39, 19, 169),
                (92, 597, -316, 32, 17, 172),
                (76, 698, -321, 27, 14, 172),
                (44 + phase * 0.28, 795, -321, 18, 11, 174),
                (6 + phase * 0.5, 923, -294, 0.05, 0.05, 181),
            ],
            tone=0.04,
        )
        strand(
            "Silk arc",
            [
                (104, 285, -181, 0.1, 0.1, 149),
                (148, 388, -271, 10, 8, 155),
                (165, 568, -299, 12, 8, 151),
                (144, 742, -307, 12, 6, 160),
                (113, 861, -321, 8, 5, 165),
                (55 + phase, 930, -329, 0.03, 0.03, 177),
            ],
            thin=True,
        )
        strand(
            "Outer ringlet",
            [
                (272, 801, -111, 0.1, 0.1, 125),
                (326, 874, -172, 14, 11, 128),
                (362, 962, -178, 21, 13, 136),
                (333, 1062, -191, 21, 14, 142),
                (288, 1143, -220, 17, 11, 152),
                (260, 1203, -227, 10, 6, 162),
                (267, 1241, -218, 0.1, 0.1, 175),
            ],
            thin=True,
        )
