"""Layered locks with an anchored parting, tapered flyaways and hand-placed shine bands."""

import numpy as np
from numpy import cos, pi, sin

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


def shape_crown(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> None:
    # Fit the same crown section to the cap and each overlapping lock.
    width, inset, back = np.moveaxis(
        profile(
            [
                (190, 0.77, 0.39, 0.64),
                (240, 0.80, 0.34, 0.7),
                (300, 0.887, 0.25, 0.8),
                (355, 0.881, 0.16, 0.864),
                (400, 0.904, 0.085, 0.887),
                (480, 0.985, 0.014, 0.908),
                (540, 1, 0, 0.935),
                (720, 1, 0, 1),
            ],
            y,
        ),
        -1,
        0,
    )
    x *= width
    # Leave the parting at the foot of the crest untouched.
    z -= inset * (z - 115) * smooth(115, 146, z)
    z *= 1 - (1 - back) * smooth(0, -90, z)


def lock(model: Sculpture, name, points, *, tone=0, thin=False, steps=7, shine=1, root_segments: int = 0):
    # Each key controls position, half width, thickness and angle around the head.
    knots = np.array(points, dtype=float)
    t = samples(steps * (len(knots) - 1) + 1)
    # Resolve the narrow shadow straddling the roots of the fringe.
    if root_segments:
        end = root_segments * steps
        t = np.vstack((samples(end * 4 + 1)[:-1] * t[end], t[end:]))
    curve = spline(knots, t[:, 0])
    center = curve[:, :3]
    roll = np.radians(curve[:, 5])
    tangent = unit(np.gradient(center, t[:, 0], axis=0))
    radial = unit(np.cross(xyz(cos(roll), 0, -sin(roll)), tangent))
    lateral = unit(np.cross(tangent, radial))
    density = 3 if root_segments else 1
    a = angles((12 if thin else 40) * density)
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
    if model.group != "Parting":
        shape_crown(x, y, z)
    # The comb holds the left side against the temple, leaving room for the pearl knot.
    pressure = smooth(158, 267, x) if model.group == "Fringe" else smooth(140, 262, x)
    comb = pressure * bell(y, 524, 137) * smooth(-157, -12, z)
    x -= 48 * comb
    z -= 9 * comb
    if model.group == "Fringe":
        z -= 4 * smooth(225, 317, z) * bell(y, 538, 107)
        z -= 17 * smooth(223, 329, z) * bell(y, 405, 112)
        # The centre locks follow the recessed bridge down to the brow.
        bend = smooth(406, 611, y) * smooth(780, 700, y)
        z -= 27 * bend * smooth(163, 244, z) * bell(x, 0, 142)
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
        # Shadow below the two raised roots. The crescents taper towards the temples.
        u = abs(x)
        arc, radius = np.moveaxis(
            profile(
                [
                    (7, 274, 0),
                    (17, 269, 5.6),
                    (28, 266, 8.7),
                    (44, 271, 9.4),
                    (64, 287, 7.3),
                    (85, 310, 4),
                    (112, 364, 0),
                ],
                u,
            ),
            -1,
            0,
        )
        root = smooth(145, 180, z) * smooth(6, 16, u) * smooth(110, 67, u)
        arch_shadow = root * smooth(radius + 5.2, radius - 5.3, abs(y - arc))
        z -= 5.1 * root * bell(y, arc, radius + 5)
        pigment = mix(pigment, "ad95d0", 0.86 * arch_shadow)
    # The broad broken specular stripe lands at the same height across adjacent locks.
    high = 428 - 24 * abs(s) - 14 * cos(s * 6.1 + roll[:, None] * 2.3) - 0.09 * abs(grid[..., 0])
    ribbon = 0.79 * bell(y, high, 36) * smooth(1.0, 0.52, abs(s))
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
            index *= density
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
    shape_crown(x, y, z)
    # Tuck the lower rim under the locks above the ears.
    x *= 1 - 0.19 * smooth(460, 551, y)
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
            (7, 373, 243, 53, 46, 1),
            (10, 450, 259, 49, 45, 2),
            (12, 517, 262, 33, 35, 4),
            (1, 580, 244, 23, 25, 5),
            (-11, 602, 229, 9, 16, 6),
            (-30, 620, 220, 0, 0, 6),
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
            (24, 507, 291, 32, 16, 8),
            (22, 551, 286, 19, 9, 7),
            (-3, 597, 264, 0, 0, 7),
        ],
        root_segments=2,
    )
    lock(
        model,
        "Centre fringe",
        [
            (-5, 247, 183, 1, 1, 0),
            (-13, 288, 239, 16, 13, -2),
            (-27, 361, 284, 33, 20, -3),
            (-29, 439, 297, 39, 23, -4),
            (-24, 517, 307, 31, 18, -7),
            (-13, 571, 295, 20, 14, -7),
            (11, 604, 276, 9.5, 6.5, -10),
            (39, 620, 252, 0.03, 0.03, -10),
        ],
        root_segments=2,
    )
    lock(
        model,
        "Crossing wisp",
        [
            (-7, 270, 204, 0.2, 0.2, -4),
            (-23, 349, 282, 7, 6, -7),
            (-31, 426, 315, 10, 6, -5),
            (-20, 493, 325, 9, 5, 0),
            (3, 535, 321, 5, 3, 5),
            (33, 561, 298, 0, 0, 6),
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
            (-59, 557, 278, 3.4, 3, -13),
            (-44, 593, 251, 0, 0, -7),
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
                (108, 386, 252, 50, 25, 25),
                (123, 472, 251, 44, 19, 28),
                (146, 530, 222, 28, 14, 30),
                (165, 561 - lift, 185, 13, 7, 36),
                (181, 578 - lift, 160, 0.05, 0.06, 43),
            ],
            root_segments=3,
        )
        strand(
            "Parting curl",
            [
                (3, 251, 168, 0.04, 0.04, 0),
                (38, 278, 222, 21, 11, 9),
                (64, 340, 267, 19, 13, 13),
                (79, 426, 279, 20, 11, 18),
                (94, 506, 265, 8, 7, 21),
                (110, 574 - lift, 236, 0.1, 0.1, 26),
            ],
            root_segments=2,
            thin=True,
        )
        strand(
            "Brow wisp",
            [
                (106, 365, 242, 0.05, 0.05, 23),
                (101, 453, 270, 8, 5, 25),
                (111, 511, 256, 7, 6, 23),
                (126, 555, 231, 4, 4, 24),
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
                (191, 455, 162, 46, 28, 40),
                (202, 531, 98, 39, 23, 50),
                (200, 587, 70, 32, 20, 57),
                (183, 623, 84, 27, 17, 51),
                (160, 652, 111, 21, 13, 46),
                (142, 675 + sign * 4, 149, 12 + sign, 7, 39),
                (125, 688 + sign * 5, 162, 5 + sign, 3.5, 35),
                (107 - sign * 8, 694 + sign * 6, 177 + sign * 7, 0.03, 0.03, 32),
            ],
        )
        strand(
            "Cheek flick",
            [
                (182, 449, 199, 0.1, 0.1, 39),
                (186, 541, 116, 14, 9, 40),
                (178, 592, 78, 10, 6, 52),
                (150, 637, 121, 5, 4, 49),
                (117, 666 - sign * 2, 173, 0.1, 0.1, 32),
            ],
            thin=True,
        )
        strand(
            "Long side curl",
            [
                (6, 245, 72, 0.12, 0.12, 10),
                (85, 233, 119, 24, 19, 21),
                (160, 293, 149, 45, 36, 29),
                (215, 385, 127, 52, 32, 42),
                (230, 507, 69, 55, 35, 52),
                (215, 619, 46, 47, 36, 59),
                (184, 718, 67, 37, 26, 46),
                (146, 780, 98, 17, 12, 38),
                (104 - sign * 6, 808, 146, 0.04, 0.04, 35),
            ],
            tone=0.10,
        )
        strand(
            "Side curl fibre",
            [
                (223, 415, 140, 0.02, 0.02, 41),
                (245, 518, 83, 9, 6, 48),
                (242, 620, 67, 10, 6, 47),
                (215, 698, 75, 6, 4, 47),
                (165, 748, 98, 0.04, 0.04, 40),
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
                (220, 751, 46, 41, 30, 54),
                (184, 834, 111, 33, 24, 41),
                (181 + sign * 7, 906, 157, 26, 21, 26),
                (206 + sign * 9, 976, 169, 16, 12, 22),
                (247 + sign * 7, 1015, 161, 0.02, 0.02, 18),
            ],
            tone=0.13,
        )
        strand(
            "Shoulder fibre",
            [
                (221, 693, 58, 0.03, 0.03, 49),
                (192, 762, 83, 11, 7, 51),
                (167, 829, 131, 11, 7, 44),
                (152, 909, 167, 7, 4, 33),
                (179 + sign * 7, 997, 166, 0.08, 0.08, 18),
            ],
            thin=True,
        )
        strand(
            "Outward tip",
            [
                (226, 526, 20, 0.02, 0.02, 64),
                (254, 625, 30, 13, 10, 63),
                (259, 704, 62, 13, 9, 56),
                (246, 794, 86, 8, 6, 48),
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
            (203, 530, -43, 58, 37, 92),
            (186, 616, -87, 45, 20, 107),
            (208, 696, -52, 49, 26, 95),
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
            (279, 939, -116, 82, 55, 151),
            (320, 1053, -101, 78, 43, 146),
            (303, 1137, -116, 57, 32, 139),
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
                (173, 285, -47, 78, 32, 124),
                (194, 402, -110, 87, 38, 125),
                (208, 545, -151, 79, 32, 123),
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
                (141, 282, 36, 0.1, 0.1, 106),
                (210, 376, -15, 65, 30, 100),
                (221, 511, -72, 50, 27, 105),
                (216, 628, -131, 43, 24, 117),
                (247, 754, -137, 52, 29, 110),
                (292, 854, -162, 70, 38, 120),
                (368, 954, -145, 89, 45, 121),
                (399, 1058, -153, 79, 41, 126),
                (349, 1164, -175, 71, 39, 146),
                (249, 1221 + phase * 0.35, -167, 37, 26, 149),
                (245, 1260 + phase * 0.35, -125, 16, 12, 132),
                (274, 1268 + phase * 0.35, -102, 0, 0, 128),
            ],
        )
        strand(
            "Outer ribbon",
            [
                (215, 431, -52, 0.2, 0.2, 100),
                (244, 551, -66, 17, 12, 105),
                (237, 665, -164, 21, 16, 120),
                (272, 771, -145, 21, 14, 121),
                (341, 877, -112, 23, 16, 96),
                (447, 974, -59, 23, 16, 79),
                (491, 1059 + phase * 0.46, -56, 14, 10, 81),
                (449, 1148 + phase * 0.46, -109, 6, 5, 106),
                (360, 1170 + phase * 0.46, -156, 0.02, 0.02, 138),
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
                (274, 677, -162, 30, 17, 112),
                (321, 762, -185, 28, 17, 118),
                (388, 804, -215, 19, 12, 131),
                (451, 805 + phase * 0.24, -231, 7, 5, 143),
                (475, 781 + phase * 0.24, -253, 0, 0, 151),
            ],
        )
        strand(
            "Trailing filament",
            [
                (218, 443, -13, 0.02, 0.02, 77),
                (272, 532, -116, 9, 7, 95),
                (305, 648, -191, 8, 5, 107),
                (334, 784, -193, 9, 5, 119),
                (413, 881, -220, 9, 6, 137),
                (413, 984, -205, 0.03, 0.03, 132),
            ],
            thin=True,
            tone=0.18,
        )
        strand(
            "Arc",
            [
                (214, 413, 44, 0.03, 0.03, 81),
                (247, 469, 28, 22, 12, 76),
                (283, 514, -87, 17, 11, 106),
                (344, 558, -174, 12, 8, 123),
                (408, 614, -234, 8, 5, 127),
                (453, 626, -263, 0.04, 0.04, 129),
            ],
            tone=0.07,
        )
        strand(
            "Loose loop",
            [
                (221, 452, 8, 0.03, 0.03, 95),
                (289, 500, -90, 7, 6, 104),
                (357, 601, -189, 6, 5, 116),
                (374, 700, -194, 6, 4, 113),
                (346, 764, -154, 6, 4, 123),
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
