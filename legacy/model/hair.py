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
                (300, 0.865, 0.25, 0.8),
                (355, 0.884, 0.16, 0.864),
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
    # Ease the crown down towards the forehead while leaving the temple tips free.
    cap_weight = smooth(475, 239, y)
    x *= width * (1 - 0.025 * cap_weight)
    y += (25 + 9 * smooth(-65, 142, z) + 5 * smooth(55, 153, abs(x))) * cap_weight
    # Leave the parting at the foot of the crest untouched.
    z -= inset * (z - 115) * smooth(115, 146, z)
    z *= 1 - (1 - back) * smooth(0, -90, z)


def part_at_wings(x, y, z, outside):
    # Separate the undercoat and the side waves along each diagonal wing root.
    along = abs(x) - z
    across = abs(x) + z
    gather = smooth(826, 1071, y) * smooth(1610, 1340, y)
    if outside:
        edge = 84 + 62 * smooth(555, 224, along) + 61 * smooth(787, 1033, along)
        move = gather * 0.82 * 49 * np.logaddexp(0, (edge - across) / 49)
        share = 0.77
    else:
        move = -gather * 0.88 * 46 * np.logaddexp(0, (across + 85) / 46)
        share = 0.5 * np.tanh(abs(x) / 114)
    x += np.sign(x) * share * move
    z += (1 - share) * move


def hair_color(s, c, t, x, y, roll, tone: float, shine: float, outer: bool) -> np.ndarray:
    # Paint in lock coordinates so the streaks taper and turn with the strand.
    phase = roll[:, None] * 3.8 + 0.003 * x
    crest = 0.22 * sin(7 * t + phase)
    ridge = (s - crest) / (1.0 - s * crest)
    edge = abs(ridge)
    back = smooth(0.2, -0.63, c)
    under = smooth(1290, 2050, y) * (0.22 if outer else 0.53)
    base = mix("fffcff", "ad98ce", 0.084 + 0.39 * tone + 0.31 * back + under)
    # Long lavender planes gather towards the tip and split into smaller wedges.
    taper = bell(t, 0.79, 0.21)
    split = sin(12 * t + phase)
    border = 0.74 + 0.16 * split - 0.21 * taper
    shade = 0.17 * smooth(0.29, 0.96, edge)
    shade += 0.47 * smooth(border - 0.062, border + 0.062, ridge)
    shade += 0.19 * smooth(0.86 + 0.16 * split, 0.94 + 0.16 * split, -ridge)
    shade += 0.16 * bell(t, 0.03, 0.135) + 0.14 * smooth(0.74, 1, t)
    shade += 0.25 * bell(ridge, 0.42 + 0.14 * split, 0.05 + 0.14 * taper) * taper
    shade += 0.18 * bell(ridge, -0.5 + 0.09 * split, 0.12) * bell(t, 0.58, 0.3)
    shade += 0.10 * bell(y, 350, 51) + 0.07 * bell(y, 550, 87)
    # Narrow shadow wedges reveal the direction of the fibres on the broad waves.
    if outer:
        sweep = 0.6 + 0.4 * cos(phase)
        band = bell(t, 0.28 + 0.32 * sweep, 0.15)
        tip = bell(t, 0.84 - 0.18 * sweep, 0.14)
        strand = s + 0.39 + 0.30 * cos(6.5 * t + phase)
        shade += 0.30 * band * smooth(0.11 * band + 0.075, 0.065 * band, abs(strand))
        shade += 0.33 * tip * bell(s - 0.36 + 0.26 * split, 0, 0.057 + 0.097 * tip)
        shade += 0.11 * bell(ridge, -0.25, 0.36) * bell(y, 1210 + phase * 12, 130)
    pigment = mix(base, "ad94d3", np.minimum(0.91, shade))
    # Broken crown reflection, with a second, cooler band on the long waves.
    high = 423 - 0.10 * abs(x) - 9 * sin(s * 8.4 + phase)
    stroke = 11 + 22 * bell(s, -0.28, 0.125) + 36 * bell(s, 0.27, 0.076)
    ribbon = smooth(stroke + 12, stroke - 5, abs(y - high)) * smooth(0.95, 0.32, edge)
    ribbon += 0.56 * bell(s, 0.08, 0.073) * bell(y, high + 23, 49)
    ribbon += 0.66 * bell(ridge, -0.25, 0.27) * bell(y, 908 + 112 * cos(phase), 205)
    ribbon += 0.73 * bell(ridge, -0.14 - 0.24 * split, 0.30) * bell(y, 1550 + 155 * cos(phase), 264)
    ribbon += 0.82 * bell(ridge, 0.60 + 0.08 * split, 0.065) * bell(t, 0.57, 0.28)
    ribbon += 0.59 * bell(ridge, -0.68 + 0.14 * split, 0.08) * bell(t, 0.74, 0.24)
    if outer:
        ribbon += 0.52 * band * bell(strand, -0.18, 0.061)
        ribbon += 0.71 * bell(ridge, 0.78, 0.067) * smooth(0.92, 0.54, t)
    return mix(pigment, "ffffff", np.minimum(1, ribbon * shine) * smooth(-0.1, 0.7, c))


def lock(
    model: Sculpture,
    name,
    points,
    *,
    tone=0,
    thin=False,
    steps=7,
    shine=1,
    root_segments: int = 0,
    outer: bool = False,
    comb_side: int = 1,
):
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
    density = 3 if root_segments else (2 if outer else 1)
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
    # Press the locks against the temple on the side carrying the pearl knot.
    pressure = (
        smooth(158, 267, x * comb_side) if model.group == "Fringe" else smooth(140, 262, x * comb_side)
    )
    comb = pressure * bell(y, 524, 137) * smooth(-157, -12, z)
    x -= 48 * comb_side * comb
    z -= 9 * comb
    if model.group == "Fringe":
        z -= 4 * smooth(225, 317, z) * bell(y, 538, 107)
        z -= 17 * smooth(223, 329, z) * bell(y, 405, 112)
        # The centre locks follow the recessed bridge down to the brow.
        bend = smooth(406, 611, y) * smooth(780, 700, y)
        z -= 27 * bend * smooth(163, 244, z) * bell(x, 0, 142)
        y += 3 * bell(x, 0, 105) * smooth(200, 242, z) * smooth(470, 604, y)
    pigment = hair_color(s, c, t, x, y, roll, tone, shine, outer)
    if model.group == "Fringe":
        # Light from the cheek softens the narrow turned edges at the temples.
        pigment = mix(pigment, "fff9ff", 0.33 * smooth(0.7, -0.18, c))
        # Shadow below the two raised roots. The crescents taper towards the temples.
        u = abs(x)
        arc, radius = np.moveaxis(
            profile(
                [
                    (7, 301, 0),
                    (17, 295, 6.6),
                    (28, 293, 10.5),
                    (44, 299, 10.2),
                    (64, 315, 7.8),
                    (85, 338, 4),
                    (112, 381, 0),
                ],
                u,
            ),
            -1,
            0,
        )
        root = smooth(131, 168, z) * smooth(6, 16, u) * smooth(110, 67, u)
        arch_shadow = root * smooth(radius + 5.2, radius - 5.3, abs(y - arc))
        z -= 5.1 * root * bell(y, arc, radius + 5)
        pigment = mix(pigment, "ad95d0", 0.96 * arch_shadow)
        bounce = smooth(158, 248, z) * smooth(0.38, -0.46, c) * smooth(365, 485, y)
        pigment = mix(pigment, "fffaff", 0.69 * bounce)
    # Soft reflected light along the ridge between the fringe and the horns.
    crown = smooth(377, 261, y) * smooth(-104, 67, z)
    if model.group == "Back hair" or name == "Temple sweep":
        pigment = mix(pigment, "fffaff", 0.82 * crown)
        bounce = smooth(-160, -32, z) * smooth(643, 819, y) * smooth(1426, 1152, y)
        pigment = mix(pigment, "f8f2ff", 0.34 * bounce)
    elif model.group == "Underlayer":
        glow = bell(y, 882, 117) * smooth(-244, -69, z)
        pigment = mix(pigment, "efe4ff", 0.27 * glow)
    elif model.group == "Parting":
        pigment = mix(pigment, "fffaff", 0.58 * crown)
    if model.group == "Back hair" and not outer:
        # Gather the lower waves at the waist and offset their curling tips.
        f = smooth(1060, 1570, y)
        x *= 1 - f * (0.13 + 0.13 * smooth(1660, 2150, y))
        z -= f * smooth(287, 530, abs(x)) * 63
        x += f * (27 * sin((y - 1047) / 116 + z / 184) - 12 * cos(y / 82))
    if model.group in ("Back hair", "Underlayer") and not outer:
        # The centre locks fall over the top of the tail.
        z -= smooth(1734, 2110, y) * smooth(302, 115, abs(x)) * (189 + 0.6 * (z + 380))
    if name in {"Nape", "Mantle", "Waist wave", "Hip curl"}:
        part_at_wings(x, y, z, False)
    elif name in {
        "Shoulder underlayer",
        "Outer wave",
        "Trailing wave",
        "Curl over sash",
        "Feather curl",
        "Undercurl",
        "Waist ringlet",
    }:
        part_at_wings(x, y, z, True)
    part = model.surface(name, grid, pigment, Finish.HAIR, loop=True)
    if not thin and tone < 0.9 and name not in ("Centre underlock", "Crest curl"):
        # Embed tapered highlights and fine grooves along the same mesh meridians.
        for index, from_t, to_t, radius, tint in [
            (5, 0.16, 0.84, 0.70, "b6a1d6"),
            (-3, 0.31, 0.73, 0.87, "fffdff"),
        ]:
            index *= density
            mask = (t[:, 0] > from_t) & (t[:, 0] < to_t)
            width_t = smooth(from_t, from_t + 0.17, t) * smooth(to_t, to_t - 0.19, t)
            if tint == "fffdff":
                width_t *= 0.9 + 0.65 * bell(y[:, index, None], 400, 102)
            path = np.column_stack([grid[mask, index], width_t[mask] * radius])
            model.stroke("Glaze" if index < 0 else "Fine strand", path, tint, Finish.INK, n=6, steps=1)
    return part, grid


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
    x *= 1 - 0.19 * smooth(443, 551, y) - 0.105 * bell(y, 420, 126) * smooth(-86, 80, z)
    z -= 56 * smooth(313, 445, y) * smooth(120, 226, z)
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
            (7, 373, 243, 52, 43, 1),
            (10, 450, 258, 49, 38, 2),
            (12, 517, 263, 39, 30, 4),
            (6, 568, 253, 28, 23, 5),
            (-2, 596, 246, 17, 21, 6),
            (-15, 616, 240, 8, 12, 6),
            (-33, 628, 232, 0.04, 0.04, 6),
        ],
        tone=0.1,
    )
    lock(
        model,
        "Sickle",
        [
            (2, 238, 155, 1, 1, 0),
            (16, 275, 218, 26, 17, 2),
            (24, 338, 253, 41, 23, 3),
            (26, 429, 287, 39, 23, 8),
            (28, 508, 301, 28, 21, 8),
            (26, 550, 281, 21, 22, 7),
            (20, 583, 267, 15, 21, 7),
            (10, 606, 255, 7, 14, 7),
            (-11, 621, 233, 0.03, 0.03, 7),
        ],
        root_segments=2,
    )
    lock(
        model,
        "Centre fringe",
        [
            (-5, 247, 183, 1, 1, 0),
            (-13, 288, 239, 16, 13, -2),
            (-26, 361, 265, 32, 20, -3),
            (-29, 439, 292, 35, 21, -4),
            (-24, 518, 309, 28, 21, -7),
            (-5, 565, 295, 17, 21, -7),
            (10, 600, 282, 10, 18, -10),
            (24, 622, 264, 5, 11, -12),
            (43, 633, 241, 0.03, 0.03, -14),
        ],
        root_segments=2,
    )
    lock(
        model,
        "Crossing wisp",
        [
            (-7, 270, 204, 0.2, 0.2, -4),
            (-23, 349, 256, 6, 5, -7),
            (-29, 426, 307, 8, 6, -5),
            (-18, 495, 332, 7, 5, 0),
            (6, 542, 327, 4, 3, 5),
            (33, 570, 296, 0, 0, 6),
        ],
        thin=True,
    )
    lock(
        model,
        "Fringe fibre",
        [
            (-47, 375, 265, 0.1, 0.1, -12),
            (-40, 451, 313, 5, 4, -14),
            (-31, 508, 338, 7, 5, -17),
            (-9, 551, 333, 6, 6, -13),
            (7, 600, 317, 3.5, 4.4, -10),
            (28, 623, 292, 0.03, 0.03, -7),
        ],
        thin=True,
    )
    for sign in [1, -1]:

        def strand(name, keys, sign=sign, **params):
            lock(model, name, [(x * sign, y, z, w, d, r * sign) for x, y, z, w, d, r in keys], **params)

        lift = 9 if sign == 1 else 0
        strand(
            "Temple sweep",
            [
                (3, 242, 119, 0.08, 0.08, 41),
                (48, 225, 113, 34, 17, 50),
                (103, 230, 105, 59, 22, 58),
                (160, 263, 83, 62, 24, 65),
                (205, 319, 54, 61, 29, 74),
                (220, 396, 25, 53, 27, 83),
                (228, 476, 0, 37, 23, 91),
                (231, 558, -27, 17, 13, 102),
                (228, 614, -60, 0.04, 0.04, 107),
            ],
            tone=0.025,
        )
        strand(
            "Temple arch",
            [
                (6, 250, 119, 1, 1, 7),
                (38, 249, 173, 34, 26, 10),
                (86, 305, 218, 48, 27, 17),
                (105, 386, 228, 49, 24, 28),
                (119, 464, 196, 43, 22, 31),
                (132, 510, 164, 28, 17, 39),
                (146, 550 - lift, 128, 13, 8, 43),
                (159, 573 - lift, 96, 0.05, 0.06, 51),
            ],
            root_segments=3,
        )
        strand(
            "Parting curl",
            [
                (3, 251, 168, 0.04, 0.04, 0),
                (38, 278, 222, 21, 11, 9),
                (64, 340, 244, 19, 13, 13),
                (77, 426, 233, 15, 11, 18),
                (88, 503, 209, 10, 6, 20),
                (101, 567 - lift, 176, 0.1, 0.1, 21),
            ],
            root_segments=2,
            thin=True,
        )
        strand(
            "Brow wisp",
            [
                (106, 365, 217, 0.05, 0.05, 23),
                (97, 444, 242, 6, 4, 21),
                (103, 502, 207, 5, 4, 21),
                (110, 544, 177, 4.2, 3, 23),
                (128, 565 - lift * 0.5, 141, 0.03, 0.03, 24),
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
                (160, 355, 184, 50, 29, 31),
                (185, 455, 146, 46, 24, 41),
                (202, 525, 92, 36, 22, 52),
                (208, 581, 55, 28, 18, 57),
                (193, 623, 65, 26, 15, 51),
                (170, 657, 93, 19, 11, 46),
                (148, 681 + sign * 4, 121, 10 + sign, 6, 39),
                (133, 695 + sign * 5, 137, 4, 3, 35),
                (117 - sign * 5, 700 + sign * 6, 154 + sign * 5, 0.03, 0.03, 32),
            ],
        )
        strand(
            "Cheek flick",
            [
                (182, 449, 144, 0.1, 0.1, 39),
                (189, 541, 94, 14, 9, 40),
                (188, 592, 72, 10, 6, 52),
                (167, 637, 98, 6, 4, 49),
                (136, 668 - sign * 2, 133, 0.1, 0.1, 32),
            ],
            thin=True,
        )
        strand(
            "Temple filament",
            [
                (100, 277, 167, 0.05, 0.05, 21),
                (178, 369, 162, 9, 6, 35),
                (211, 483, 115, 8, 6, 41),
                (206, 585, 83, 7, 4, 43),
                (182, 648, 104, 5, 3.2, 41),
                (154, 687, 134, 3.5, 2, 37),
                (129, 706 + sign * 6, 157, 0.04, 0.04, 31),
            ],
            thin=True,
        )
        strand(
            "Long side curl",
            [
                (6, 245, 72, 0.12, 0.12, 10),
                (85, 233, 119, 24, 19, 21),
                (160, 293, 149, 45, 32, 29),
                (212, 385, 117, 50, 30, 42),
                (232, 507, 54, 48, 31, 52),
                (222, 619, 46, 42, 29, 59),
                (189, 709, 72, 32, 21, 46),
                (165, 759, 104, 18, 14, 38),
                (138, 795, 137, 11, 8, 31),
                (112, 812, 161, 5, 4, 29),
                (90 - sign * 3, 814 + sign * 4, 174, 0.04, 0.04, 28),
            ],
            tone=0.10,
        )
        strand(
            "Side curl fibre",
            [
                (223, 415, 119, 0.02, 0.02, 41),
                (246, 518, 62, 9, 6, 48),
                (244, 620, 52, 10, 6, 47),
                (215, 698, 60, 6, 4, 47),
                (165, 748, 84, 0.04, 0.04, 40),
            ],
            thin=True,
        )
        strand(
            "Shoulder curl",
            [
                (89, 255, 125, 0.1, 0.1, 38),
                (168, 322, 99, 33, 24, 47),
                (205, 420, 52, 42, 31, 52),
                (232, 568, -1, 44, 28, 62),
                (237, 669, 19, 41, 31, 61),
                (213, 751, 44, 39, 27, 54),
                (184, 843, 111, 30, 23, 41),
                (176 + sign * 7, 925, 176, 23, 17, 26),
                (199 + sign * 9, 977, 207, 14, 10, 22),
                (224 + sign * 9, 1004, 219, 7, 5, 20),
                (257 + sign * 7, 1017, 220, 0.02, 0.02, 18),
            ],
            tone=0.13,
        )
        strand(
            "Shoulder fibre",
            [
                (221, 693, 52, 0.03, 0.03, 49),
                (191, 762, 73, 10, 7, 51),
                (162, 837, 132, 9, 6, 44),
                (153, 904, 180, 7, 4, 33),
                (162, 961, 211, 5, 3, 27),
                (186 + sign * 9, 1011, 224, 0.08, 0.08, 18),
            ],
            thin=True,
        )
        strand(
            "Loose side curl",
            [
                (212, 506, 57, 0.04, 0.04, 63),
                (233, 630, 71, 6, 3, 56),
                (223, 699, 82, 7, 4, 54),
                (198, 766, 116, 8, 5, 49),
                (167, 837, 152, 7, 4, 38),
                (147, 895, 187, 5, 3, 32),
                (137, 949, 203, 3, 2, 22),
                (151, 980 - sign * 6, 210, 0.03, 0.03, 17),
            ],
            thin=True,
        )
        strand(
            "Outward tip",
            [
                (226, 526, 20, 0.02, 0.02, 64),
                (254, 625, 30, 10, 7, 63),
                (254, 704, 62, 10, 7, 56),
                (228, 794, 99, 7, 5, 48),
                (226, 854, 139, 3, 2, 39),
                (239, 896, 157, 0.05, 0.04, 35),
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
            (0, 303, 152, 1.6, 1.6, 0),
            (0, 278, 170, 5.5, 5, 8),
            (14, 252, 193, 11, 9, 22),
            (35, 217, 206, 16, 12, 34),
            (45, 182, 202, 18.8, 14, 36),
            (39, 153, 182, 17, 13, 38),
            (15, 132, 155, 14, 11, 38),
            (-12, 131, 131, 10.5, 8.5, 37),
            (-37, 139, 111, 6, 4.6, 36),
            (-53, 151, 96, 0.055, 0.055, 35),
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
            (0, 853, -202, 225, 86, 180),
            (0, 1020, -231, 245, 88, 180),
            (0, 1215, -237, 270, 95, 180),
            (0, 1465, -240, 286, 93, 180),
            (0, 1655, -265, 312, 90, 180),
            (0, 1850, -325, 299, 74, 180),
            (0, 1931, -333, 203, 56, 180),
            (0, 1992, -319, 125, 41, 180),
            (0, 2024, -310, 0.04, 0.04, 180),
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
            (169, 903, -145, 81, 41, 132),
            (138, 991, -175, 48, 31, 143),
            (106, 1068, -191, 0, 0, 152),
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
            (222, 799, -134, 65, 54, 138),
            (274, 944, -146, 84, 48, 151),
            (309, 1064, -168, 86, 44, 141),
            (275, 1212, -185, 90, 43, 127),
            (293, 1343, -225, 98, 49, 130),
            (333, 1542, -246, 85, 44, 138),
            (303, 1703, -243, 84, 49, 153),
            (218, 1824, -271, 53, 35, 167),
            (208, 1913, -299, 0.03, 0.03, 183),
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
            (-4, 238, -153, 97, 27, 180),
            (-7, 334, -247, 100, 32, 180),
            (-8, 494, -293, 104, 37, 179),
            (6, 657, -300, 94, 38, 178),
            (8, 802, -304, 71, 33, 179),
            (-8, 931, -328, 48, 24, 180),
            (-10, 1005, -355, 21, 11, 183),
            (-37, 1074, -361, 0.04, 0.04, 180),
        ],
    )
    for side in [1, -1]:

        def strand(name, keys, side=side, **params):
            lock(model, name, [(x * side, y, z, w, d, r * side) for x, y, z, w, d, r in keys], **params)

        phase = side * 37
        strand(
            "Nape strand",
            [
                (168, 599, -79, 0.03, 0.03, 41),
                (132, 681, -66, 23, 14, 51),
                (115, 745, -60, 25, 13, 48),
                (111, 813, -75, 25, 13, 26),
                (129, 872, -91, 18, 11, 8),
                (151, 925, -132, 0.05, 0.05, 10),
            ],
            tone=1.26,
            shine=0.18,
        )
        strand(
            "Shoulder wave",
            [
                (211, 505, -60, 0.05, 0.05, 53),
                (231, 627, -49, 21, 12, 54),
                (235, 741, -87, 27, 14, 41),
                (258, 821, -91, 39, 17, 40),
                (318, 898, -67, 51, 24, 35),
                (366, 981, -72, 38, 21, 33),
                (376, 1069, -95, 27, 17, 30),
                (348, 1148, -111, 20, 11, 28),
                (327, 1240, -137, 0.04, 0.04, 35),
            ],
            tone=0.42,
            shine=0.82,
        )
        strand(
            "Shoulder veil",
            [
                (205, 596, -80, 0.04, 0.04, 53),
                (231, 693, -55, 14, 8, 47),
                (235, 784, -27, 22, 13, 46),
                (263, 857, -35, 25, 12, 43),
                (310, 926, -44, 19, 9, 35),
                (337, 975, -47, 10, 7, 37),
                (341, 1036, -92, 0.04, 0.04, 40),
            ],
            tone=0.21,
            thin=True,
        )
        strand(
            "Crown part",
            [
                (1, 204, -55, 0.05, 0.05, 175),
                (28, 222, -156, 28, 15, 168),
                (69, 279, -223, 41, 19, 157),
                (99, 367, -277, 49, 22, 151),
                (108, 487, -309, 45, 24, 155),
                (99, 623, -320, 45, 25, 160),
                (72, 755, -320, 37, 19, 176),
                (37, 859, -335, 18, 12, 185),
                (5, 958 + phase * 0.3, -338, 0.06, 0.06, 191),
            ],
            tone=0.025,
        )
        strand(
            "Crown to nape",
            [
                (1.4, 232, 119, 1, 1, 143),
                (43, 214, 46, 46, 20, 149),
                (100, 228, -78, 71, 24, 151),
                (135, 281, -184, 86, 35, 151),
                (153, 415, -247, 84, 40, 148),
                (158, 584, -261, 85, 41, 149),
                (148, 719, -271, 87, 39, 157),
                (107, 856, -287, 83, 38, 163),
                (62 + phase, 984, -327 - 16 * side, 87, 42, 172),
                (15 + phase, 1132, -353 - 29 * side, 98, 46, 182),
                (23 + phase, 1284, -368 - 21 * side, 99, 47, 187),
                (84 + phase, 1460, -381 - 20 * side, 103, 46, 177),
                (121 + phase, 1618, -419 - 12 * side, 101, 51, 169),
                (88 + phase, 1767, -453, 92, 47, 177),
                (19 + phase, 1924, -456 - 26 * side, 80, 38, 191),
                (2 + phase, 2035, -444 - 23 * side, 53, 25, 196),
                (43 + phase, 2105 + phase, -391, 23, 14, 201),
                (115 + phase, 2107 + phase, -302, 0.05, 0.05, 198),
            ],
        )
        strand(
            "Mantle",
            [
                (3, 232, 117, 0.5, 0.5, 99),
                (100, 218, 45, 62, 24, 112),
                (173, 281, -47, 84, 32, 124),
                (194, 402, -110, 87, 38, 125),
                (208, 545, -151, 79, 32, 123),
                (231, 688, -175, 85, 41, 128),
                (242, 808, -211, 96, 54, 131),
                (234, 950, -236, 101, 53, 137),
                (213, 1081, -285, 92, 48, 145),
                (185, 1228, -329, 99, 48, 161),
                (158, 1413, -369 - phase * 0.4, 87, 43, 164),
                (213, 1580, -394, 93, 49, 154),
                (262 + phase, 1724, -410, 85, 42, 148),
                (225 + phase, 1852, -422, 82, 41, 157),
                (168 + phase, 1951, -426, 63, 36, 174),
                (177 + phase, 2029, -389, 28, 19, 186),
                (238 + phase, 2069 + phase, -356, 0.05, 0.05, 172),
            ],
            tone=0.14,
        )
        strand(
            "Outer wave",
            [
                (103, 293, -37, 0.1, 0.1, 106),
                (197, 376, -66, 65, 30, 100),
                (221, 511, -72, 50, 27, 105),
                (216, 628, -131, 43, 24, 117),
                (247, 754, -137, 52, 29, 110),
                (296, 854, -156, 63, 35, 122),
                (375, 974, -182, 84, 43, 134),
                (411, 1095, -221, 73, 42, 139),
                (374, 1241, -260, 77, 44, 145),
                (327, 1371, -314, 92, 46, 152),
                (336, 1493, -362, 83, 47, 150),
                (402, 1611, -390, 79, 42, 145),
                (420, 1738, -349, 70, 35, 151),
                (373, 1839, -285, 45, 27, 160),
                (390, 1892 + phase, -224, 14, 11, 173),
                (457, 1888 + phase, -196, 0.04, 0.04, 177),
            ],
        )
        strand(
            "Outer ribbon",
            [
                (211, 431, -42, 0.2, 0.2, 102),
                (243, 560, -64, 15, 10, 114),
                (245, 663, -128, 17, 12, 120),
                (302, 774, -146, 20, 14, 120),
                (382, 897, -159, 21, 15, 103),
                (497, 982, -199, 21, 14, 104),
                (561, 1086 + phase * 0.28, -272, 17, 9, 111),
                (544, 1151 + phase * 0.32, -327, 8, 5, 119),
                (510, 1165 + phase * 0.32, -347, 4, 2, 133),
                (465, 1154 + phase * 0.32, -352, 0.02, 0.02, 138),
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
                (225, 452, -87, 22, 14, 93),
                (249, 570, -124, 21, 14, 100),
                (274, 681, -126, 27, 15, 111),
                (319, 762, -147, 25, 14, 117),
                (389, 806, -194, 15, 9, 131),
                (447, 802 + phase * 0.24, -244, 6, 4, 137),
                (473, 777 + phase * 0.24, -273, 0, 0, 144),
            ],
        )
        strand(
            "Trailing filament",
            [
                (199, 448, -9, 0.02, 0.02, 71),
                (269, 526, -140, 8, 6, 93),
                (315, 662, -250, 8, 5, 109),
                (335, 808, -326, 9, 5, 124),
                (413, 928, -402, 7, 5, 133),
                (456, 1031, -436, 6, 4, 144),
                (458, 1112, -406, 4, 3, 151),
                (427, 1141, -360, 0.04, 0.04, 153),
            ],
            thin=True,
            tone=0.18,
        )
        strand(
            "Arc",
            [
                (214, 413, 44, 0.03, 0.03, 81),
                (247, 469, 0, 22, 12, 76),
                (283, 478, -125, 18, 12, 106),
                (344, 550, -236, 14, 9, 123),
                (412, 603, -333, 8, 5, 127),
                (453, 580, -404, 0.04, 0.04, 129),
            ],
            tone=0.07,
        )
        strand(
            "Loose loop",
            [
                (221, 452, 8, 0.03, 0.03, 95),
                (289, 483, -134, 7, 6, 104),
                (357, 555, -236, 6, 5, 116),
                (379, 660, -313, 6, 4, 113),
                (346, 750, -340, 6, 4, 123),
                (285, 783, -356, 0.04, 0.04, 137),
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
                (4 + phase * 0.5, 955, -328, 0.05, 0.05, 181),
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
                (343, 876, -180, 19, 12, 117),
                (453, 982, -243, 24, 15, 122),
                (492, 1118, -296, 31, 17, 147),
                (454, 1256, -313, 19, 12, 152),
                (424, 1365, -343, 21, 13, 149),
                (465, 1442, -474, 13, 9, 161),
                (451, 1524 + phase, -473, 0.05, 0.05, 174),
            ],
            thin=True,
        )
        strand(
            "Waist wave",
            [
                (132, 674, -200, 0.05, 0.05, 139),
                (196, 853, -247, 48, 26, 139),
                (244, 1063, -287, 75, 46, 137),
                (227, 1256, -343, 78, 53, 147),
                (215, 1418, -322, 95, 66, 142),
                (260, 1576, -293, 98, 62, 147),
                (296, 1699, -302, 101, 57, 143),
                (289, 1794, -348, 104, 59, 134),
                (236, 1909, -370, 97, 59, 138),
                (184, 1994, -323, 82, 52, 149),
                (191, 2055 + phase * 0.36, -333, 45, 25, 151),
                (216, 2104 + phase * 0.5, -322, 22, 13, 162),
                (270, 2128 + phase * 0.5, -289, 0.04, 0.04, 172),
            ],
            tone=0.49,
        )
        strand(
            "Trailing wave",
            [
                (230, 729, -160, 0.04, 0.04, 122),
                (286, 895, -227, 45, 23, 124),
                (312, 1029, -307, 60, 35, 136),
                (318, 1181, -318, 61, 31, 137),
                (286, 1322, -300, 64, 39, 128),
                (288, 1464, -249, 72, 45, 120),
                (378, 1637, -279, 92, 52, 114),
                (437, 1762, -281, 82, 51, 108),
                (444, 1881, -318, 66, 48, 112),
                (415, 1995, -326, 47, 32, 127),
                (385, 2059 + phase * 0.35, -322, 26, 16, 136),
                (403, 2092 + phase * 0.35, -325, 0.04, 0.04, 147),
            ],
            tone=0.22,
        )
        strand(
            "Curl over sash",
            [
                (229, 789, -151, 0.05, 0.05, 109),
                (285, 977, -209, 23, 14, 107),
                (358, 1152, -268, 45, 26, 116),
                (366, 1310, -267, 59, 29, 126),
                (342, 1464, -267, 70, 35, 129),
                (392, 1590, -332, 73, 37, 139),
                (442, 1712, -386, 58, 33, 134),
                (427, 1820, -401, 52, 32, 131),
                (358, 1925, -405, 41, 28, 127),
                (341, 2016 + phase * 0.5, -391, 21, 13, 134),
                (413, 2054 + phase * 0.5, -342, 0.04, 0.04, 152),
            ],
            tone=0.055,
        )
        strand(
            "Feather curl",
            [
                (278, 1030, -234, 0.05, 0.05, 114),
                (373, 1221, -194, 19, 14, 110),
                (409, 1373, -216, 37, 21, 105),
                (491, 1496, -211, 47, 27, 104),
                (518, 1622, -221, 39, 22, 108),
                (473, 1743, -244, 36, 20, 127),
                (458, 1846 + phase * 0.26, -346, 32, 17, 130),
                (469, 1933 + phase * 0.39, -514, 21, 11, 139),
                (529, 1957 + phase * 0.36, -601, 10, 6, 160),
                (604, 1934 + phase * 0.23, -668, 0.04, 0.04, 159),
            ],
        )
        strand(
            "Loose end",
            [
                (325, 1342, -216, 0.04, 0.04, 110),
                (406, 1484, -241, 24, 12, 112),
                (459, 1616, -208, 31, 18, 121),
                (447, 1704, -217, 27, 15, 134),
                (431, 1781, -294, 24, 14, 139),
                (440, 1856 + phase * 0.25, -419, 19, 12, 132),
                (420, 1923 + phase * 0.4, -506, 10, 6, 123),
                (365, 2007 + phase * 0.36, -515, 0.04, 0.04, 114),
            ],
            thin=True,
        )
        strand(
            "Hip curl",
            [
                (190, 712, -260, 0.04, 0.04, 161),
                (238, 898, -293, 29, 17, 150),
                (289, 1104, -310, 49, 26, 147),
                (293, 1301, -371, 72, 34, 150),
                (247, 1440, -382, 89, 40, 164),
                (221, 1571, -400, 91, 42, 159),
                (303, 1698, -406, 78, 42, 143),
                (345, 1794, -421, 65, 34, 142),
                (317, 1905, -423, 54, 26, 145),
                (286, 2010 + phase, -387, 36, 19, 149),
                (299, 2079 + phase, -330, 19, 10, 158),
                (344, 2085 + phase, -305, 0.05, 0.05, 161),
            ],
            tone=0.06,
        )
        strand(
            "Undercurl",
            [
                (293, 1058, -201, 0.04, 0.04, 136),
                (282, 1291, -216, 66, 41, 136),
                (373, 1489, -260, 81, 44, 128),
                (484, 1654, -273, 78, 45, 132),
                (496, 1781, -249, 61, 36, 127),
                (452, 1863 + phase, -243, 25, 15, 137),
                (398, 1872 + phase, -228, 0.02, 0.02, 151),
            ],
            tone=0.22,
        )
        strand(
            "Waist ringlet",
            [
                (307, 1165, -276, 0.04, 0.04, 134),
                (389, 1321, -304, 21, 14, 128),
                (533, 1461, -352, 26, 16, 130),
                (584, 1559, -376, 21, 13, 135),
                (556, 1631, -366, 13, 9, 131),
                (484, 1647, -341, 0.05, 0.05, 119),
            ],
            thin=True,
        )
        strand(
            "Flyaway",
            [
                (351, 1292, -222, 0.04, 0.04, 124),
                (443, 1493, -304, 19, 14, 130),
                (588, 1653, -352, 26, 18, 138),
                (620, 1769, -313, 21, 14, 146),
                (578, 1867 + phase * 0.35, -258, 12, 8, 153),
                (513, 1874 + phase * 0.35, -189, 0.04, 0.04, 147),
            ],
            thin=True,
        )
        strand(
            "Temple cascade",
            [
                (196, 633, -110, 0.04, 0.04, 108),
                (257, 758, -145, 28, 16, 115),
                (357, 908, -149, 50, 25, 119),
                (441, 1047, -151, 59, 28, 110),
                (449, 1167, -188, 61, 29, 111),
                (471, 1288, -203, 53, 26, 116),
                (559, 1420, -198, 48, 29, 119),
                (681, 1543, -248, 55, 32, 130),
                (777, 1662, -336, 47, 29, 136),
                (818, 1759, -390, 37, 21, 126),
                (789, 1842 + phase * 0.37, -401, 22, 13, 119),
                (702, 1898 + phase * 0.5, -343, 0.04, 0.04, 123),
            ],
            tone=0.05,
        )
        strand(
            "Silver loop",
            [
                (352, 1065, -207, 0.05, 0.05, 138),
                (493, 1248, -230, 16, 13, 112),
                (584, 1355, -323, 19, 12, 130),
                (694, 1467, -412, 21, 16, 132),
                (724, 1546, -455, 16, 11, 129),
                (702, 1629 + phase * 0.3, -422, 11, 7, 138),
                (615, 1674 + phase * 0.3, -289, 0.05, 0.05, 143),
            ],
            thin=True,
        )
        strand(
            "Wisp behind elbow",
            [
                (379, 1181, -176, 0.04, 0.04, 93),
                (510, 1364, -167, 12, 7, 119),
                (701, 1519, -199, 16, 10, 137),
                (850, 1655, -315, 13, 9, 139),
                (871, 1774, -390, 10, 6, 146),
                (822, 1854 + phase * 0.26, -442, 7, 5, 155),
                (745, 1880 + phase * 0.35, -435, 0.05, 0.05, 157),
            ],
            thin=True,
        )
        strand(
            "Side sweep",
            [
                (183, 682, -220, 0.04, 0.04, 132),
                (243, 828, -312, 17, 11, 144),
                (261, 952, -346, 34, 20, 161),
                (250, 1081, -376, 43, 27, 164),
                (226, 1203, -414, 48, 28, 159),
                (242, 1318, -462, 51, 26, 149),
                (302, 1427, -446, 43, 24, 144),
                (387, 1518, -439, 29, 17, 132),
                (427, 1604, -451, 24, 16, 124),
                (422, 1689 + phase * 0.35, -476, 19, 11, 131),
                (380, 1754 + phase * 0.45, -496, 11, 6, 143),
                (313, 1798 + phase * 0.45, -510, 0.03, 0.03, 155),
            ],
            outer=True,
        )
        strand(
            "Side filament",
            [
                (220, 1153, -368, 0.04, 0.04, 141),
                (228, 1260, -445, 8, 5, 144),
                (273, 1372, -482, 13, 8, 153),
                (369, 1478, -474, 12, 7, 149),
                (438, 1556, -457, 9, 6, 146),
                (470, 1654, -461, 7, 4, 136),
                (439, 1748 + phase * 0.57, -476, 5, 4, 124),
                (359, 1801 + phase * 0.62, -506, 0.03, 0.03, 119),
            ],
            outer=True,
            thin=True,
        )
        strand(
            "Sash curl",
            [
                (252, 1352, -409, 0.04, 0.04, 163),
                (305, 1482, -464, 41, 23, 146),
                (335, 1591, -461, 52, 29, 139),
                (337, 1694, -473, 44, 25, 154),
                (316, 1774, -503, 34, 18, 163),
                (316, 1831, -526, 25, 15, 165),
                (346, 1882 + phase * 0.56, -531, 15, 9, 161),
                (412, 1901 + phase * 0.61, -482, 8, 5, 137),
                (466, 1878 + phase * 0.7, -415, 0.03, 0.03, 125),
            ],
            outer=True,
        )
        strand(
            "Sash filament",
            [
                (291, 1650, -454, 0.03, 0.03, 133),
                (301, 1771, -474, 13, 7, 159),
                (288, 1883, -473, 17, 10, 161),
                (284, 1972 + phase * 0.37, -437, 16, 10, 191),
                (311, 2041 + phase * 0.62, -429, 9, 5, 186),
                (377, 2062 + phase * 0.66, -394, 0.04, 0.04, 169),
            ],
            outer=True,
            thin=True,
        )
    outer_waves(model)


def outer_waves(model: Sculpture):
    # These locks trace the visible envelope after the underlayer has parted at the wings.
    def wave(name, points, **params):
        lock(model, name, points, outer=True, steps=9, **params)

    wave(
        "Crossing lock",
        [
            (113, 393, -251, 0.08, 0.08, 156),
            (137, 570, -303, 34, 15, 161),
            (152, 772, -330, 51, 24, 162),
            (114, 957, -380, 67, 35, 167),
            (76, 1112, -424, 61, 30, 173),
            (40, 1275, -440, 38, 20, 184),
            (4, 1414, -447, 51, 22, 190),
            (-62, 1531, -466, 80, 34, 198),
            (-100, 1650, -492, 82, 38, 192),
            (-88, 1759, -528, 66, 37, 178),
            (-45, 1848, -557, 54, 31, 166),
            (13, 1931, -603, 37, 20, 159),
            (78, 1985, -619, 15, 8, 160),
            (133, 2002, -585, 0.05, 0.05, 149),
        ],
    )
    wave(
        "Cascading lock",
        [
            (-69, 275, -167, 0.07, 0.07, 205),
            (-116, 407, -270, 30, 12, 203),
            (-137, 583, -312, 52, 21, 201),
            (-133, 738, -332, 51, 24, 192),
            (-111, 907, -356, 50, 25, 190),
            (-58, 1062, -415, 58, 31, 187),
            (-9, 1208, -484, 75, 31, 179),
            (45, 1339, -518, 65, 31, 169),
            (90, 1439, -535, 55, 25, 158),
            (106, 1520, -552, 38, 21, 154),
            (95, 1596, -564, 30, 17, 156),
            (64, 1668, -564, 27, 14, 166),
            (29, 1736, -573, 19, 10, 179),
            (28, 1797, -592, 13, 7, 189),
            (52, 1860, -607, 7, 4, 195),
            (103, 1918, -622, 0.05, 0.05, 201),
        ],
    )
    wave(
        "Ribbon over hip",
        [
            (-154, 686, -284, 0.06, 0.06, 198),
            (-163, 822, -322, 25, 15, 202),
            (-137, 970, -354, 53, 28, 193),
            (-95, 1143, -395, 78, 32, 187),
            (-77, 1288, -434, 81, 30, 182),
            (-84, 1396, -472, 66, 30, 179),
            (-119, 1484, -500, 57, 26, 172),
            (-179, 1553, -518, 41, 21, 169),
            (-247, 1613, -527, 28, 17, 172),
            (-292, 1670, -533, 20, 11, 187),
            (-316, 1733, -542, 12, 7, 200),
            (-318, 1794, -545, 0.05, 0.05, 206),
        ],
    )
    wave(
        "Hip sweep",
        [
            (192, 745, -279, 0.05, 0.05, 143),
            (192, 924, -333, 37, 17, 159),
            (162, 1088, -386, 58, 25, 160),
            (137, 1211, -439, 65, 26, 159),
            (155, 1333, -475, 59, 26, 166),
            (209, 1432, -493, 68, 28, 174),
            (262, 1551, -484, 66, 31, 163),
            (273, 1662, -478, 49, 27, 151),
            (255, 1764, -500, 38, 20, 155),
            (261, 1847, -532, 24, 14, 165),
            (297, 1912, -519, 13, 7, 168),
            (371, 1934, -446, 0.05, 0.05, 171),
        ],
    )
    wave(
        "Undulating ends",
        [
            (175, 1113, -368, 0.04, 0.04, 147),
            (127, 1252, -441, 40, 21, 158),
            (92, 1392, -473, 56, 21, 178),
            (112, 1493, -488, 64, 28, 174),
            (161, 1607, -519, 75, 36, 166),
            (159, 1733, -547, 69, 31, 167),
            (127, 1849, -561, 54, 25, 173),
            (127, 1936, -578, 46, 22, 181),
            (159, 2005, -590, 31, 17, 183),
            (221, 2054, -532, 13, 8, 177),
            (281, 2065, -475, 0.04, 0.04, 165),
        ],
    )
    wave(
        "Silken ends",
        [
            (-141, 855, -258, 0.04, 0.04, 213),
            (-200, 1042, -335, 34, 23, 201),
            (-213, 1186, -396, 52, 25, 196),
            (-197, 1314, -437, 62, 32, 191),
            (-177, 1431, -451, 56, 31, 191),
            (-193, 1554, -462, 59, 29, 196),
            (-230, 1674, -478, 68, 29, 200),
            (-242, 1787, -497, 65, 34, 197),
            (-222, 1871, -523, 53, 25, 195),
            (-177, 1936, -567, 36, 20, 182),
            (-108, 1985, -589, 16, 10, 176),
            (-54, 2001, -611, 0.04, 0.04, 168),
        ],
        tone=0.17,
    )

    wave(
        "Parted tip",
        [
            (116, 1021, -371, 0.04, 0.04, 164),
            (108, 1118, -422, 21, 12, 165),
            (66, 1266, -497, 34, 16, 168),
            (42, 1387, -552, 31, 17, 178),
            (60, 1486, -574, 25, 12, 172),
            (78, 1564, -583, 16, 10, 161),
            (64, 1642, -587, 12, 8, 161),
            (22, 1714, -590, 7, 5, 174),
            (9, 1787, -591, 0.05, 0.05, 189),
        ],
        tone=0.02,
    )
    wave(
        "Turning curl",
        [
            (-31, 1290, -427, 0.03, 0.03, 183),
            (-51, 1396, -490, 13, 7, 191),
            (-84, 1479, -526, 22, 13, 183),
            (-148, 1556, -554, 19, 11, 170),
            (-220, 1613, -560, 13, 7, 154),
            (-271, 1667, -563, 9, 6, 139),
            (-307, 1748, -573, 0.04, 0.04, 129),
        ],
        thin=True,
    )
    wave(
        "Waist flick",
        [
            (113, 1360, -471, 0.04, 0.04, 153),
            (187, 1507, -527, 18, 12, 161),
            (197, 1643, -542, 24, 16, 167),
            (158, 1759, -573, 26, 14, 164),
            (117, 1839, -580, 23, 14, 163),
            (106, 1912, -600, 21, 11, 170),
            (126, 1972, -628, 16, 9, 172),
            (186, 2023, -624, 9, 5, 176),
            (246, 2044, -572, 0.04, 0.04, 183),
        ],
    )
    wave(
        "Sash wisp",
        [
            (-3, 1452, -479, 0.04, 0.04, 186),
            (-66, 1625, -547, 15, 9, 186),
            (-87, 1717, -567, 19, 12, 190),
            (-79, 1798, -585, 18, 10, 177),
            (-55, 1861, -611, 14, 8, 169),
            (-24, 1899, -636, 7, 5, 164),
            (20, 1920, -647, 0.04, 0.04, 149),
        ],
    )
    wave(
        "Feathered tip",
        [
            (-181, 1761, -475, 0.03, 0.03, 196),
            (-182, 1838, -538, 19, 11, 202),
            (-155, 1908, -577, 26, 14, 193),
            (-110, 1951, -589, 22, 10, 176),
            (-33, 1981, -624, 15, 8, 168),
            (25, 1975, -652, 0.05, 0.05, 153),
        ],
        thin=True,
    )
    wave(
        "Curl over tail",
        [
            (37, 1808, -506, 0.04, 0.04, 170),
            (21, 1880, -569, 23, 16, 163),
            (-2, 1965, -608, 39, 19, 188),
            (2, 2037, -620, 34, 16, 189),
            (32, 2107, -604, 21, 13, 191),
            (81, 2151, -606, 10, 7, 187),
            (143, 2165, -568, 0.04, 0.04, 181),
        ],
        tone=0.42,
    )
