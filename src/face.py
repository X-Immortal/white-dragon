"""Sculpted facial planes, curved eye surfaces, individual lash lines and pointed ears."""

import numpy as np
from numpy import cos, pi, sin, sqrt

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
    xyz,
)

# Height, half breadth, forehead-to-chin contour, back of skull.
SECTIONS = [
    (242, 0.025, -10.96, -11.04),
    (246, 40, 28, -68),
    (268, 91, 92, -133),
    (309, 140, 146, -182),
    (360, 166, 178, -207),
    (430, 180, 205, -224),
    (510, 184, 218, -216),
    (552, 181, 218, -201),
    (579, 178, 216, -184),
    (606, 174, 211, -163),
    (629, 171, 210, -148),
    (654, 164, 207, -122),
    (680, 153, 200, -92),
    (700, 141, 195, -62),
    (722, 120, 191, -20),
    (742, 91, 183, 24),
    (759, 58, 175, 73),
    (773, 26, 171, 125),
    (780, 10, 169, 153),
    (782, 0.025, 162.04, 161.96),
]


def relief(x, y):
    X = abs(x)
    socket = -14 * bell(X, 106, 51) * bell(y, 602, 41)
    cheek = 7 * bell(X, 101, 48) * bell(y, 656, 38)
    nose = bell(x, 0, 20) * np.interp(
        y, [535, 602, 623, 638, 650, 655, 658, 661, 669, 686], [0, 6, 12, 20, 28, 32, 32, 28, 14, 0]
    )
    bridge = 6 * bell(x, 0, 29) * bell(y, 629, 44)
    lips = bell(x, 0, 27) * (6 * bell(y, 708, 8) + 5 * bell(y, 718, 6) - 1.7 * bell(y, 728, 6))
    return socket + cheek + nose + bridge + lips


def contour(w, front, back, c, y):
    # A flatter plane under the eyes eases into the more rounded temples.
    return (front + back) * 0.5 + (front - back) * 0.5 * c * (
        1 + 0.34 * (1 - c * c) * smooth(0, 0.78, c) * bell(y, 604, 181)
    )


def skin_depth(x, y):
    w, front, back = np.moveaxis(profile(SECTIONS, y), -1, 0)
    c = sqrt(np.maximum(0, 1 - (x / w) ** 2))
    return contour(w, front, back, c, y) + relief(x, y) * smooth(0.04, 0.5, c)


def head(model: Sculpture):
    model.group = "Face"
    y = np.unique(
        np.r_[
            np.linspace(242, 545, 46),
            np.linspace(545, 685, 82),
            np.linspace(685, 782, 55),
            [k[0] for k in SECTIONS],
        ]
    )[:, None]
    a = angles(192)
    w, front, back = np.moveaxis(profile(SECTIONS, y), -1, 0)
    x = w * sin(a)
    c = cos(a)
    z = contour(w, front, back, c, y) + relief(x, y) * smooth(0.04, 0.5, c)
    X = abs(x)
    blush = bell(X, 106, 52) * bell(y, 645, 28)
    flush = bell(X, 92, 78) * bell(y, 644, 55)
    shadow = bell(X, 89, 66) * bell(y, 582, 27)
    color = mix("fff0ec", "f4abb5", 0.31 * blush + 0.20 * flush + 0.14 * bell(x, 0, 24) * bell(y, 657, 15))
    color = mix(color, "df8e96", 0.36 * shadow + 0.2 * bell(X, 88, 52) * bell(y, 627, 7))
    color = mix(color, "d77388", 0.19 * bell(y, 713, 7) * bell(x, 0, 22))
    color = mix(color, "cf8190", 0.34 * smooth(0.73, 0.05, c) + 0.55 * smooth(525, 390, y))
    color = mix(color, "fffdfb", 1.0 * bell(x, 0, 7) * bell(y, 650, 7))
    color = mix(color, "cb8a81", 0.88 * bell(x, -1, 2.1) * bell(y, 664, 2.7))
    model.surface("Head", xyz(x, y, z), color, Finish.SKIN, loop=True)

    def line(name, keys, shade, z_offset=0.75):
        pts = [(x, y, skin_depth(x, y) + z_offset, r) for x, y, r in keys]
        model.stroke(name, pts, shade, steps=5)

    line(
        "Upper lip",
        [
            (-13, 716, 0.18),
            (-10.2, 714.2, 1.5),
            (-6, 713, 1.1),
            (0, 712.9, 0.47),
            (6, 713, 1.1),
            (10.2, 714.2, 1.5),
            (13, 716, 0.18),
        ],
        "773f52",
    )
    line("Lower lip glint", [(-4, 719, 0.1), (0, 719, 1), (5, 719, 0.1)], "fffaf7")

    eye(model)
    ears(model)


def upper(x):
    return profile(
        [(44, 600), (54, 591), (71, 584.3), (98, 579), (121, 577.8), (142, 579.6), (154, 582), (159, 584)],
        x,
    )[..., 0]


def lower(x):
    return profile(
        [
            (44, 600),
            (54, 610),
            (71, 622.5),
            (90, 628.5),
            (109, 628),
            (128, 621),
            (144, 607),
            (154, 595),
            (159, 584),
        ],
        x,
    )[..., 0]


def lens(x, y):
    u = np.clip((x - 44) / 115, 0, 1)
    v = (y - upper(x)) / np.maximum(1, lower(x) - upper(x))
    return (
        skin_depth(x, y)
        + 0.66
        + (1.2 + 10 * np.clip(4 * v * (1 - v), 0, 1) ** 0.83) * np.sin(pi * u) ** 0.98
    )


def eye(model: Sculpture):
    model.group = "Eyes"
    start = len(model.parts)
    # The upper lid crops the iris. Its rim and pupil follow the convex eye.
    x = np.linspace(44.05, 158.94, 148)[None, :]
    v = samples(74)
    y = upper(x) * (1 - v) + lower(x) * v
    z = lens(x, y)
    dx = x - 91.5
    dy = y - 600.3
    r = sqrt((dx / 32.3) ** 2 + (dy / 35) ** 2)
    white = mix("fffcff", "b6a1bb", 0.45 * smooth(0.65, 0.07, v) + 0.38 * smooth(0.38, 0.30, v))
    white = mix(white, "d38293", 0.54 * smooth(57, 44, x) + 0.34 * smooth(143, 159, x))
    iris = mix("524674", "b9a2e5", smooth(579, 613, y))
    iris = mix(iris, "e1dffa", 0.94 * smooth(604, 631, y))
    iris = mix(iris, "403055", 0.42 * smooth(590, 578, y))
    theta = np.arctan2(dy, dx)
    threads = 0.5 + 0.5 * sin(45 * theta + 2 * sin(18 * theta))
    iris = mix(iris, "ffecff", 0.13 * threads * bell(r, 0.77, 0.12) * smooth(-7, 5, dy))
    iris = mix(iris, "5d4376", (0.25 + 0.5 * smooth(625, 599, y)) * smooth(0.78, 0.98, r))
    iris = mix(iris, "34243e", 0.9 * smooth(0.922, 0.987, r))
    iris = mix(iris, "ebddff", 0.80 * bell(dx, 2, 22) * bell(dy, 19, 11))
    iris = mix(iris, "b4cbff", 0.84 * bell(dx, 23, 4) * bell(dy, 8, 6))
    iris = mix(iris, "bc9ce6", 0.88 * bell(dx, -20, 5) * bell(dy, 11, 6))
    pupil = sqrt(((dx - 0.12 * dy) / 4.1) ** 2 + ((dy - 1) / 7.1) ** 2)
    iris = mix(iris, "493560", 0.58 * bell(pupil, 0, 2))
    iris = mix(iris, "362747", smooth(1.18, 0.81, pupil))
    iris = mix(iris, "201a39", 0.8 * bell(pupil, 0, 0.8))
    iris = mix(iris, "8380d4", 0.65 * bell(dx, 1, 3) * bell(dy, 6, 3))
    color = mix(white, iris, smooth(1.02, 0.985, r))
    color = mix(color, "281933", 0.56 * smooth(7, 0, y - upper(x)))
    for cx, cy, rx, ry, alpha in [
        (105, 585, 4.6, 2.75, 1),
        (111, 587, 1.8, 1.3, 0.96),
        (79, 615, 2.5, 1.45, 0.90),
        (113, 599, 1.35, 1.25, 0.95),
        (116, 611, 2.0, 1.65, 0.98),
        (86, 592, 1.6, 1, 0.64),
    ]:
        q = ((x - cx) / rx) ** 2 + ((y - cy - 0.23 * (x - cx)) / ry) ** 2
        color = mix(color, "ffffff", alpha * smooth(1.6, 0.47, q))
    model.surface("Iris and sclera", xyz(x, y, z), color, Finish.EYE)
    model.reflect(start)
    model.group = "Eyelids"
    start = len(model.parts)

    def accent(name, keys, color, depth=0.95, follow=False):
        pts = []
        for X, Y, radius in keys:
            h = lens(X, Y) if follow else skin_depth(X, Y)
            pts.append([X, Y, h + depth, radius])
        model.stroke(name, pts, color, steps=4)

    accent(
        "Double eyelid",
        [(39, 590, 0.08), (52, 579, 1), (74, 570, 1.4), (94, 567, 1.4), (121, 567, 1.1), (136, 569, 0.09)],
        "b5717d",
    )
    accent(
        "Lid rose",
        [
            (45, 605, 0.07),
            (57, 593, 1.2),
            (81, 582, 2.9),
            (102, 579, 3),
            (126, 579, 3),
            (147, 580, 3),
            (157, 585, 0.5),
        ],
        "6d374e",
        1.4,
        True,
    )
    # A ribbon lets the corner of the upper lash taper into a distinct wing.
    lash = [
        (40, 604, 604.1),
        (48, 593, 597),
        (60, 583, 590),
        (76, 576, 585),
        (101, 570, 581),
        (123, 568, 581),
        (149, 571, 586),
        (159, 574, 590),
        (168, 577, 583),
        (179, 577, 577.1),
    ]
    xx = np.linspace(40, 179, 68)[None, :]
    t = samples(8)
    top, bottom = np.moveaxis(profile(lash, xx), -1, 0)
    yy = top * (1 - t) + bottom * t
    d = lens(xx, yy) + 1.0 + 1.3 * sin(pi * t)
    d = np.maximum(d, skin_depth(np.minimum(xx, 154), yy) + 2.5)
    c = mix("362238", "563249", 0.83 * bell(t, 0.43, 0.25))
    c = mix(c, "9d5964", 0.5 * smooth(135, 175, xx))
    c = mix(c, "20152d", 0.68 * smooth(0.64, 0.94, t))
    model.surface("Upper lash", xyz(xx, yy, d), c, Finish.INK)
    accent(
        "Wing",
        [
            (145, 579, 1),
            (154, 581, 5.4),
            (157, 586, 4.2),
            (157, 594, 2.9),
            (150, 604, 1.2),
            (146, 609, 0.15),
        ],
        "553046",
        2.4,
        True,
    )
    accent("Lash tip", [(133, 577, 0.12), (145, 574, 2.1), (157, 570, 0.2)], "322336", 4.2, True)
    accent("Outer lash", [(145, 582, 0.1), (155, 578, 2.1), (166, 572, 0.06)], "332035", 4.2, True)
    accent("Inner lash", [(45, 603, 0.13), (59, 591, 1), (75, 585, 0.14)], "714458", 2, True)
    accent(
        "Lower lid outer",
        [(127, 622, 0.12), (117, 626.6, 1.35), (109, 628.7, 1.06), (100, 629, 0.04)],
        "774d67",
        0.43,
        True,
    )
    accent(
        "Lower lid inner",
        [(87, 629, 0.05), (77, 626.1, 0.92), (70, 622, 1.04), (66, 620, 0.05)],
        "836079",
        0.43,
        True,
    )
    accent(
        "Brow",
        [
            (44, 519, 0.12),
            (56, 516, 2.0),
            (82, 512, 2.4),
            (110, 511, 1.55),
            (133, 515, 0.78),
            (152, 521, 0.16),
        ],
        "846371",
    )
    accent(
        "Brow glint", [(48, 518, 0.08), (65, 515, 0.83), (91, 512, 0.56), (121, 513, 0.1)], "d7b5bc", 2.68
    )
    for i in range(4):
        x0 = 87 + 8 * i
        accent(
            "Blush",
            [(x0 + 3, 638 + i % 2 * 3, 0.05), (x0, 642 + i % 2 * 3, 0.56), (x0 - 3, 646 + i % 2 * 3, 0.05)],
            "f5b7bb",
            0.29,
        )
    model.reflect(start)


def ears(model: Sculpture):
    model.group = "Ears"
    start = len(model.parts)
    # A continuously folded shell from the underside across the helix into the concha.
    outline = [
        (133, 607),
        (170, 587),
        (211, 580),
        (272, 577),
        (323, 588),
        (358, 599),
        (327, 611),
        (291, 634),
        (252, 658),
        (204, 669),
        (176, 671),
        (152, 657),
        (138, 635),
        (133, 607),
    ]
    a = np.linspace(0, 1, 104, endpoint=False)
    boundary = spline(outline, a)
    rings = np.array(
        [
            [0.002, -33],
            [0.36, -32],
            [0.76, -25],
            [0.93, -17],
            [1, -8],
            [1.01, 0],
            [0.98, 6],
            [0.94, 10],
            [0.89, 12],
            [0.84, 10],
            [0.79, 4],
            [0.75, 0],
            [0.72, -4],
            [0.63, -10],
            [0.46, -15],
            [0.25, -20],
            [0.002, -21],
        ]
    )
    scale, offset = rings.T[:, :, None]
    x = 211 + scale * (boundary[:, 0] - 211)
    y = 623 + scale * (boundary[:, 1] - 623)
    z = 62 - 0.94 * (x - 158) + offset * (1 - 0.66 * smooth(263, 358, x)) + 5 * bell(y, 588, 22)
    paint = mix("edb6ac", "fff3eb", smooth(-20, 8, offset))
    paint = mix(
        paint, "bf6c79", smooth(8, 12, np.arange(len(rings))[:, None]) * (0.44 + 0.43 * bell(y, 598, 22))
    )
    paint = mix(paint, "ffcabe", smooth(600, 651, y) * 0.7)
    model.surface("Auricle", xyz(x, y, z), paint, Finish.SKIN, loop=True)

    def fold(name, pts, c):
        model.stroke(name, [(x, y, 62 - 0.94 * (x - 158) + dz, r) for x, y, dz, r in pts], c, Finish.SKIN)

    fold(
        "Antihelix",
        [(205, 655, 2, 0.5), (217, 635, -2, 6), (245, 619, -5, 6), (273, 604, -1, 4), (307, 599, 3, 0.2)],
        "ffdacf",
    )
    fold("Concha", [(169, 615, 2, 0.1), (187, 619, 0, 8), (187, 641, 1, 9), (179, 654, 4, 0.1)], "ffd8cd")
    model.reflect(start)
