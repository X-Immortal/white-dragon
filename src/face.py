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
    (430, 179, 205, -224),
    (510, 181, 215, -216),
    (552, 181, 208, -201),
    (579, 179, 200, -184),
    (605, 175, 196, -164),
    (630, 165, 198, -148),
    (654, 152, 206, -122),
    (680, 137.5, 212, -91),
    (698, 128, 213, -62),
    (711, 119.8, 211, -39),
    (723, 108.3, 205, -14),
    (740, 86, 194, 21),
    (755, 60.6, 183, 66),
    (769, 34.1, 176, 114),
    (780, 11.7, 171, 148),
    (783, 4.8, 168, 156),
    (784, 0.025, 163.04, 162.96),
]


def relief(x, y):
    X = abs(x)
    socket = -22 * bell(X, 109, 59) * bell(y, 597, 41)
    cheek = 4 * bell(X, 99, 47) * bell(y, 655, 43)
    nose = (
        bell(x, 0, 24)
        * profile(
            [
                (540, 0),
                (605, 2),
                (623, 5),
                (638, 9),
                (650, 18),
                (660, 30),
                (663, 31),
                (667, 28),
                (680, 17),
                (698, 7),
                (709, 2),
                (720, 0),
            ],
            y,
        )[..., 0]
    )
    lips = bell(x, 0, 26) * (3 * bell(y, 714, 5) - 2 * bell(y, 726, 4) + 1.8 * bell(y, 732, 5))
    return socket + cheek + nose + lips


def contour(front, back, c, y):
    # Bring the temples forward without flattening the centre of the face.
    plane = (0.075 + 0.175 * smooth(647, 738, y)) * bell(y, 619, 180)
    temple = 0.44 * smooth(0.86, 0.18, c) * bell(y, 585, 89)
    shape = c * (1 + (plane + temple) * (1 - c * c) * smooth(-0.26, 0.24, c))
    return (front + back) * 0.5 + (front - back) * 0.5 * shape


def skin_depth(x, y):
    w, front, back = np.moveaxis(profile(SECTIONS, y), -1, 0)
    c = sqrt(np.maximum(0, 1 - (x / w) ** 2))
    return contour(front, back, c, y) + relief(x, y) * smooth(0.04, 0.5, c)


def head(model: Sculpture):
    model.group = "Face"
    y = np.unique(
        np.r_[
            np.linspace(242, 545, 46),
            np.linspace(545, 635, 48),
            np.linspace(635, 671, 37),
            np.linspace(671, 685, 9),
            np.linspace(685, 784, 57),
            [k[0] for k in SECTIONS],
        ]
    )[:, None]
    # Tighten the meridians near the bridge for the small nose and lip highlights.
    a = angles(240)
    a -= 0.69 * sin(a) * np.exp(12 * (cos(a) - 1))
    w, front, back = np.moveaxis(profile(SECTIONS, y), -1, 0)
    x = w * sin(a)
    c = cos(a)
    z = contour(front, back, c, y) + relief(x, y) * smooth(0.04, 0.5, c)
    X = abs(x)
    blush = bell(X, 106, 52) * bell(y, 645, 28)
    flush = bell(X, 92, 78) * bell(y, 644, 55)
    shadow = bell(X, 89, 66) * bell(y, 582, 27)
    color = mix("fff4f0", "f4abb5", 0.23 * blush + 0.094 * flush + 0.06 * bell(x, 0, 24) * bell(y, 657, 15))
    color = mix(color, "df8e96", 0.36 * shadow + 0.2 * bell(X, 88, 52) * bell(y, 627, 7))
    color = mix(color, "d77388", 0.12 * bell(y, 713, 7) * bell(x, 0, 22))
    color = mix(color, "cf8190", 0.18 * smooth(0.68, 0.05, c) + 0.55 * smooth(525, 390, y))
    glint = ((x - 0.9 + 0.14 * (y - 649)) / 7.6) ** 2 + ((y - 649) / 8.4) ** 2
    color = mix(color, "ffffff", smooth(1.66, 0.43, glint))
    color = mix(color, "ae746f", 0.93 * bell(x, -0.8 + 0.21 * (y - 663), 1.55) * bell(y, 663, 2.6))
    model.surface("Head", xyz(x, y, z), color, Finish.SKIN, loop=True)

    def line(name, keys, shade, z_offset=0.75):
        pts = [(x, y, skin_depth(x, y) + z_offset, r) for x, y, r in keys]
        model.stroke(name, pts, shade, steps=5)

    line(
        "Upper lip",
        [
            (-11.5, 715, 0.15),
            (-8.7, 714.1, 1.2),
            (-5.4, 713, 0.69),
            (0, 712.6, 0.21),
            (5.4, 713, 0.69),
            (8.7, 714.1, 1.2),
            (11.5, 715, 0.15),
        ],
        "773f52",
    )
    line("Lower lip glint", [(-4, 719, 0.1), (0, 719, 0.66), (5, 719, 0.1)], "fffaf7")

    eye(model)
    ears(model)


def upper(x):
    return profile(
        [(48, 597), (56, 591), (71, 584.3), (98, 579), (121, 577.8), (141, 579.7), (148, 581), (152, 582)],
        x,
    )[..., 0]


def lower(x):
    return profile(
        [
            (48, 597),
            (57, 610),
            (70, 624),
            (88, 628.4),
            (110, 628),
            (126, 621.9),
            (141, 607),
            (149, 595),
            (152, 582),
        ],
        x,
    )[..., 0]


def lens(x, y):
    u = np.clip((x - 48) / 104, 0, 1)
    v = (y - upper(x)) / np.maximum(1, lower(x) - upper(x))
    return (
        skin_depth(x, y)
        + 0.66
        + (0.8 + 6.4 * np.clip(4 * v * (1 - v), 0, 1) ** 0.83) * np.sin(pi * u) ** 0.98
    )


def eye(model: Sculpture):
    model.group = "Eyes"
    start = len(model.parts)
    # The upper lid crops the iris. Its rim and pupil follow the convex eye.
    x = np.linspace(48.05, 151.94, 148)[None, :]
    v = samples(74)
    y = upper(x) * (1 - v) + lower(x) * v
    z = lens(x, y)
    dx = x - 91.5
    dy = y - 600.3
    r = sqrt((dx / 31.3) ** 2 + (dy / 37) ** 2)
    white = mix("fffcff", "b6a1bb", 0.45 * smooth(0.65, 0.07, v) + 0.38 * smooth(0.38, 0.30, v))
    white = mix(white, "d38293", 0.54 * smooth(57, 44, x) + 0.34 * smooth(143, 159, x))
    iris = mix("625380", "b4a2e3", smooth(578, 609, y))
    iris = mix(iris, "e8e6ff", 0.86 * smooth(601, 624, y))
    iris = mix(iris, "403055", 0.38 * smooth(588, 579, y))
    theta = np.arctan2(dy, dx)
    threads = 0.5 + 0.5 * sin(45 * theta + 2 * sin(18 * theta))
    iris = mix(iris, "ffecff", 0.086 * threads * bell(r, 0.77, 0.12) * smooth(-7, 5, dy))
    iris = mix(iris, "5d4376", (0.25 + 0.5 * smooth(625, 599, y)) * smooth(0.78, 0.98, r))
    iris = mix(iris, "34243e", 0.9 * smooth(0.922, 0.987, r))
    iris = mix(iris, "ebddff", 0.47 * bell(dx, 2, 22) * bell(dy, 19, 11))
    iris = mix(iris, "b4cbff", 0.64 * bell(dx, 23, 4) * bell(dy, 8, 6))
    iris = mix(iris, "bc9ce6", 0.57 * bell(dx, -20, 5) * bell(dy, 11, 6))
    pupil = sqrt(((dx - 0.145 * dy) / 3.68) ** 2 + ((dy - 0.6) / 6.9) ** 2)
    iris = mix(iris, "493560", 0.27 * bell(pupil, 0, 1.45))
    iris = mix(iris, "362747", smooth(1.17, 0.89, pupil))
    iris = mix(iris, "201a39", 0.8 * bell(pupil, 0, 0.8))
    iris = mix(iris, "8380d4", 0.48 * bell(dx, 1, 3) * bell(dy, 6, 3))
    color = mix(white, iris, smooth(1.02, 0.985, r))
    color = mix(color, "281933", 0.42 * smooth(5, 0, y - upper(x)))
    for cx, cy, rx, ry, alpha in [
        (105, 585, 4.5, 2.62, 1),
        (111, 587, 1.8, 1.3, 0.96),
        (79, 615, 2.0, 1.15, 0.68),
        (113, 599, 1.1, 1.05, 0.65),
        (116, 611, 1.6, 1.35, 0.77),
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
            (47, 601, 0.07),
            (57, 593, 1.2),
            (81, 582, 2.9),
            (102, 579, 3),
            (126, 579, 3),
            (144, 580, 3),
            (151, 585, 0.5),
        ],
        "6d374e",
        1.4,
        True,
    )
    # A ribbon lets the corner of the upper lash taper into a distinct wing.
    lash = [
        (45, 600, 600.1),
        (52, 592, 595),
        (60, 583, 590),
        (76, 575, 585),
        (101, 570, 582),
        (123, 568, 582),
        (144, 569, 585),
        (152, 573, 590),
        (161, 576, 584),
        (173, 578, 578.1),
    ]
    xx = np.linspace(lash[0][0], lash[-1][0], 68)[None, :]
    t = samples(8)
    top, bottom = np.moveaxis(profile(lash, xx), -1, 0)
    yy = top * (1 - t) + bottom * t
    d = lens(xx, yy) + 1.0 + 1.3 * sin(pi * t)
    d = np.maximum(d, skin_depth(np.minimum(xx, 158), yy) + 2.5)
    c = mix("362238", "563249", 0.64 * bell(t, 0.43, 0.25))
    c = mix(c, "9d5964", 0.5 * smooth(135, 175, xx))
    c = mix(c, "20152d", 0.68 * smooth(0.64, 0.94, t))
    model.surface("Upper lash", xyz(xx, yy, d), c, Finish.INK)
    accent(
        "Wing",
        [
            (139, 579, 1),
            (149, 581, 5.4),
            (152, 586, 4.2),
            (150, 594, 2.9),
            (145, 604, 1.2),
            (141, 609, 0.15),
        ],
        "553046",
        2.4,
        True,
    )
    accent("Lash tip", [(133, 577, 0.12), (145, 574, 2.1), (157, 570, 0.2)], "322336", 4.2, True)
    accent("Outer lash", [(145, 582, 0.1), (155, 578, 2.1), (166, 572, 0.06)], "332035", 4.2, True)
    accent("Inner lash", [(46, 600, 0.13), (59, 591, 1), (75, 585, 0.14)], "714458", 2, True)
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
            "f7c7c8",
            0.29,
        )
    model.reflect(start)


def ear_plane(x):
    return 62 - 0.94 * (x - 158) - 52 * smooth(279, 160, x)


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
        (201, 659),
        (173, 663),
        (152, 651),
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
    z = ear_plane(x) + offset * (1 - 0.66 * smooth(263, 358, x)) + 5 * bell(y, 588, 22)
    paint = mix("edb6ac", "fff3eb", smooth(-20, 8, offset))
    paint = mix(
        paint, "bf6c79", smooth(8, 12, np.arange(len(rings))[:, None]) * (0.44 + 0.43 * bell(y, 598, 22))
    )
    paint = mix(paint, "ffcabe", smooth(600, 651, y) * 0.7)
    model.surface("Auricle", xyz(x, y, z), paint, Finish.SKIN, loop=True)

    def fold(name, pts, c):
        model.stroke(name, [(x, y, ear_plane(x) + dz, r) for x, y, dz, r in pts], c, Finish.SKIN)

    fold(
        "Antihelix",
        [(203, 647, 1, 0.5), (217, 634, -2, 6), (245, 619, -5, 6), (273, 604, -1, 4), (307, 599, 3, 0.2)],
        "ffdacf",
    )
    fold("Concha", [(169, 615, 2, 0.1), (187, 619, 0, 8), (187, 641, 1, 9), (179, 654, 4, 0.1)], "ffd8cd")
    model.reflect(start)
