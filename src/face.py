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
    (654, 153, 206, -122),
    (680, 140.5, 212, -91),
    (698, 132, 213, -62),
    (711, 124.5, 211, -39),
    (723, 112.2, 205, -14),
    (740, 88.5, 194, 21),
    (755, 61.7, 183, 66),
    (769, 35.1, 176, 114),
    (780, 13.7, 171, 148),
    (784, 5.7, 168, 156),
    (786, 0.025, 163.04, 162.96),
]


def relief(x, y):
    X = abs(x)
    socket = -22 * bell(X, 81, 54) * bell(y, 607, 43) * smooth(0, 40, X)
    cheek = 6 * bell(X, 98, 54) * bell(y, 671, 49)
    nose = (
        bell(x, 0, 24)
        * profile(
            [
                (540, 0),
                (605, 2),
                (623, 5),
                (640, 9),
                (652, 18),
                (662, 30),
                (665, 31),
                (669, 28),
                (682, 17),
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
            np.linspace(685, 786, 57),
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
    color = mix("fff4f0", "f4abb5", 0.23 * blush + 0.094 * flush + 0.06 * bell(x, 0, 24) * bell(y, 660, 15))
    color = mix(color, "df8e96", 0.36 * shadow + 0.2 * bell(X, 88, 52) * bell(y, 627, 7))
    color = mix(color, "d77388", 0.12 * bell(y, 713, 7) * bell(x, 0, 22))
    color = mix(color, "cf8190", 0.18 * smooth(0.68, 0.05, c) + 0.55 * smooth(525, 390, y))
    glint = ((x - 0.9 + 0.14 * (y - 652)) / 7.6) ** 2 + ((y - 652) / 8.4) ** 2
    color = mix(color, "ffffff", smooth(1.66, 0.43, glint))
    color = mix(color, "ae746f", 0.93 * bell(x, -0.8 + 0.21 * (y - 665), 1.55) * bell(y, 665, 2.6))
    model.surface("Head", xyz(x, y, z), color, Finish.SKIN, loop=True)

    def line(name, keys, shade, z_offset=0.75):
        pts = [(x, y, skin_depth(x, y) + z_offset, r) for x, y, r in keys]
        model.stroke(name, pts, shade, steps=5)

    line(
        "Upper lip",
        [
            (-13.3, 715.6, 0.15),
            (-9.6, 715, 1.18),
            (-5.4, 713.9, 0.69),
            (0, 713.6, 0.13),
            (5.4, 713.9, 0.69),
            (9.6, 715, 1.18),
            (13.3, 715.6, 0.15),
        ],
        "773f52",
    )
    line("Lower lip glint", [(-4, 719, 0.1), (0, 719, 0.66), (5, 719, 0.1)], "fffaf7")

    eye(model)
    eyelids(model)
    ears(model)


def upper(x):
    return profile(
        [
            (50, 595),
            (63, 589),
            (78, 583.1),
            (98, 580.9),
            (119, 581.5),
            (135, 583),
            (145, 584.8),
            (149, 587),
        ],
        x,
    )[..., 0]


def lower(x):
    return profile(
        [
            (50, 595),
            (54, 608),
            (63, 619),
            (71, 623.8),
            (90, 625.5),
            (104, 626.3),
            (114, 625),
            (123, 618),
            (136, 604.4),
            (144, 596),
            (149, 587),
        ],
        x,
    )[..., 0]


def lens(x, y):
    u = np.clip((x - 50) / 99, 0, 1)
    top = upper(x)
    v = (y - top) / np.maximum(1, lower(x) - top)
    bulge = 0.8 + 6.4 * np.clip(4 * v * (1 - v), 0, 1) ** 0.83
    return skin_depth(x, y) + 0.66 + bulge * sin(pi * u) ** 0.98


def eye_color(x, y):
    dx = x - 92.1
    dy = y - 599.2
    lid_distance = y - upper(x)
    r = sqrt((dx / 30.1) ** 2 + ((dy + 2.05) / 33.9) ** 2)

    # The lid casts a clean shadow across the sclera and a quieter one inside the iris.
    shadow_edge = y - (594.4 + 0.0025 * (x - 70) ** 2)
    white = mix(
        "fffaff", "b9a6ca", 0.64 * smooth(2.3, -2, shadow_edge) + 0.18 * smooth(15, 1, lid_distance)
    )
    white = mix(white, "d88c9a", 0.44 * smooth(59, 50, x) + 0.22 * smooth(134, 151, x))
    iris = mix("7566a2", "b6a5df", smooth(574, 608, y))
    iris = mix(iris, "35243d", 0.31 * smooth(6.5, 0, lid_distance))
    iris = mix(iris, "e2d4f4", 0.58 * smooth(597, 624, y))
    ripple = dy - 0.014 * (dx + 1.75) ** 2
    iris = mix(iris, "f6ebff", 0.48 * smooth(-1.2, 1.25, ripple))
    iris = mix(iris, "f0e7fb", 0.56 * bell(dx, -3, 23) * bell(y, 617, 14))
    iris = mix(iris, "775d9c", 0.24 * smooth(0.76, 0.95, r) * smooth(618, 581, y))
    edge = mix("281c39", "5e476a", smooth(598, 628, y))
    iris = mix(iris, edge, smooth(0.92, 0.97, r))

    half_width = 3.42 - 0.46 * np.tanh(abs(dy) / 4)
    pupil = sqrt(((dx + 1.45 + 0.151 * dy) / half_width) ** 2 + (dy / 6.11) ** 2)
    iris = mix(iris, "51416b", 0.26 * bell(pupil, 0, 1.52))
    iris = mix(iris, "2b1d3a", smooth(1.15, 0.84, pupil))
    iris = mix(iris, "887ba4", 0.52 * bell(dx, -1.27, 1.5) * bell(dy, 1, 3.6))
    color = mix(white, iris, smooth(1.015, 0.98, r))
    return mix(color, "342239", 0.50 * smooth(3, 0, lid_distance))


def eye(model: Sculpture):
    model.group = "Eyes"
    # Stop just inside each corner to keep the end quads open.
    x = np.linspace(50.03, 148.97, 182)[None, :]
    v = samples(87)
    y = upper(x) * (1 - v) + lower(x) * v
    z = lens(x, y)
    color = eye_color(x, y)
    # Both eyes reflect the same light high on the viewer's right.
    for side, name in [(1, "L"), (-1, "R")]:
        paint = color
        for cx, cy, rx, ry, slope, alpha in [
            (92 + side * 10.9, 586.3, 5.4, 2.88, 0.3 * side, 0.88 if side == 1 else 0.59),
            (63, 606, 3.25, 2.1, -0.24, 0.92),
        ]:
            q = ((x - cx) / rx) ** 2 + ((y - cy - slope * (x - cx)) / ry) ** 2
            paint = mix(paint, "fffdff", alpha * smooth(1.48, 0.45, q))
        model.surface(f"Iris and sclera · {name}", xyz(side * x, y, z), paint, Finish.EYE, reverse=side < 0)


def eyelids(model: Sculpture):
    model.group = "Eyelids"
    start = len(model.parts)

    def accent(name, keys, color, depth=0.95, follow=False):
        pts = []
        for X, Y, radius in keys:
            h = lens(X, Y) if follow else skin_depth(X, Y)
            pts.append([X, Y, h + depth, radius])
        model.stroke(name, pts, color, steps=4)

    def lash_depth(x, y):
        # The tip leaves the temple along a tangent so it also tapers in profile.
        corner = np.minimum(x, 151)
        return np.maximum(lens(x, y), skin_depth(corner, y) + 1.15 - 0.78 * (x - corner))

    accent(
        "Double eyelid",
        [
            (40, 582, 0.08),
            (54, 572.2, 0.95),
            (76, 565.8, 1.4),
            (98, 563.1, 1.4),
            (124, 564, 0.94),
            (140, 567, 0.06),
        ],
        "b28189",
    )
    lash = [
        (44, 597.7, 597.8),
        (51, 588, 595.0),
        (67, 577.4, 588.9),
        (85, 571, 583.1),
        (102, 568.25, 581.7),
        (122, 568.8, 582.2),
        (139, 570.1, 584.6),
        (149, 573.8, 586.5),
        (158, 578.1, 587.2),
        (175, 584.1, 584.2),
    ]
    xx = np.linspace(lash[0][0], lash[-1][0], 100)[None, :]
    t = samples(18)
    top, bottom = np.moveaxis(profile(lash, xx), -1, 0)
    yy = top * (1 - t) + bottom * t
    d = lash_depth(xx, yy) + 1.3 + 1.25 * sin(pi * t) * smooth(174, 155, xx)
    c = mix("260f1e", "5b3349", 0.61 * bell(t, 0.42, 0.34))
    c = mix(c, "794858", 0.73 * smooth(138, 174, xx))
    c = mix(c, "18071b", 0.8 * smooth(0.60, 0.99, t))
    c = mix(c, "bfa6c9", 0.69 * bell(xx + t * 38, 100, 10) * bell(t, 0.31, 0.10))
    c = mix(c, "a77998", 0.58 * bell(xx + t * 32, 118, 10) * bell(t, 0.46, 0.17))
    c = mix(c, "926583", 0.50 * bell(xx - t * 26, 115, 11) * bell(t, 0.57, 0.18))
    model.surface("Upper lash", xyz(xx, yy, d), c, Finish.INK)

    # Triangular lash wing along the outside corner.
    yy = np.linspace(581.5, 610, 42)[:, None]
    inside, outside = np.moveaxis(
        profile(
            [
                (581.5, 143.8, 151),
                (582.3, 144, 165),
                (584.2, 144, 174.9),
                (588, 142.9, 162),
                (596, 140.4, 151),
                (605, 133.7, 138),
                (610, 129.7, 129.8),
            ],
            yy,
        ),
        -1,
        0,
    )
    u = samples(16).T
    xx = inside * (1 - u) + outside * u
    d = lash_depth(xx, yy) + 0.65
    c = mix("42233e", "784b60", 0.76 * smooth(0, 0.5, u))
    c = mix(c, "352234", 0.55 * smooth(0.72, 1, u))
    model.surface("Wing", xyz(xx, yy, d), c, Finish.INK)
    accent("Lash tip", [(128, 574, 0.12), (138, 568.6, 1.45), (146, 566.3, 0.09)], "352331", 4.2, True)
    accent("Outer lash", [(135, 574, 0.1), (144, 571, 1.92), (153, 569.6, 0.1)], "392035", 4.2, True)
    accent("Inner lash", [(42, 588.6, 0.09), (57, 581.4, 1.26), (72, 577.0, 0.14)], "834b60", 2, True)
    accent(
        "Lower lid outer",
        [(113.3, 627, 0.1), (110.3, 626.3, 1.0), (106, 626.4, 1.25), (98, 626.2, 0.06)],
        "61425e",
        0.43,
        True,
    )
    accent(
        "Lower lid inner",
        [(83, 625.1, 0.06), (74, 624.5, 0.91), (70, 623.6, 1.19), (66, 621, 0.06)],
        "6d4a67",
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
    return profile(
        [
            (132, 34),
            (161, 10),
            (220, 8),
            (245, -6),
            (274, -48),
            (310, -99),
            (353, -158),
        ],
        x,
    )[..., 0]


def ears(model: Sculpture):
    model.group = "Ears"
    start = len(model.parts)
    # A continuously folded shell from the underside across the helix into the concha.
    outline = [
        (133, 607),
        (170, 587),
        (211, 583),
        (272, 585),
        (320, 596),
        (352, 609),
        (323, 619),
        (290, 638),
        (252, 659),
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
            [0.16, -20.7],
            [0.08, -20.9],
            [0.002, -21],
        ]
    )
    scale, offset = rings.T[:, :, None]
    x = 211 + scale * (boundary[:, 0] - 211)
    y = 623 + scale * (boundary[:, 1] - 623)
    z = ear_plane(x) + offset * (1 - 0.67 * smooth(194, 280, x)) + 3 * bell(y, 596, 22)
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
        [(203, 647, 1, 0.5), (217, 634, -2, 6), (245, 622, -2, 5), (273, 611, -1, 3.8), (307, 607, 3, 0.2)],
        "ffdacf",
    )
    fold("Concha", [(169, 615, 2, 0.1), (187, 619, 0, 8), (187, 641, 1, 9), (179, 654, 4, 0.1)], "ffd8cd")
    model.reflect(start)
