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
    (285, 0.025, -10.96, -11.04),
    (289, 40, 28, -68),
    (309, 91, 92, -133),
    (347, 140, 146, -182),
    (387, 166, 178, -207),
    (436, 179, 205, -224),
    (510, 181, 215, -216),
    (552, 181, 208, -201),
    (579, 179, 200, -184),
    (605, 175, 196, -164),
    (630, 165, 198, -148),
    (654, 153, 206, -122),
    (680, 141, 207, -95),
    (698, 133, 201, -71),
    (711, 125, 195.5, -52),
    (723, 113.2, 190.0, -32),
    (740, 90, 184.5, 2),
    (755, 64.4, 180, 39),
    (769, 39.5, 176, 96),
    (778, 22.5, 172.0, 127),
    (783, 11.7, 169, 144),
    (785.4, 4.8, 166.5, 154.5),
    (786, 0.025, 161.04, 160.96),
]


def relief(x, y):
    X = abs(x)
    cheek = 7 * bell(X, 95, 56) * bell(y, 682, 52)
    bridge_width = 27.5 + 22 * smooth(661, 694, y)
    nose = (
        bell(x, 0, bridge_width)
        * profile(
            [
                (540, 0),
                (605, 2),
                (622, 4.4),
                (637, 7.1),
                (646, 12.2),
                (655, 23.2),
                (662, 32.9),
                (665, 34.6),
                (670, 33.1),
                (679, 26.8),
                (691, 20.4),
                (702, 15.0),
                (715, 8.1),
                (730, 2.0),
                (755, 0),
            ],
            y,
        )[..., 0]
    )
    # Keep the lip line small, with a broader transition into the lower cheek.
    lips = (
        0.5
        * (bell(x, 0, 18) + bell(x, 0, 44))
        * profile(
            [
                (665, 0),
                (688, 0.4),
                (701, 5.0),
                (708, 9.3),
                (714, 13.5),
                (719, 12.8),
                (726, 10.9),
                (733, 12.4),
                (740, 9.6),
                (753, 3.7),
                (769, 0),
            ],
            y,
        )[..., 0]
    )
    return cheek + nose + lips


def contour(front, back, c, y):
    # The eye corners recede around the temples while the lower cheek stays full.
    plane = 0.025 * bell(y, 619, 180) + 0.24 * bell(y, 736, 50)
    temple = 0.10 * smooth(0.86, 0.18, c) * bell(y, 585, 89)
    shape = c * (1 + (plane + temple) * (1 - c * c) * smooth(-0.26, 0.24, c))
    return (front + back) * 0.5 + (front - back) * 0.5 * shape


def brow_depth(x):
    return 183 - 0.48 * (x - 47) - 0.0025 * (x - 47) ** 2


def surface_depth(x, y, c, front, back):
    z = contour(front, back, c, y)
    X = abs(x)
    # A broad iris plane blends into the bridge and the steeper turn at the temple.
    orbit = profile(
        [
            (12, 193),
            (35, 190),
            (50, 179),
            (65, 164.4),
            (80, 157.6),
            (100, 149.1),
            (124, 140.3),
            (136, 133.1),
            (146, 122),
            (155, 106.5),
            (168, 79),
        ],
        X,
    )[..., 0] - 0.08 * (y - 600)
    lid = eye_height(X, upper(X), np.sign(x)) - y
    orbit += (brow_depth(X) - orbit) * smooth(-0.5, 23 - 14 * smooth(80, 120, X), lid)
    blend = smooth(11, 49, X) * smooth(168, 153, X) * smooth(498, 554, y) * smooth(674, 629, y)
    return z + (orbit - z) * blend * smooth(0.04, 0.47, c) + relief(x, y) * smooth(0.04, 0.5, c)


def skin_depth(x, y):
    w, front, back = np.moveaxis(profile(SECTIONS, y), -1, 0)
    c = sqrt(np.maximum(0, 1 - (x / w) ** 2))
    return surface_depth(x, y, c, front, back)


def head(model: Sculpture):
    model.group = "Face"
    y = np.unique(
        np.r_[
            np.linspace(SECTIONS[0][0], 545, 46),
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
    z = surface_depth(x, y, c, front, back)
    X = abs(x)
    blush = bell(X, 106, 52) * bell(y, 645, 28)
    flush = bell(X, 92, 78) * bell(y, 644, 55)
    shadow = bell(X, 89, 66) * bell(y, eye_height(X, 582, np.sign(x)), 27)
    color = mix("fff4f0", "f4abb5", 0.23 * blush + 0.094 * flush + 0.06 * bell(x, 0, 24) * bell(y, 660, 15))
    lower_lid = bell(X, 88, 52) * bell(y, eye_height(X, 627, np.sign(x)), 7)
    color = mix(color, "df8e96", 0.36 * shadow + 0.21 * lower_lid)
    color = mix(color, "cf7784", 0.14 * bell(y, 716, 7.4) * bell(x, 0, 22))
    color = mix(color, "cf8190", 0.18 * smooth(0.68, 0.05, c) + 0.55 * smooth(525, 390, y))
    glint = ((x - 0.9 + 0.14 * (y - 652)) / 7.6) ** 2 + ((y - 652) / 8.4) ** 2
    color = mix(color, "ffffff", smooth(1.58, 0.53, glint))
    color = mix(color, "ae746f", 0.79 * bell(x, -0.8 + 0.21 * (y - 665), 1.55) * bell(y, 665, 2.6))
    model.surface("Head", xyz(x, y, z), color, Finish.SKIN, loop=True)

    def line(name, keys, shade):
        pts = [(x, y, skin_depth(x, y) + 0.12, r) for x, y, r in keys]
        model.stroke(name, pts, shade, steps=5)

    line(
        "Upper lip",
        [
            (-24.5, 719.7, 0.05),
            (-15.5, 719.8, 0.64),
            (-10.4, 719.8, 1.06),
            (-7.8, 719.5, 0.76),
            (-4.6, 719.1, 0.16),
            (0, 719, 0.09),
            (5.4, 719.1, 0.13),
            (8.5, 719.7, 0.74),
            (11.2, 720.0, 1.09),
            (15.5, 720.2, 0.66),
            (24.5, 720.2, 0.07),
        ],
        "9e5866",
    )
    line("Lower lip glint", [(-4, 724, 0.1), (0, 724, 0.65), (5, 724, 0.1)], "fffaf7")

    for side, name in [(1, "L"), (-1, "R")]:
        eye(model, side, name)
        eyelids(model, side, name)
    ears(model)


INNER_CORNER = 50
OUTER_CORNER = 155
# Stop just inside the corners to keep the end quads open.
EYE_SPAN = np.linspace(INNER_CORNER + 0.03, OUTER_CORNER - 0.03, 182)


def upper(x):
    # The lash follows the same arch as the opening, then lifts at the outer corner.
    return 578 + 0.00415 * (x - 114) ** 2 - 0.0096 * np.maximum(x - 137, 0) ** 2


def lower(x):
    return profile(
        [
            (INNER_CORNER, upper(INNER_CORNER)),
            (54, 608),
            (62, 618.8),
            (71, 625.1),
            (90, 627.9),
            (106, 627.9),
            (119, 625.5),
            (130, 621.7),
            (140, 613),
            (148, 602),
            (152, 593.2),
            (OUTER_CORNER, upper(OUTER_CORNER)),
        ],
        x,
    )[..., 0]


def eye_height(x, y, side):
    # The eye below the knot has a slightly higher outer corner.
    lift = 1.6 + 5.4 * smooth(36, 169, x)
    return y + 1.8 - side * lift


def lens(x, y, side):
    u = np.clip((x - INNER_CORNER) / (OUTER_CORNER - INNER_CORNER), 0, 1)
    top = upper(x)
    v = (y - top) / np.maximum(1, lower(x) - top)
    bulge = 1.1 + 2.8 * np.clip(4 * v * (1 - v), 0, 1)
    return skin_depth(side * x, eye_height(x, y, side)) + 0.66 + bulge * sin(pi * u) ** 0.98


def eye_color(x, y, side):
    # The lid tilts around the iris while the pupil stays upright.
    center = 94.6 + side * 0.4
    dx = x - center
    dy = eye_height(x, y, side) - eye_height(center, 599.4, side)
    lid_distance = y - upper(x)
    r = sqrt((dx / 33.8) ** 2 + ((dy + 1.75) / 36.4) ** 2)
    shadow_edge = y - (593.5 + 0.0024 * (x - 70) ** 2)
    white = mix(
        "fffaff", "bda8c3", 0.51 * smooth(2.1, -2.3, shadow_edge) + 0.22 * smooth(15, 1, lid_distance)
    )
    white = mix(white, "d88c9a", 0.54 * smooth(60, INNER_CORNER, x) + 0.24 * smooth(139, OUTER_CORNER, x))

    # Soft light below the pupil meets a darker rim under the upper lid.
    iris = mix("433061", "a08adb", smooth(-19, 11, dy))
    iris = mix(iris, "342040", 0.34 * smooth(8, 0, lid_distance))
    iris = mix(iris, "7370ca", 0.43 * bell(dy, -2, 10) * bell(abs(dx), 19, 9))
    arc = dy - 0.014 * (dx + 2) ** 2
    iris = mix(iris, "c9b6ec", 0.64 * smooth(-1.5, 1.1, arc))
    iris = mix(iris, "ecd6ff", 0.84 * bell(dx, -1, 19) * bell(dy, 21, 12))
    facet = abs(dx - 1.6 * side) - 0.52 * dy
    iris = mix(iris, "8072be", 0.24 * bell(facet, 3, 2.8) * bell(dy, 10, 7))
    iris = mix(iris, "e0cbff", 0.41 * bell(facet, 8, 2) * bell(dy, 14.5, 6))
    iris = mix(iris, "8065b2", 0.36 * smooth(0.74, 0.97, r))
    rim = mix("271937", "8c6896", smooth(0, 29, dy))
    iris = mix(iris, rim, smooth(0.916, 0.982, r))
    glow = ((dx - 0.9 * side) / 11.5) ** 2 + ((dy - 24) / 8.2) ** 2
    iris = mix(iris, "fff4ff", 0.40 * smooth(1.65, 0.44, glow))
    iris = mix(iris, "ebeaff", 0.51 * bell(r, 0.813, 0.037) * bell(dy, 12, 7))

    px = dx + 1.35
    pupil = sqrt((px / (4.97 - 1.03 * np.tanh(abs(dy) / 6))) ** 2 + (dy / 8.6) ** 2)
    iris = mix(iris, "533e7a", 0.41 * bell(pupil, 0, 1.45))
    core = mix("20112f", "4a3565", smooth(-7, 9, dy))
    iris = mix(iris, core, smooth(1.12, 0.87, pupil))
    iris = mix(iris, "b9a1db", 0.45 * bell(px, -0.62, 2.05) * bell(dy, 3.4, 3.1))
    color = mix(white, iris, smooth(1.02, 0.977, r))
    color = mix(color, "342239", 0.5 * smooth(3, 0, lid_distance))

    # Both eyes catch the same light, high on the viewer's right.
    for cx, cy, rx, ry, slope, alpha in [
        (side * 4.3 - 1.3, -10.1, 3.28, 3.75, 0.26 * side, 0.98),
        (side * 10.0 - 1.3, -8.0, 1.31, 1.20, 0, 0.54),
        (-side * 31.7, 8.6, 3.34, 1.85, -side * 0.22, 0.93),
    ]:
        q = ((dx - cx) / rx) ** 2 + ((dy - cy - slope * (dx - cx)) / ry) ** 2
        color = mix(color, "fffaff", alpha * (0.84 * smooth(1.32, 0.52, q) + 0.16 * bell(q, 0, 3.4)))
    return color


def eye(model: Sculpture, side: int, name: str):
    model.group = "Eyes"
    x = EYE_SPAN[None, :]
    v = samples(87)
    y = upper(x) * (1 - v) + lower(x) * v
    grid = xyz(side * x, eye_height(x, y, side), lens(x, y, side))
    model.surface(f"Iris and sclera · {name}", grid, eye_color(x, y, side), Finish.EYE, reverse=side < 0)


def eyelids(model: Sculpture, side: int, name: str):
    model.group = "Eyelids"

    def accent(label, keys, color, depth=0.95, follow=False):
        pts = []
        for X, Y, radius in keys:
            y = eye_height(X, Y, side)
            h = lens(X, Y, side) if follow else skin_depth(side * X, y)
            pts.append([side * X, y, h + depth, radius])
        model.stroke(f"{label} · {name}", pts, color, steps=4)

    crease = []
    for t in np.linspace(0, 1, 13):
        x = 43 + 99 * t
        y = 560.4 + 0.00485 * (x - 106) ** 2 + side * (136 - x) * 0.01
        crease.append((x, y, 0.08 + 1.14 * sin(pi * t)))
    accent("Double eyelid", crease, "b28189")

    # Share the rim vertices so the lash stays attached from oblique views.
    start, tip = INNER_CORNER - 2, 176 - 1.4 * side
    inner = np.linspace(start, INNER_CORNER - 0.4, 3)
    outer = np.linspace(OUTER_CORNER + 0.5, tip, 42)
    xx = np.r_[inner, EYE_SPAN, outer][None, :]
    t = samples(13)
    width = (14.4 - 0.00132 * (xx - 132) ** 2) * (1 - np.exp(-(xx - start) / 9))
    width *= 1 - (np.maximum(xx - 136, 0) / (tip - 136)) ** 2
    yy = upper(xx) - (width + 0.10) * (1 - t)
    corner = np.minimum(xx, OUTER_CORNER)
    tail = xx - corner
    rim = lens(corner, upper(corner), side)
    crest = brow_depth(corner) + 0.6
    d = rim + (crest - rim) * (1 - t)
    d -= (0.55 + 0.021 * tail) * tail
    d += smooth(0, 12, width) * (1.2 * sin(pi * t) + 0.7 * (1 - t))
    c = mix("271527", "67364c", 0.44 * bell(t, 0.4, 0.38))
    c = mix(c, "794858", 0.73 * smooth(138, 174, xx))
    c = mix(c, "18071b", 0.8 * smooth(0.60, 0.99, t))
    c = mix(c, "bfa6c9", 0.58 * bell(xx + t * 29, 99, 8) * bell(t, 0.31, 0.1))
    c = mix(c, "a77998", 0.52 * bell(xx + t * 22, 114, 6) * bell(t, 0.46, 0.15))
    c = mix(c, "926583", 0.37 * bell(xx - t * 17, 113, 10) * bell(t, 0.54, 0.18))
    model.surface(
        f"Upper lash · {name}", xyz(side * xx, eye_height(xx, yy, side), d), c, Finish.INK, reverse=side < 0
    )

    # Taper the outer wing along the lower rim.
    v = samples(48)
    x = OUTER_CORNER - 11.8 * v
    inside = x - 3.7 * (1 - v) ** 0.85
    width = 8.9 * (1 - v) ** 1.22 + 5.9 * (1 - v) ** 6
    u = samples(16).T
    xx = inside + (width + 0.09) * u
    yy = upper(xx) + (lower(x) - upper(x)) - 0.68 * (1 - v) ** 4
    d = lens(inside, yy, side) + 0.42 - (0.78 + 0.63 * v) * (xx - inside)
    c = mix("4e2b43", "8a5267", 0.67 * smooth(0, 0.56, u))
    c = mix(c, "22101f", 0.87 * smooth(0.46, 0, v))
    c = mix(c, "352234", 0.48 * smooth(0.72, 1, u))
    model.surface(
        f"Wing · {name}", xyz(side * xx, eye_height(xx, yy, side), d), c, Finish.INK, reverse=side < 0
    )
    accent(
        "Lash tip",
        [(122, 570.1, 0.12), (132, 565.7, 1.67), (138 + side, 560.1 - side, 0.09)],
        "352331",
        4.2,
        True,
    )
    accent(
        "Outer lash",
        [(136, 570, 0.1), (145.3, 569.9, 1.45), (154, 565.3 + 1.1 * side, 0.1)],
        "392035",
        4.2,
        True,
    )
    accent("Inner lash", [(47, 592.1, 0.09), (57, 585.5, 1.0), (68, 581.5, 0.1)], "764359", 0.85, True)
    accent(
        "Lower lid outer",
        [(117.9, 626.4, 0.08), (114, 626.7, 1.0), (111, 627.1, 1.21), (104, 627.9, 0.06)],
        "61425e",
        0.43,
        True,
    )
    accent(
        "Lower lid inner",
        [(83, 627.3, 0.06), (76, 626.3, 0.95), (72, 625.1, 1.15), (67, 622.9, 0.06)],
        "6d4a67",
        0.43,
        True,
    )
    accent(
        "Lower lash",
        [(123 + side, 625.6, 0.1), (124.2 + side, 627.2, 0.63), (125.8 + side, 629.1, 0.08)],
        "996776",
    )
    accent(
        "Outer lower lash",
        [(131, 621.5, 0.06), (132.7, 623.4, 0.7), (134.8, 625.1 + side * 0.6, 0.06)],
        "935b6c",
    )
    accent(
        "Brow",
        [
            (44, 518 - side * 1.2, 0.12),
            (56, 516 - side * 0.9, 2.0),
            (82, 512, 2.4),
            (110, 511 + side * 1.5, 1.55),
            (133, 515 + 2 * side, 0.78),
            (152, 521 + 3 * side, 0.16),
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


def ears(model: Sculpture):
    model.group = "Ears"
    # Each section runs over the helix, along the bowl and back under the lobe.
    rim = [
        (0, -3),
        (0.015, 2.8),
        (0.060, 6),
        (0.125, 6.3),
        (0.18, 3.9),
        (0.225, -0.6),
        (0.295, -5),
        (0.39, -8),
        (0.52, -9.5),
        (0.65, -8.7),
        (0.75, -6),
        (0.80, -2.4),
        (0.865, 2.3),
        (0.93, 3.8),
        (0.985, 0.5),
        (1, -4),
        (0.97, -10),
        (0.86, -15),
        (0.67, -21),
        (0.47, -23),
        (0.27, -21),
        (0.12, -16),
        (0.035, -10),
    ]
    count = len(rim)
    t = np.linspace(0, count, count * 3, endpoint=False)[None, :]
    v, offset = np.moveaxis(spline([rim[-1], *rim, *rim[:2]], (t + 1) / (count + 3)), -1, 0)

    # Breadth, upper edge, lower edge and depth of the swept-back ear.
    sections = [
        (137, 613, 640, 26),
        (166, 595, 662, 10),
        (193, 596, 667, -1),
        (225, 591, 664, -18),
        (249, 585, 660, -46),
        (276, 583.5, 648, -86),
        (307, 585, 632, -122),
        (337, 593.5, 617, -148),
        (351, 598, 609, -161),
        (355, 600, 605, -165),
        (356, 602.5, 602.7, -166),
    ]
    x = np.unique(np.r_[np.linspace(137, 356, 112), [s[0] for s in sections]])[:, None]
    top, bottom, depth = np.moveaxis(profile(sections, x), -1, 0)
    height = bottom - top
    y = top + v * height
    inside = smooth(2, 5, t) * smooth(14, 11, t)
    arch = 0.56 - 0.19 * np.tanh((x - 279) / 14)
    ridge = bell(x, 282, 27) * bell(v, arch, 0.127)
    fold = bell(x, 268, 14) * bell(v, 0.37 + 0.015 * (x - 267), 0.086)
    hollow = bell(x, 247, 29) * bell(v, 0.55, 0.23)
    # Tuck the upper root behind the temple curl.
    depth = depth - 12.5 * bell(x, 222, 43) * smooth(0.48, 0.08, v)
    z = depth + (offset + inside * (6.7 * ridge + 3.6 * fold - 2.7 * hollow)) * height / 74

    paint = mix("f3b9ae", "fff1e6", smooth(-13, 5, offset))
    paint = mix(paint, "ce7c7b", inside * (0.26 + 0.52 * bell(v, 0.34, 0.16)))
    paint = mix(paint, "ac5a67", 0.5 * hollow * inside)
    paint = mix(paint, "ffdfcd", (0.76 * ridge + 0.48 * fold) * inside)
    paint = mix(paint, "fbbdab", 0.44 * bell(v, 0.77, 0.16))
    edge = 0.22 + 0.15 * smooth(302, 352, x) + 0.14 * smooth(272, 227, x)
    paint = mix(paint, "ad5966", 0.68 * bell(v, edge, 0.035) * inside)
    paint = mix(paint, "fff3ea", smooth(edge, edge - 0.05, v) * smooth(0, 2, t) * smooth(9, 5, t))

    for side, name in [(1, "L"), (-1, "R")]:
        lift = side * (9.3 + 7.9 * smooth(200, 356, x))
        model.surface(
            f"Auricle · {name}", xyz(side * x, y - lift, z), paint, Finish.SKIN, loop=True, reverse=side > 0
        )
