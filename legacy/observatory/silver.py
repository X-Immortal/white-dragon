"""Shape and paint the silver locks of the observatory portrait."""

import numpy as np

import hair
from mesh import Finish, angles, bell, mix, profile, smooth


def parting(color, x, y, z):
    u = abs(x)
    crest, depth = np.moveaxis(
        profile(
            [
                (7, 301, 0),
                (15, 289, 11),
                (28, 283, 19),
                (45, 289, 17),
                (64, 306, 13),
                (85, 334, 6),
                (108, 376, 0),
            ],
            u,
        ),
        -1,
        0,
    )
    mask = smooth(124, 167, z) * smooth(6, 12, u) * smooth(110, 85, u)
    d = y - crest
    shadow = smooth(-2, 2, d) * smooth(depth + 2.8, depth - 2.8, d)
    color = mix(color, "cbbde2", mask * shadow)
    color = mix(color, "a186b7", 0.67 * mask * smooth(2.9, 0.8, abs(d)))
    drop = y - 301
    roots = smooth(300, 311, y) * smooth(405, 355, y) * smooth(152, 189, z)
    for start, slope in [(2, 0.29), (-7, -0.54), (8, 0.58)]:
        delta = x - start - slope * drop * (1 - 0.0033 * drop)
        color = mix(color, "9f87b6", 0.7 * roots * smooth(2.3, 0.3, abs(delta)))
    sweep = y - (253 + 0.0056 * (u - 49) ** 2 + 8 * bell(u, 7, 15))
    taper = smooth(7, 43, u) * smooth(172, 116, u) * smooth(51, 110, z)
    return mix(color, "aa99c5", 0.31 * taper * smooth(2, -4, sweep) * smooth(-22, -6, sweep))


def glints(grid):
    """A broad crescent of sky splits along the crown's parting."""
    x, y, z = np.moveaxis(grid, -1, 0)
    a = angles(grid.shape[1])
    phase = 0.014 * x.mean() + 0.004 * z.mean()
    h = y - 412 + 0.16 * abs(x) + 9 * np.sin(phase)
    # The outer edge turns down along the lock. Break the reflection once,
    # leaving the adjoining strip narrower than the central lobe.
    s = np.sign(x.mean()) * np.sin(a) - 0.0016 * h + 0.15 * np.cos(phase)
    top = -6 - 39 * (s + 0.1) ** 2 + 6 * np.sin(phase + 3 * s)
    length = 0.83 + 0.21 * np.cos(phase)
    bottom = -33 + 66 * bell(s, -0.16, 0.45) + 53 * bell(s, 0.5, 0.155)
    bottom -= 33 * bell(s, 0.255, 0.085)
    light = smooth(top - 3, top + 3, h) * smooth(length * bottom + 4, length * bottom - 4, h)
    return light * smooth(0.49, 0.83, np.cos(a))


def shade_nape(points):
    # The underside catches narrow ribbons of reflected light between
    # the shoulders and the folds of the gown.
    x, y, z = points.T
    bend = 27 * np.sin((y - 622) / 146)
    wave = abs(x) + bend - 0.33 * z
    phase = 0.037 * wave + 0.32 * np.sin(0.029 * wave)
    tip = 0.51 + 0.36 * np.sin(0.009 * y + 0.02 * x)
    shadow = 0.32 + 0.47 * smooth(-0.43, 0.63, np.cos(phase))
    shade = mix("bfaed8", "9078a8", shadow)
    line = smooth(tip, tip + 0.27, np.cos(phase + 2.57))
    return mix(shade, "e9def4", 0.39 * line)


def taper(grid):
    # A constant outline on an inverted hull leaves blunt caps at fine tips.
    radius = 0.5 * np.linalg.norm(np.ptp(grid, axis=1), axis=1)
    return np.repeat(0.1 + 0.9 * smooth(0, 9, radius), grid.shape[1])[:, None]


def lock_coordinates(grid):
    centers = grid.mean(axis=1)
    length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(centers, axis=0), axis=1))]
    a = angles(grid.shape[1])
    side = 1 if centers[:, 0].mean() > 0 else -1
    return length[:, None] / length[-1], side * np.sin(a), np.cos(a)


def back_locks(grid):
    """Layer pearl-white planes over the violet half-tone inside each wave."""
    x, y, z = np.moveaxis(grid, -1, 0)
    t, s, c = lock_coordinates(grid)
    phase = 0.012 * x.mean() + 0.007 * z.mean()
    curl = smooth(677, 1660, y)
    turn = 0.24 * np.sin(8 * t + phase)
    u = (s + turn) / (1 + s * turn)

    # Split the inner edge into two tapered wedges. Leave a broad area of
    # uninterrupted white on the crown, opening the wedges below the wings.
    fold = bell(t, 0.66 + 0.17 * np.sin(phase), 0.19)
    width = 0.14 + 0.21 * curl + 0.25 * fold
    edge = 0.96 - width + 0.11 * np.sin(12 * t + phase)
    shade = 0.53 * smooth(edge - 0.042, edge + 0.054, u)
    shard = 0.13 * fold
    shade += 0.56 * fold * smooth(shard + 0.045, shard - 0.03, abs(u - edge + 0.23))
    low = 0.79 - 0.23 * curl + 0.18 * np.cos(8 * t - phase)
    shade += 0.47 * smooth(low, low + 0.11, -u)
    shade += 0.57 * smooth(0.19, -0.47, c) + 0.16 * curl

    # A second, slender strand peels off at the bend. The reflected edge
    # follows the same curve even as the section twists into profile.
    arc = u + 0.32 - 0.21 * np.cos(7 * t + phase)
    split = bell(t, 0.46 - 0.17 * np.sin(phase), 0.17)
    shade += 0.47 * split * smooth(0.14 * split + 0.04, 0.018, abs(arc))
    shade *= 0.56 + 0.44 * smooth(425, 920, y)
    shade += 0.14 * smooth(0.86, 0.985, t) * curl
    color = mix("fffcff", "ac96cb", np.minimum(1, shade))
    gleam = bell(arc, -0.16, 0.069) * split + bell(u, edge + 0.115, 0.078) * fold
    gleam += 0.83 * bell(u, -0.26, 0.18) * bell(y, 1510 + 182 * np.cos(phase), 214)
    color = mix(color, "ffffff", np.minimum(1, gleam) * smooth(-0.26, 0.31, c))

    amount = smooth(-70, -260, z)
    amount = np.maximum(amount, 0.96 * smooth(0.18, -0.46, c) * smooth(150, 235, abs(x)))
    amount *= smooth(176, 363, y)
    overlap = amount * (0.28 + 0.72 * smooth(468, 204, abs(x)))
    overlap *= 1 - 0.85 * smooth(0.77, 0.97, c)
    return color, amount * 0.97, 1 - (0.76 - 0.25 * curl) * overlap


def silk_planes(grid):
    """Paint the ridge, split shadow and reflection in the lock's own frame."""
    x, y, z = grid.mean(axis=1).T[:, :, None]
    t, s, c = lock_coordinates(grid)
    # The shadow is widest where a broad lock folds back in on itself.
    phase = 0.008 * x + 0.004 * z
    turn = 0.26 * np.sin(8 * t + phase)
    ridge = (s - turn) / (1 - s * turn)
    fold = bell(t, 0.75, 0.22)
    edge = 0.73 + 0.14 * np.sin(11 * t + phase) - 0.39 * fold
    shade = 0.62 * smooth(edge - 0.08, edge + 0.08, ridge)
    shade += 0.39 * smooth(0.84 - 0.32 * fold, 0.97 - 0.32 * fold, -ridge)
    split = 0.15 * bell(t, 0.75, 0.13)
    shade += 0.55 * smooth(split + 0.04, split - 0.07, abs(ridge - edge + 0.28)) * fold
    shade += 0.50 * smooth(0.28, -0.41, c)
    shade += 0.14 * smooth(1241, 2050, y) + 0.18 * bell(t, 1, 0.17)
    shade += 0.17 * bell(y, 651, 156)
    turnback = ridge + 0.39 + 0.17 * np.cos(7 * t + phase)
    feather = bell(t, 0.53 + 0.15 * np.sin(phase), 0.16)
    shade += 0.32 * feather * smooth(0.07 + 0.1 * feather, 0.02, abs(turnback))
    color = mix("fefbff", "b099c9", np.minimum(1, shade))
    # Separate the long glints from the pointed reflection on the crown.
    light = 0.84 * bell(ridge, -0.29, 0.18) * bell(y, 854 + 100 * np.cos(phase), 135)
    light += 0.72 * bell(ridge, edge - 0.17, 0.085) * fold
    light += 0.91 * bell(turnback, -0.17, 0.08) * feather
    light += 0.62 * bell(ridge, 0.16, 0.26) * bell(y, 1463 - 140 * np.sin(phase), 175)
    return mix(color, "ffffff", np.minimum(1, light) * smooth(0, 0.74, c))


def lock(model, name, points, **options):
    part, grid = hair.lock(model, name, points, comb_side=-1, **options)
    x, y, z = np.moveaxis(grid, -1, 0)
    side = np.sign(x.mean())
    t, s, c = lock_coordinates(grid)

    # Let the white planes spill across the round surface. A narrow secondary
    # wedge breaks away from the shadow as the lock turns in towards the face.
    edge = 0.68 + 0.22 * np.sin(7 * t + side) - 0.36 * bell(t, 0.79, 0.15)
    shadow = smooth(edge - 0.06, edge + 0.06, s)
    split = 0.13 * bell(t, 0.74, 0.16)
    wedge = smooth(split + 0.08, split - 0.02, abs(s - edge + 0.27))
    shade = 0.46 * shadow + 0.38 * wedge * bell(t, 0.73, 0.22)
    shade += 0.68 * smooth(0.78 - 0.12 * np.cos(12 * t), 0.88 - 0.12 * np.cos(12 * t), -s)
    shade += 0.76 * smooth(0.33, -0.28, c) + 0.18 * bell(t, 0.04, 0.12)
    if name in {"Long side curl", "Shoulder curl"}:
        shade += 0.46 * smooth(412, 605, y) * smooth(803, 679, y)
    if name == "Centre underlock":
        shade += 0.42
    color = mix("fdf9ff", "b09ac9", np.minimum(1, shade))
    color = mix(color, part.colors.reshape(grid.shape), 0.13)
    color = mix(color, "fffaff", smooth(385, 285, y) * 0.72)
    if name in {"Shoulder curl", "Long side curl", "Temple fall"}:
        color = mix(color, silk_planes(grid), smooth(455, 712, y) * 0.82)
    if name in {"Shoulder curl", "Long side curl", "Shoulder fibre"}:
        # A narrow warm reflection on the locks facing the cheek.
        cheek = bell(y, 676, 118) * smooth(0.14, -0.67, s) * smooth(0.1, 0.69, c)
        color = mix(color, "fce1e4", 0.37 * cheek)
    if model.group == "Fringe":
        lit = smooth(225, 385, y) * smooth(606, 478, y) * smooth(-0.3, 0.8, c)
        # Keep the face of the lock pale. Collect the lavender inside the
        # overlapping edges, where it continues down to the tip.
        plane = smooth(0.12, 0.77, c) * smooth(674, 513, y)
        color = mix(color, "fffaff", plane * (0.71 - 0.44 * shadow))
        shoulder = bell(y, 406 - 0.16 * abs(x), 83)
        color = mix(color, "f1e7f9", lit * shoulder * 0.46)
        cut = s + 0.26 + 0.15 * np.cos(7 * t + side)
        length = bell(t, 0.73, 0.14)
        line = smooth(0.11 * length + 0.04, 0.025, abs(cut)) * length * smooth(0.24, 0.77, c)
        color = mix(color, "bfabd1", 0.36 * line)
        color = mix(color, "ffffff", 0.48 * bell(cut, 0.17, 0.066) * length)
        color = parting(color, x, y, z)
    elif model.group == "Parting":
        color = mix(color, "c1afd6", 0.55 * smooth(0.18, 0.38, s) * smooth(0.87, 0.63, t))
        color = mix(color, "685378", smooth(0.962, 0.997, t) + smooth(0.057, 0, t))
    part.colors[:] = color.reshape(-1, 3)

    # Draw on a meridian of the lock so the line follows the same bend and
    # skin weights when the bangs sway or the head turns into profile.
    if name == "Temple sweep":
        i = round(-grid.shape[1] * 0.097 * side)
        fade = smooth(0, 0.17, t[:, 0]) * smooth(0.56, 0.36, t[:, 0])
    elif name in {"Shoulder curl", "Temple fall"}:
        i = round(-grid.shape[1] * 0.17 * side)
        fade = smooth(571, 776, y[:, i]) * smooth(0.99, 0.87, t[:, 0])
    elif name in {
        "Centre fringe",
        "Sickle",
        "Crossing wisp",
        "Temple arch",
        "Cheek frame",
        "Long side curl",
    }:
        i = round(grid.shape[1] * (0.16 if name == "Crossing wisp" else 0.20) * side)
        fade = smooth(293, 353, y[:, i]) * smooth(1, 0.85, t[:, 0])
    else:
        return
    width = (0.73 + 0.29 * bell(y[:, i], 504, 125)) * fade
    path = np.column_stack((grid[:, i], width))[width > 0.025]
    model.stroke("Hairline", path, "816994", Finish.INK, n=6, steps=1)


def mantle(model):
    def wave(name, knots, thin=False):
        hair.lock(model, name, knots, steps=8, outer=True, thin=thin, tone=1)

    # Two fine ridges follow the crown into the crossing above the wings.
    wave(
        "Crown fibre",
        [
            (-12, 227, -62, 0.08, 0.08, 181),
            (-37, 263, -196, 10, 4, 187),
            (-52, 363, -283, 15, 7, 193),
            (-49, 508, -327, 17, 7, 191),
            (-37, 645, -335, 16, 7, 182),
            (-15, 762, -344, 12, 5, 177),
            (13, 853, -356, 7, 3, 173),
            (22, 914, -373, 2, 1, 171),
            (18, 973, -393, 0.1, 0.1, 172),
        ],
        thin=True,
    )
    wave(
        "Nape fibre",
        [
            (108, 302, -210, 0.08, 0.08, 157),
            (123, 414, -286, 9, 4, 164),
            (124, 545, -332, 14, 7, 165),
            (112, 692, -349, 18, 8, 162),
            (90, 828, -372, 16, 8, 166),
            (58, 955, -406, 12, 6, 173),
            (23, 1064, -430, 8, 4, 172),
            (-21, 1150, -473, 3, 2, 175),
            (-45, 1203, -498, 0.08, 0.08, 179),
        ],
        thin=True,
    )
    # One continuous lock bridges the change in depth over each wing.
    # The clasp side needs more room where the near wing folds in.
    for side in (-1, 1):
        fold = 93 if side < 0 else 0
        path = [
            (132, 314, -169, 0.05, 0.05, 143),
            (167, 428, -240, 22, 12, 139),
            (189, 567, -277, 32, 16, 142),
            (199, 696, -311, 38, 19, 148),
            (202, 782, -354, 40, 18, 154),
            (192, 884, -403 - 0.52 * fold, 46, 22, 161),
            (175, 1008, -441 - fold, 52, 24, 166),
            (163, 1150, -458 - fold, 55, 26, 171),
            (182, 1286, -490 - 0.69 * fold, 48, 23, 177),
            (225, 1409, -525 - 0.31 * fold, 37, 17, 178),
            (265, 1502, -532, 26, 12, 172),
            (276, 1572, -522, 18, 9, 164),
            (256, 1635 + side * 32, -511, 8, 4, 160),
            (215, 1686 + side * 51, -502, 0.08, 0.08, 155),
        ]
        wave("Shoulder cascade", [(side * x, y, z, w, d, side * a) for x, y, z, w, d, a in path])
    # The centre lock doubles back over the root of the tail.
    wave(
        "Tail cascade",
        [
            (1, 1279, -453, 0.08, 0.08, 184),
            (45, 1447, -503, 33, 18, 169),
            (31, 1565, -538, 43, 21, 164),
            (-16, 1679, -567, 40, 24, 177),
            (-28, 1772, -594, 34, 20, 191),
            (11, 1860, -620, 33, 18, 186),
            (76, 1941, -644, 25, 13, 176),
            (90, 2009, -645, 17, 9, 169),
            (66, 2069, -638, 9, 5, 160),
            (8, 2125, -605, 0.08, 0.08, 164),
        ],
    )
    wave(
        "Split end",
        [
            (-144, 1582, -468, 1, 1, 203),
            (-210, 1714, -507, 26, 13, 186),
            (-197, 1832, -535, 30, 17, 182),
            (-153, 1924, -581, 25, 12, 171),
            (-139, 1998, -601, 21, 11, 167),
            (-173, 2068, -604, 14, 6, 169),
            (-223, 2101, -591, 8, 4, 183),
            (-290, 2102, -549, 0.1, 0.1, 203),
        ],
    )
    wave(
        "Trailing tip",
        [
            (208, 1588, -464, 0.05, 0.05, 173),
            (245, 1701, -497, 23, 11, 161),
            (202, 1801, -536, 28, 14, 172),
            (170, 1896, -558, 23, 13, 190),
            (201, 1968, -578, 19, 10, 184),
            (275, 2014, -549, 12, 7, 184),
            (343, 2012, -508, 6, 4, 192),
            (386, 1978, -452, 0.1, 0.1, 188),
        ],
    )
    wave(
        "Loose fibre",
        [
            (104, 1498, -551, 0.05, 0.05, 175),
            (130, 1616, -572, 10, 5, 166),
            (108, 1720, -585, 9, 4, 172),
            (66, 1811, -603, 7, 4, 187),
            (76, 1903, -646, 6, 3, 189),
            (145, 1993, -634, 4, 2, 185),
            (218, 2029, -594, 0.1, 0.1, 167),
        ],
        thin=True,
    )


def nape_locks(model, side):
    # Keep the interior in violet half-tone. Each tip separates from
    # the neighbouring locks as the silhouette turns into profile.
    def curl(name, knots, shade):
        path = [(side * x, y, z, w, d, side * turn) for x, y, z, w, d, turn in knots]
        part, grid = hair.lock(model, name, path, steps=7, tone=1, shine=0.18, outer=True)
        pigment = silk_planes(grid)
        a = angles(grid.shape[1])
        tint = shade * (0.32 + 0.68 * smooth(-0.37, 0.39, np.cos(a)))
        pigment = mix(pigment, "785e9d", tint)
        part.colors[:] = pigment.reshape(-1, 3)

    curl(
        "Nape lock",
        [
            (145, 506, -87, 7, 4, 52),
            (175, 635, -146, 58, 29, 62),
            (156, 758, -182, 69, 32, 43),
            (107, 840, -244, 65, 24, 38),
            (90, 954, -295, 59, 26, 39),
            (106, 1088, -321, 48, 20, 39),
            (143, 1240, -350, 37, 16, 42),
            (138, 1362, -340, 24, 13, 46),
            (97, 1430, -336, 12, 6, 53),
            (42, 1457, -337, 0.08, 0.08, 63),
        ],
        0.48,
    )
    curl(
        "Falling curl",
        [
            (148, 480, -117, 0.1, 0.1, 65),
            (213, 642, -185, 47, 24, 62),
            (193, 792, -240, 65, 28, 53),
            (136, 914, -292, 58, 25, 45),
            (146, 1055, -313, 57, 25, 43),
            (172, 1218, -356, 67, 23, 46),
            (167, 1382, -343, 62, 24, 46),
            (139, 1533, -284, 58, 22, 39),
            (165, 1654, -254, 49, 19, 37),
            (220, 1771, -380, 39, 16, 38),
            (244, 1863, -403, 22, 9, 49),
            (222, 1918, -423, 6, 4, 51),
            (196, 1933, -439, 0.04, 0.04, 53),
        ],
        0.32,
    )
    # One bright ribbon stays visible in profile, between the ear and
    # the wing. Let it turn over the darker lock just above the waist.
    curl(
        "Side veil",
        [
            (153, 375, -97, 0.1, 0.1, 75),
            (187, 519, -164, 42, 18, 74),
            (206, 655, -201, 48, 23, 68),
            (188, 751, -237, 57, 23, 64),
            (151, 874, -286, 55, 24, 56),
            (143, 1029, -345, 54, 23, 44),
            (187, 1196, -382, 57, 27, 45),
            (204, 1327, -382, 54, 22, 56),
            (206, 1444, -352, 47, 21, 65),
            (190, 1557, -341, 42, 17, 77),
            (181, 1641, -358, 36, 15, 72),
            (193, 1732, -423, 31, 14, 63),
            (227, 1803, -492, 21, 11, 54),
            (240, 1874, -532, 11, 6, 47),
            (226, 1929, -547, 0.05, 0.05, 39),
        ],
        0.14,
    )
    curl(
        "Inner wave",
        [
            (82, 764, -195, 0.1, 0.1, 41),
            (55, 892, -217, 48, 22, 33),
            (62, 990, -245, 63, 22, 37),
            (88, 1124, -268, 69, 30, 40),
            (104, 1284, -288, 68, 26, 41),
            (98, 1411, -278, 63, 25, 31),
            (102, 1539, -234, 56, 23, 37),
            (116, 1649, -246, 47, 17, 34),
            (151, 1752, -336, 41, 18, 49),
            (144, 1863, -398, 37, 15, 44),
            (118, 1982, -429, 20, 9, 29),
            (62, 2057, -446, 5, 3, 16),
            (16, 2068, -453, 0.06, 0.06, 12),
        ],
        0.43,
    )
    curl(
        "Turned end",
        [
            (12, 1194, -257, 0.1, 0.1, 20),
            (11, 1293, -239, 47, 23, 27),
            (44, 1417, -207, 46, 23, 32),
            (78, 1540, -167, 37, 20, 41),
            (86, 1651, -194, 32, 18, 56),
            (75, 1749, -251, 29, 14, 61),
            (65, 1822, -323, 23, 9, 69),
            (57, 1841, -399, 10, 5, 74),
            (51, 1808, -460, 0.08, 0.08, 74),
        ],
        0.32,
    )


def ear_locks(model, side):
    # The free strand passes in front of the ear. Its counterpart slips
    # behind the pearl knot before sweeping over the tip of the other ear.
    pinned = side < 0

    def wave(name, keys):
        path = [(x * side, y, z, w, d, a * side) for x, y, z, w, d, a in keys]
        part, grid = hair.lock(model, name, path, thin=True, steps=12, comb_side=-1)
        if name != "Loose loop":
            tip = smooth(0.925, 1, np.linspace(0, 1, len(grid)))
            part.colors[:] = mix(part.colors, "27152c", tip.repeat(grid.shape[1]))

    wave(
        "Arc",
        [
            (161, 324, 47 if pinned else 152, 1, 1, 40),
            (210, 392, 14 if pinned else 130, 9, 5, 46),
            (247, 457, -79 if pinned else 114, 12, 7, 48),
            (294, 573 if pinned else 514, -185 if pinned else 103, 10, 5, 39),
            (345, 624 if pinned else 559, -232 if pinned else 95, 8, 5, 37),
            (384, 645 if pinned else 583, -242 if pinned else 79, 5, 3, 31),
            (415, 650 if pinned else 583, -240 if pinned else 66, 2.6, 1.8, 28),
            (436, 645 if pinned else 574, -236 if pinned else 60, 0.08, 0.08, 26),
        ],
    )
    wave(
        "Loose loop",
        [
            (177, 395, -67 if pinned else 118, 0.1, 0.1, 64),
            (250, 448, -98 if pinned else 104, 7, 4, 69),
            (298, 515, -195 if pinned else 77, 6, 4, 73),
            (332, 597, -252 if pinned else 37, 7, 4, 84),
            (322, 662, -269 if pinned else 17, 7, 4, 91),
            (286, 707, -246 if pinned else -5, 4, 3, 105),
            (218, 738, -199 if pinned else -51, 0.1, 0.1, 117),
        ],
    )
    # The knot lifts one end into a hook. The opposite tip lies flatter
    # and follows the long lock over the bare shoulder.
    if pinned:
        curl = [
            (161, 401, -102, 0.1, 0.1, 65),
            (216, 509, -145, 16, 9, 57),
            (256, 598, -182, 26, 14, 51),
            (292, 683, -154, 26, 13, 55),
            (336, 742, -118, 22, 10, 51),
            (377, 777, -98, 14, 7, 50),
            (413, 786, -86, 7, 4, 55),
            (443, 777, -83, 3.7, 2.5, 61),
            (460, 756, -88, 0.1, 0.1, 64),
        ]
    else:
        curl = [
            (158, 423, -112, 0.1, 0.1, 62),
            (210, 524, -144, 18, 10, 62),
            (253, 605, -171, 24, 12, 66),
            (292, 680, -137, 27, 12, 65),
            (333, 738, -81, 20, 9, 61),
            (380, 773, -42, 12, 5, 53),
            (417, 785, -22, 4.5, 2.8, 50),
            (451, 780, -12, 0.1, 0.1, 41),
        ]
    wave("Wind curl", curl)
