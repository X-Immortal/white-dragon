"""Paint the silver fringe along each lock, before it is bound to the head."""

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
    color = mix(color, "bfb0d3", mask * shadow)
    color = mix(color, "372536", 0.98 * mask * smooth(3.3, 0.8, abs(d)))
    drop = y - 301
    roots = smooth(300, 311, y) * smooth(405, 355, y) * smooth(152, 189, z)
    for start, slope in [(2, 0.29), (-7, -0.54), (8, 0.58)]:
        delta = x - start - slope * drop * (1 - 0.0033 * drop)
        color = mix(color, "4c384b", 0.92 * roots * smooth(2.3, 0.3, abs(delta)))
    sweep = y - (253 + 0.0056 * (u - 49) ** 2 + 8 * bell(u, 7, 15))
    taper = smooth(7, 43, u) * smooth(172, 116, u) * smooth(51, 110, z)
    return mix(color, "aa99c5", 0.31 * taper * smooth(2, -4, sweep) * smooth(-22, -6, sweep))


def lock(model, name, points, **options):
    part, grid = hair.lock(model, name, points, comb_side=-1, **options)
    x, y, z = np.moveaxis(grid, -1, 0)
    side = np.sign(x.mean())
    a = angles(grid.shape[1])
    s, c = np.sin(a) * side, np.cos(a)
    lines = grid.mean(axis=1)
    length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(lines, axis=0), axis=1))]
    t = length[:, None] / length[-1]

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
    color = mix("fcf4fc", "a693bb", np.minimum(1, shade))
    color = mix(color, part.colors.reshape(grid.shape), 0.13)
    color = mix(color, "fffaff", smooth(385, 285, y) * 0.72)
    if model.group == "Fringe":
        color = parting(color, x, y, z)
    elif model.group == "Parting":
        color = mix(color, "ae9bc6", 0.63 * smooth(0.18, 0.38, s) * smooth(0.87, 0.63, t))
        color = mix(color, "291c30", smooth(0.933, 0.99, t) + smooth(0.061, 0, t))
    part.colors[:] = color.reshape(-1, 3)

    # Draw on a meridian of the lock so the line follows the same bend and
    # skin weights when the bangs sway or the head turns into profile.
    if name == "Temple sweep":
        i = round(-grid.shape[1] * 0.097 * side)
        fade = smooth(0, 0.17, t[:, 0]) * smooth(0.56, 0.36, t[:, 0])
    elif name in {"Centre fringe", "Sickle", "Crossing wisp", "Temple arch", "Cheek frame", "Long side curl"}:
        i = round(grid.shape[1] * (0.16 if name == "Crossing wisp" else 0.20) * side)
        fade = smooth(293, 353, y[:, i]) * smooth(1, 0.85, t[:, 0])
    else:
        return
    width = (0.98 + 0.33 * bell(y[:, i], 504, 125)) * fade
    path = np.column_stack((grid[:, i], width))[width > 0.025]
    model.stroke("Hairline", path, "46303f", Finish.INK, n=6, steps=1)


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
            (210, 392, 14 if pinned else 130, 10, 6, 46),
            (247, 457, -79 if pinned else 114, 12, 7, 48),
            (293, 568 if pinned else 518, -185 if pinned else 103, 10, 6, 39),
            (348, 632 if pinned else 551, -232 if pinned else 89, 7, 4, 37),
            (390, 659 if pinned else 561, -245 if pinned else 72, 6, 3, 31),
            (421, 660 if pinned else 553, -244 if pinned else 66, 3, 2, 28),
            (439, 651 if pinned else 540, -241 if pinned else 60, 0.08, 0.08, 26),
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
    wave(
        "Wind curl",
        [
            (195, 417, -104, 0.1, 0.1, 74),
            (233, 543, -157, 22, 13, 71),
            (253, 641, -185, 23, 14, 64),
            (296, 714 - 21 * side, -151, 24, 12, 58),
            (366, 764 - 21 * side, -97, 19, 10, 55),
            (432, 778 - 21 * side, -59, 12, 6, 43),
            (480, 768 - 21 * side, -41, 7, 3, 39),
            (507, 749 - 21 * side, -35, 0.1, 0.1, 37),
        ],
    )
