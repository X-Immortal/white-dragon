"""Relaxed arms with turned wrists, tapered palms and individually posed fingers."""

import numpy as np
from numpy import cos, sin

from bodice import BODY, torso
from mesh import Finish, Sculpture, angles, bell, mix, profile, smooth, unit, xyz

# Height, lateral position, depth, transverse width and sagittal depth.
ARM = [
    (907, 229, 14, 49, 56),
    (938, 241, 16, 71, 80),
    (986, 249, 13, 82, 91),
    (1033, 261, 10, 82, 89),
    (1105, 285, 4, 78, 84),
    (1189, 320, -2, 75, 78),
    (1273, 360, -7, 69, 72),
    (1398, 420, -21, 59, 59),
    (1458, 446, -38, 54, 58),
    (1516, 478, -37, 57, 62),
    (1574, 511, -36, 61, 65),
    (1666, 565, -36, 56, 57),
    (1783, 628, -38, 44, 46),
    (1880, 682, -41, 35, 38),
    (1936, 716, -45, 35, 34),
    (1987, 748, -48, 36, 31),
]


def arm(a, y, margin=0):
    x, z, w, d = np.moveaxis(profile(ARM, y), -1, 0)
    tilt = profile([(894, 0), (1003, 0), (1150, 0.24), (1384, 0.425), (1570, 0.48), (1936, 0.55)], y)[
        ..., 0
    ]
    side = (w + margin) * sin(a)
    return xyz(x + side * cos(tilt), y - side * sin(tilt), z + (d + margin) * cos(a))


def hand(model: Sculpture):
    model.group = "Hands"
    origin = np.array([716, 1936, -45])
    along = unit(np.array([0.563, 0.824, 0.018]))
    across = unit(np.cross(along, [0.50, -0.34, 0.84]))
    facing = np.cross(across, along)
    basis = np.array([across, along, facing])
    vertices = []
    quads = []

    def bridge(a, b):
        quads.extend([a[i - 1], a[i], b[i], b[i - 1]] for i in range(len(a)))

    # Nine samples on each side of the palm form four adjoining knuckle arches.
    rings = []
    for i, (s, x, z, w, d) in enumerate(
        [
            (-16, 0, 0, 29, 29),
            (12, 0, -1, 33, 31),
            (35, -1, 0, 40, 29),
            (69, -3, 1, 46, 29),
            (103, -3, 3, 52, 26),
            (131, 0, 3, 55, 22),
            (156, 1, 0, 57, 17),
        ]
    ):
        row = []
        for j in range(20):
            u = np.clip((min(j, 20 - j) - 5) / 4, -1, 1)
            bend = smooth(91, 156, s)
            offset = -(11 * u * u + 7 * u) * bend
            rounding = 1 - (0.48 - 0.30 * bend) * abs(u) ** 4
            thickness = d * rounding + (j % 2 == 0) * 2 * bend
            if j == 0 or j == 10:
                thickness = 0
            row.append(
                [
                    x + w * u + (j == 10) * 6 - (j == 0) * 6,
                    s + offset,
                    z + thickness * (1 if j < 10 else -1),
                ]
            )
        ids = list(range(len(vertices), len(vertices) + len(row)))
        vertices.extend(row)
        if i:
            for j in range(20):
                if i in (3, 4) and j in (0, 1):
                    continue
                quads.append([rings[-1][j - 1], rings[-1][j], ids[j], ids[j - 1]])
        rings.append(ids)
    end = rings[-1]
    tips = [end[0]]
    for j in [3, 5, 7]:
        pt = np.mean([vertices[end[j]], vertices[end[20 - j]]], axis=0)
        pt[1] -= 1
        tips.append(len(vertices))
        vertices.append(pt)
    tips.append(end[10])

    def digit(base, rows, axis, *, thumb=False):
        points = np.array(rows)
        directions = unit(np.gradient(points[:, :3], axis=0))
        if thumb:
            directions[0] = unit(np.array([-1, 0.18, -0.1]))
            directions[1] = unit(np.array([-0.6, 1.0, -0.26]))
        a = angles(8)[0] - np.pi / 2
        last = base
        for index, ((x, y, z, r), t) in enumerate(zip(points[:-1], directions[:-1])):
            r *= (0.85, 0.95)[index] if index < 2 else 1
            n = unit(np.cross(axis, t))
            u = unit(np.cross(t, n))
            circle = [x, y, z] + (sin(a) * r * 1.07)[:, None] * u + (cos(a) * r * 1.11)[:, None] * n
            ring = list(range(len(vertices), len(vertices) + 8))
            vertices.extend(circle)
            bridge(last, ring)
            last = ring
        tip = len(vertices)
        vertices.append(points[-1, :3])
        for j in range(0, 8, 2):
            quads.append([last[j - 2], last[j - 1], last[j], tip])
        width = points[-3, 3]
        nail = points[-3, :3] + n * width * 0.95
        model.sphere(
            "Nail",
            origin + nail @ basis,
            (width * 0.64, width * 0.86, 1.59),
            "ffebf1",
            Finish.SILK,
            basis=np.array([u, t, n]) @ basis,
            n=14,
            m=7,
        )

    for i, rows in enumerate(
        [
            [
                (-43, 173, 1, 14),
                (-44, 205, 1, 13.5),
                (-46, 221, 0, 12.5),
                (-49, 246, -6, 11.4),
                (-50, 257, -12, 10.6),
                (-50, 274, -22, 9.1),
                (-50, 281, -25, 6.6),
                (-50, 286, -27, 0),
            ],
            [
                (-14, 178, 1, 14.8),
                (-14, 207, -1, 13.5),
                (-14, 226, -3, 13),
                (-15, 252, -10, 11.4),
                (-16, 267, -16, 10.6),
                (-17, 292, -31, 9.6),
                (-16, 299, -34, 7),
                (-15, 305, -37, 0),
            ],
            [
                (15, 174, 1, 14),
                (16, 205, -3, 12.6),
                (19, 222, -6, 12.4),
                (22, 246, -13, 10.6),
                (23, 262, -22, 10.2),
                (24, 279, -35, 8.9),
                (24, 285, -39, 6.6),
                (24, 290, -42, 0),
            ],
            [
                (44, 162, 1, 12.5),
                (50, 187, 0, 11.6),
                (55, 206, -2, 10.8),
                (61, 224, -6, 10),
                (65, 235, -10, 9),
                (70, 251, -16, 8),
                (71, 257, -18, 5.7),
                (72, 261, -20, 0),
            ],
        ]
    ):
        j = 2 * i + 1
        base = [tips[i], end[j], end[j + 1], end[j + 2], tips[i + 1], end[18 - j], end[19 - j], end[20 - j]]
        digit(base, rows, [1, 0, 0])
    thumb = [
        rings[2][19],
        rings[2][0],
        rings[2][1],
        rings[3][1],
        rings[4][1],
        rings[4][0],
        rings[4][19],
        rings[3][19],
    ]
    digit(
        thumb[1:] + thumb[:1],
        [
            (-69, 82, -5, 21),
            (-80, 108, -12, 18),
            (-83, 137, -17, 17),
            (-84, 161, -19, 16),
            (-83, 177, -21, 15),
            (-79, 198, -28, 13),
            (-76, 209, -31, 9),
            (-75, 214, -33, 0),
        ],
        [1, 0.56, 0],
        thumb=True,
    )

    def tone(points):
        u, s, d = ((points - origin) @ basis.T).T
        blush = 0.12 + 0.13 * bell(s, 150, 27) + 0.13 * bell(s, 221, 13) + 0.19 * smooth(234, 295, s)
        blush += 0.1 * smooth(12, -16, d) + 0.09 * smooth(-45, -61, u)
        return mix("ffede7", "e59799", blush)

    keep, faces = np.unique(quads, return_inverse=True)
    model.subdivide(
        "Hand", origin + np.array(vertices)[keep] @ basis, faces.reshape(-1, 4), tone, Finish.SKIN
    )


def shoulders(model: Sculpture):
    # A half ring of the neck opens under the halter to become a full arm ring.
    a = np.linspace(-np.pi / 2, 1.5 * np.pi, 81)[None, :]
    theta = 0.5 * (a + np.pi / 2)
    y = np.r_[
        np.linspace(645, 845, 28, endpoint=False),
        np.linspace(845, 1110, 74, endpoint=False),
        np.linspace(1110, 1971, 84),
    ][:, None]
    top = torso(theta, y)
    limb = arm(a, y)
    width = profile(BODY, y)[..., 0]
    outline = profile(
        [
            (875, 123),
            (890, 190),
            (902, 243),
            (916, 279),
            (934, 304),
            (959, 320),
            (994, 331),
            (1037, 344),
            (1091, 357),
        ],
        y,
    )[..., 0]
    outer = smooth(0.37, 1, sin(theta)) * smooth(880, 909, y)
    top[..., 0] += (outline - width) * outer
    blend = smooth(937, 1065, y)
    grid = top + (limb - top) * blend[..., None]
    grid[..., 2] -= 9 * bell(y, 988, 64) * smooth(0.01, 0.87, cos(a))
    neck = mix("fff0eb", "de999c", 0.16 + 0.35 * bell(y, 855, 55))
    shade = (
        0.135
        + 0.14 * bell(y, 1105, 54)
        + 0.22 * bell(y, 1446, 73)
        + 0.07 * bell(y, 1925, 43)
        + 0.13 * smooth(0.15, -1, cos(a))
    )
    c = mix(neck, mix("ffefe8", "e29b9e", shade), smooth(872, 962, y))
    c = mix(c, "fff9f6", 0.79 * bell(y, 961, 27) * bell(sin(a), 0.27, 0.185) * smooth(0.2, 0.7, cos(a)))
    skin = model.surface("Neck to wrist", grid, c, Finish.SKIN)
    skin.close_seam(np.flatnonzero(y[:, 0] >= 1065), a.size)


def arms(model: Sculpture):
    start = len(model.parts)
    model.group = "Arms"
    shoulders(model)
    hand(model)
    model.reflect(start)
