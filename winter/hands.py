"""Continuous hand sculpture for the close shots of First Snow.

The local axes run from thumb to little finger, wrist to fingertip, and
back to palm. The mesh and the armature share the same joint centres.
"""

import bpy
import look
import numpy as np
from binding import DIGITS, HAND, WRIST
from studio import metric

from export import linear
from mesh import Finish, Sculpture, bell, mix, smooth, unit

# Width, depth and offset on the way from the bracelet to the finger webs.
PALM = [
    # length, centre, half width, back, front
    (-23, 0, 28, -26, 26),
    (-6, 0, 30, -30, 30),
    (9, 0, 31, -30, 29),
    (29, 1, 37, -27, 27),
    (50, 1, 46, -28, 26),
    (77, 0, 50, -27, 24),
    (100, -1, 52, -25, 21),
    (119, 0, 55, -24, 22),
    (138, 0, 57, -24, 22),
    (153, 0, 58, -22, 21),
    (166, 0, 59, -18, 20),
    (175, 0, 60, -15, 17),
]

# Each interphalangeal joint has a dorsal ridge and a shallow flexion fold.
# The last pad carries most of its volume on the palm side of the nail.
FINGER = [
    # joint interval, half width, dorsal depth, palmar depth
    (0.49, 1.04, 0.97, 1.08),
    (0.64, 1.01, 0.94, 1.07),
    (0.81, 0.95, 0.91, 0.98),
    (0.91, 0.94, 0.93, 0.93),
    (0.99, 0.97, 0.98, 0.88),
    (1.08, 0.96, 0.98, 0.89),
    (1.18, 0.93, 0.92, 0.95),
    (1.34, 0.89, 0.84, 0.95),
    (1.65, 0.82, 0.76, 0.89),
    (1.84, 0.80, 0.77, 0.81),
    (1.97, 0.81, 0.81, 0.76),
    (2.07, 0.80, 0.81, 0.77),
    (2.18, 0.78, 0.77, 0.84),
    (2.32, 0.75, 0.73, 0.89),
    (2.52, 0.714, 0.68, 0.857),
    (2.71, 0.643, 0.635, 0.736),
    (2.84, 0.549, 0.572, 0.503),
    (2.92, 0.421, 0.525, 0.285),
    (2.98, 0.216, 0.347, 0.094),
]
RADII = {"Index": 14.1, "Middle": 14.55, "Ring": 13.55, "Little": 11.9, "Thumb": 16.85}

# The saddle of the first web rises towards the index. The pad on the other
# side of the same loop blends into the palm well below the thumb knuckle.
THENAR = [
    [
        (-62, 47, 6),
        (-61, 50, -1),
        (-59, 59, -7),
        (-59, 72, -9),
        (-60, 87, -8),
        (-62, 102, -6),
        (-64, 111, -3),
        (-65, 116, 3),
        (-66, 118, 10),
        (-63, 116, 16),
        (-56, 111, 23),
        (-48, 103, 31),
        (-44, 85, 39),
        (-43, 66, 39),
        (-49, 53, 31),
        (-58, 47, 19),
    ],
    [
        (-81, 69, 13),
        (-80, 72, 6),
        (-78, 78, 1),
        (-72, 88, -1),
        (-72, 100, 0),
        (-72, 110, 3),
        (-71, 116, 7),
        (-70, 118, 11),
        (-69, 119, 15),
        (-67, 117, 21),
        (-64, 114, 29),
        (-60, 104, 36),
        (-58, 94, 42),
        (-59, 81, 41),
        (-69, 73, 34),
        (-77, 69, 24),
    ],
    [
        (-95, 92, 22),
        (-95, 94, 16),
        (-93, 99, 11),
        (-89, 105, 7),
        (-87, 111, 6),
        (-84, 115, 7),
        (-81, 118, 10),
        (-77, 120, 15),
        (-74, 121, 21),
        (-72, 120, 27),
        (-71, 118, 34),
        (-71, 115, 39),
        (-73, 110, 44),
        (-77, 102, 43),
        (-83, 96, 39),
        (-92, 93, 31),
    ],
]


def cross_section(t, x, width, back, front):
    row = []
    for j in range(40):
        # Both faces use four intervals per knuckle. The three vertices
        # around each edge continue into the outside surfaces of the digits.
        k = min(j, 40 - j)
        f = np.clip((k - 10) / 8, -1, 1)
        corner = max(0, abs(k - 10) - 8)
        tip = smooth(99, 171, t)
        a = x + width * f + f * corner * (3.7 - 1.84 * tip)
        a += tip * np.interp(f, [-1, -0.5, 0, 0.5, 1], [-2, 0, 2, 2, 0])
        arch = smooth(80, 178, t)
        y = t + arch * np.interp(f, np.arange(-4, 5) / 4, [-7, -4, -1, 0, -3, -7, -15, -22, -31])
        dorsal = j < 20
        a += (8 if dorsal else 22) * bell(t, 71, 52) * smooth(8, 2, k) * smooth(0, 2, k)
        r = (back if dorsal else front) * (1 - (0.46 - 0.14 * tip) * f**4)
        r *= [1, 0.59, 0][corner]
        # Thenar, hypothenar, central hollow, and the transverse distal pads.
        if dorsal:
            r -= 2.5 * bell(t, 142, 25) * np.cos(np.pi * k / 2)
            r += 3.6 * bell(t, 92, 34) * bell(a, 22, 22)
            r -= 2.3 * bell(t, 46, 18) * bell(a, 31, 14)
        else:
            r += 16.0 * bell(a, -34, 22) * bell(t, 73, 41)
            r += 8.2 * bell(a, 39, 18) * bell(t, 74, 40)
            r -= 9.7 * bell(a, 1, 25) * bell(t, 100, 35)
            r += (4.7 + 2.35 * np.cos(np.pi * k / 2)) * bell(t, 145, 17)
        r += tip * np.interp(f, [-1, -0.75, -0.25, 0.25, 0.75, 1], [4, 2, -2, -1, 5, 9])
        row.append([a, y, r])
    return row


def section_axes(path, s, thumb):
    direction = np.diff(path, axis=0)
    t = unit([np.interp(s, [0.5, 1.5, 2.5], v) for v in direction.T])
    if thumb:
        # Rotate the thumb pad inwards as it separates from the thenar eminence.
        turn = smooth(0.37, 1.66, s)
        axis = np.array([1, 0.48 * (1 - turn), -1.27 * turn])
    else:
        axis = np.array([1.0, 0, 0.0026 * path[0, 0]])
    d = unit(np.cross(axis, t))
    return unit(np.cross(t, d)), d


def rings(name, path):
    thumb = name == "Thumb"
    r = RADII[name]
    a = np.arange(16) * np.pi / 8
    if thumb:
        yield from THENAR
    for s, width, back, front in FINGER[4:] if thumb else FINGER:
        center = np.array([np.interp(s, np.arange(4), v) for v in path.T])
        u, d = section_axes(path, s, thumb)
        x = -np.cos(a)
        z = -np.sin(a)
        # Flatten the dorsal plane near the nail, keeping the corners round.
        flat = smooth(2, 2.38, s) * (z < 0)
        z *= 1 + (0.12 + 0.35 * flat) * x**2
        y = z * np.where(z < 0, back, front)
        # The inside edge of the finger is a little straighter than the
        # outside edge. The pad swells just beyond the last flexion fold.
        bias = np.clip(-path[0, 0] / 46, -1, 1)
        x *= 1 + 0.053 * bias * x * np.sin(s * np.pi)
        y *= 1 + 0.056 * x * bell(s, 2.47, 0.3)
        yield center + r * (np.outer(x * width, u) + np.outer(y, d))


def sculpt():
    vertices, quads = [], []

    def append(row):
        indices = list(range(len(vertices), len(vertices) + len(row)))
        vertices.extend(row)
        return indices

    rows = []
    for i, data in enumerate(PALM):
        loop = append(cross_section(*data))
        if i:
            prev = rows[-1]
            for k in range(40):
                if 3 < i <= 7 and k in {39, 0, 1, 2}:
                    continue
                quads.append([prev[k - 1], loop[k - 1], loop[k], prev[k]])
        rows.append(loop)

    def finger(root, name):
        path = np.array(DIGITS[name])
        for ring in rings(name, path):
            new = append(ring)
            for j in range(16):
                quads.append([root[j - 1], new[j - 1], new[j], root[j]])
            root = new
        tip = len(vertices)
        _, d = section_axes(path, 3, name == "Thumb")
        vertices.append(path[-1] + unit(path[-1] - path[-2]) - 2.2 * d)
        for j in range(0, 16, 2):
            quads.append([root[j - 2], tip, root[j], root[j - 1]])

    end = rows[-1]
    webs = [[end[39], end[0], end[1]]]
    for j in (6, 10, 14):
        back, front = np.array([vertices[end[k]] for k in (j, -j)])
        web = np.linspace(front, back, 5)[1:-1]
        web[:, 1] -= [1, 3, 3]
        webs.append(append(web))
    webs.append([end[21], end[20], end[19]])
    for i, name in enumerate(("Index", "Middle", "Ring", "Little")):
        j = 4 * i + 2
        back = end[j : j + 5]
        front = [end[-k] for k in range(j + 4, j - 1, -1)]
        root = webs[i][1:] + back + webs[i + 1][::-1] + front + webs[i][:1]
        finger(root, name)
    root = rows[3][:3] + [row[2] for row in rows[4:7]]
    root += [rows[7][k] for k in range(2, -3, -1)]
    root += [row[-2] for row in rows[6:3:-1]] + rows[3][-2:]
    finger(root, "Thumb")
    used, faces = np.unique(quads, return_inverse=True)
    model = Sculpture()
    model.subdivide("Hand", np.asarray(vertices)[used], faces.reshape(-1, 4), paint, Finish.SKIN)
    return model.parts[0]


def paint(points):
    x, t, z = points.T
    palm = smooth(0, 15, z)
    heel = bell(x, -35, 29) * bell(t, 72, 37) + bell(x, 41, 24) * bell(t, 78, 40)
    ball = bell(t, 151 - 0.14 * x, 22)
    color = mix("ffede7", "f1908e", 0.095 + palm * (0.24 * heel + 0.18 * ball))
    # Taper the creases at both ends. They travel with the skin during opposition.
    line = bell(x, -9 - 0.011 * (t - 70) ** 2, 2.3) * bell(t, 89, 28)
    line += bell(t, 111 - 0.29 * x - 0.004 * x**2, 2.4) * bell(x, -17, 22)
    line += bell(t, 132 - 0.21 * x - 0.0015 * x**2, 2.3) * bell(x, 24, 25)
    line += 0.42 * bell(t, 23 + 0.13 * x, 2.6) * bell(x, -4, 22)
    color = mix(color, "a1535b", 0.228 * line * palm)
    for name, knots in DIGITS.items():
        path = np.asarray(knots)
        r = RADII[name]
        u, d = section_axes(path, 2.5, name == "Thumb")
        direction = unit(path[3] - path[2])
        local = points - path[2]
        # Coordinates on the terminal phalanx let the nail follow the actual
        # skin surface, including the sides, through every finger bend.
        a = (local @ u) / r
        b = (local @ direction) / np.linalg.norm(path[3] - path[2])
        depth = local @ d
        warmth = 0.235 * bell(b, 0.77, 0.47) * bell(a, 0, 0.97)
        for k in (1, 2):
            delta = points - path[k]
            across, normal = section_axes(path, k, name == "Thumb")
            q = delta @ unit(path[k + 1] - path[k - 1])
            h = (delta @ across) / r
            fold = bell(q, 1.5 - 2.6 * h**2 + 0.034 * path[k, 0] * h, 1.08)
            fold *= smooth(1, 6, delta @ normal) * bell(h, 0.17 * (-1) ** k, 0.57)
            warmth += 0.097 * bell(h, 0, 0.91) * bell(q, 0, r * 0.85)
            color = mix(color, "b46862", 0.226 * fold)
        color = mix(color, "e58887", warmth)
        shape = (abs(a) / 0.493) ** 2.6 + (abs(b - 0.619) / 0.35) ** 3.2
        mask = smooth(1.18, 0.78, shape) * smooth(-0.4 * r, -0.56 * r, depth)
        pearl = mix("f8c0c4", "fff6f3", smooth(0.735, 0.82, b - 0.24 * a**2))
        pearl += (0.19 * bell(a, -0.25, 0.09) * bell(b, 0.59, 0.21))[:, None]
        color = mix(color, pearl, mask)
    return color


def prepare():
    group = bpy.data.collections["Hands"]
    skin = next(o.data.materials[0] for o in group.objects if o.name.startswith("Hand"))
    for obj in list(group.objects):
        if obj.name.startswith(("Hand · ", "Nail · ")):
            bpy.data.objects.remove(obj, do_unlink=True)
    part = sculpt()
    points = (WRIST + part.vertices @ HAND.T) * [1, -1, 1] + [0, 600, 0]
    for side, sign in (("L", 1), ("R", -1)):
        name = "Hand · " + side
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(
            metric(points * [sign, 1, 1]).tolist(), [], part.quads[:, ::sign].tolist(), shade_flat=False
        )
        mesh.update()
        color = linear(part.colors)
        look.attr(mesh, "Portrait", color)
        look.attr(mesh, "Pigment", color)
        mesh.materials.append(skin)
        group.objects.link(bpy.data.objects.new(name, mesh))
