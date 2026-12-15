"""A swept wing spar and a fan of four individually cambered membrane panels."""

import numpy as np
from numpy import cos, pi, sin

from mesh import Finish, Sculpture, bell, mix, samples, smooth

ROOT = (133, 1118, -64)
ELBOW = (562, 1235, -484)
WRIST = (795, 942, -655)

# Each finger follows a cubic from its knuckle to the tip of a scallop.
RIBS = [
    [ROOT, (193, 1205, -140), (251, 1265, -260), (305, 1336, -368)],
    [ELBOW, (583, 1300, -506), (594, 1384, -516), (597, 1452, -512)],
    [WRIST, (851, 1121, -724), (867, 1375, -739), (828, 1536, -692)],
    [WRIST, (922, 1090, -763), (1062, 1301, -853), (1104, 1555, -842)],
    [WRIST, (1190, 1105, -863), (1511, 1577, -1041), (1490, 1876, -971)],
]
LEADING = [
    [ROOT, (265, 1114, -317), (450, 1206, -453), ELBOW],
    [ELBOW, (662, 1214, -498), (768, 1084, -638), WRIST],
]
BAYS = [
    [(453, 1302, -394), (571, 1361, -479)],
    [(690, 1329, -609), (833, 1352, -708)],
    [(909, 1361, -783), (1073, 1405, -845)],
    [(1107, 1370, -911), (1421, 1447, -1046)],
]


def bezier(controls, t):
    p, q, r, s = np.asarray(controls)
    return (1 - t) ** 3 * p + 3 * t * (1 - t) ** 2 * q + 3 * t * t * (1 - t) * r + t**3 * s


def web(model, index):
    left, right = RIBS[index : index + 2]
    u = samples(45).T
    v = samples(55)
    if index >= 2:
        # The first few millimetres run beneath the joint cap.
        v = 0.023 + 0.977 * v
    across, along = u[..., None], v[..., None]
    grid = bezier(left, along) * (1 - across) + bezier(right, along) * across
    if index < 2:
        chord = (1 - across) * left[0] + across * right[0]
        grid += (bezier(LEADING[index], across) - chord) * (1 - along) ** 1.7
    lower = bezier([left[-1], *BAYS[index], right[-1]], across)
    base = (1 - across) * left[-1] + across * right[-1]
    grid += (lower - base) * along**1.42
    grid[..., 2] -= sin(pi * u) * sin(pi * v) * [22, 26, 43, 58][index]

    # Broken chevrons follow the tension between fingers.
    ridge = v - 0.32 * abs(u - 0.5)
    tint = mix("9480bd", "fdf8ff", 0.07 + 0.70 * smooth(0, 1, v))
    edge = bell(u, 0.95, 0.12) + bell(u, 0.03, 0.16)
    tint = mix(tint, "7f6aaf", 0.22 * edge * smooth(0.95, 0.11, v))
    # Faceted shadows fan from the knuckle and break up near the scalloped edge.
    ridge = v - 0.50 * abs(u - 0.52)
    bands = smooth(0.34, 0.4, ridge) - smooth(0.48, 0.54, ridge)
    glint = 0.12 * smooth(0.38, 0.87, v) + 0.17 * smooth(0.59, 0.63, ridge)
    glint += 0.12 * bell(u, 0.47, 0.22) + 0.14 * bands
    glint += 0.28 * bell(u, 0.24 + 0.22 * v, 0.046) * bell(v, 0.35, 0.21)
    glint += 0.07 * smooth(0.86, 0.91, ridge)
    tint = mix(tint, "fffaff", glint)
    model.surface("Wing membrane", grid, tint, Finish.THREAD)
    line = grid[-1]
    model.stroke(
        "Trailing edge", np.c_[line, 1.9 + 1.1 * sin(u[0] * pi)], "6d587e", Finish.SILK, n=7, steps=1
    )


def wings(model: Sculpture):
    first = len(model.parts)
    model.group = "Wings"
    for index in range(len(BAYS)):
        web(model, index)

    def ivory(t, a, _):
        shade = (
            0.18 + 0.15 * cos(a * 2) ** 2 + 0.13 * bell(t, 0.065, 0.09) + 0.14 * smooth(0.05, 0.89, cos(a))
        )
        # Pearly plates continue down the leading edge.
        line = 6 * t - 0.29 * abs(sin(2 * a))
        scale = bell(sin(pi * line), 0, 0.33) * smooth(0.02, 0.15, t) * smooth(0.93, 0.54, t)
        shade += 0.31 * scale - 0.19 * bell(sin(a), -0.42, 0.2)
        shade -= 0.18 * bell(cos(3 * a), 0.79, 0.38)
        return mix("fffdff", "b59cce", shade)

    t = samples(72)
    for i, controls in enumerate(LEADING):
        path = bezier(controls, t)
        r = (
            35 + 6 * bell(t, 0.06, 0.11) + 7 * bell(t, 0.95, 0.08)
            if i == 0
            else 31 - 11 * sin(pi * t) + 5 * bell(t, 0.99, 0.11)
        )
        r += 5 * bell(t, 0.19, 0.055) + 4 * bell(t, 0.85, 0.08)
        model.sweep(
            "Wing arm", np.c_[path, r], ivory, Finish.HORN, n=20, steps=1, axis=(0, 0, 1), transport=True
        )
    for i in [1, 2, 3, 4]:
        path = bezier(RIBS[i], t)
        r = [0, 14, 20, 19, 24][i] * (1 - t) ** 0.77 + 0.28
        if i == 4:
            r += 9 * bell(t, 0.241, 0.025) + 6 * bell(t, 0.91, 0.09) + 3 * bell(t, 0.107, 0.023)
        r += 9 * bell(t, 0.056, 0.041)
        model.sweep(
            "Leading spar" if i == 4 else "Wing finger",
            np.c_[path, r],
            ivory,
            Finish.HORN,
            n=18,
            steps=1,
            axis=(0, 0, 1),
            transport=True,
        )

    for center, shape in [(ELBOW, (46, 42, 39)), (WRIST, (55, 58, 55))]:
        model.sphere("Ivory joint", center, shape, "e6d6f6", Finish.HORN, n=24, m=16)
    model.sphere("Knuckle", np.array(WRIST) + [12, 14, 14], (42, 46, 43), "eee4fa", Finish.HORN, n=16, m=12)
    model.sweep(
        "Wing claw",
        [
            (806, 957, -662, 30),
            (799, 918, -651, 42),
            (787, 887, -637, 41),
            (771, 862, -634, 30),
            (747, 842, -621, 20),
            (720, 831, -606, 10),
            (692, 831, -590, 0.18),
        ],
        ivory,
        Finish.HORN,
        axis=(0, 0, 1),
        n=28,
        steps=5,
        transport=True,
    )
    model.sweep(
        "Claw socket",
        [
            (809, 953, -668, 30),
            (808, 930, -659, 44),
            (800, 911, -650, 46),
            (789, 897, -644, 46),
            (786, 892, -641, 40),
        ],
        "ddcaee",
        Finish.HORN,
        axis=(0, 0, 1),
        n=24,
        steps=4,
        transport=True,
    )
    model.reflect(first)
