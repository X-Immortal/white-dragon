"""Blocking in character space. Angles are in degrees, times in seconds."""

from math import cos, exp, radians, sin

import numpy as np
from binding import CLAVICLE, DIGITS, ELBOW, FORWARD, HAND, LEFT, SHOULDER, WRIST, axes

from mesh import unit

FPS = 60
LENGTH = 10
X = np.array([1.0, 0.0, 0.0])
UPPER = ELBOW - SHOULDER
LOWER = WRIST - ELBOW
L1 = np.linalg.norm(UPPER)
L2 = np.linalg.norm(LOWER)


def ease(t, a, b):
    f = min(1, max(0, (t - a) / (b - a)))
    return f * f * (3 - 2 * f)


def bump(t, at, width):
    return exp(-(((t - at) / width) ** 2))


def between(t, a, b, c, d):
    return ease(t, a, b) * ease(t, d, c)


def curve(t, *rows):
    """Cubic interpolation with a common tangent through unequally spaced poses."""
    if t <= rows[0][0]:
        return np.asarray(rows[0][1:])
    if t >= rows[-1][0]:
        return np.asarray(rows[-1][1:])
    i = next(j for j, p in enumerate(rows) if p[0] > t) - 1
    a, b, c, d = (np.asarray(rows[k], float) for k in (max(0, i - 1), i, i + 1, min(len(rows) - 1, i + 2)))
    dt = c[0] - b[0]
    f = (t - b[0]) / dt
    m = (c[1:] - a[1:]) * (dt / (c[0] - a[0])) if i else 0
    n = (d[1:] - b[1:]) * (dt / (d[0] - b[0])) if i + 2 < len(rows) else 0
    return b[1:] + (c[1:] - b[1:]) * f * f * (3 - 2 * f) + f * (1 - f) * ((1 - f) * m - f * n)


def rot(x=0, y=0, z=0):
    a, b, c = map(radians, (x, y, z))
    i, j, k = cos(a), cos(b), cos(c)
    u, v, w = sin(a), sin(b), sin(c)
    return np.array(
        [
            [j * k, u * v * k - i * w, i * v * k + u * w],
            [j * w, u * v * w + i * k, i * v * w - u * k],
            [-v, u * j, i * j],
        ]
    )


def swing(a, b):
    a, b = unit(a), unit(b)
    i, j, k = np.cross(a, b)
    cross = np.array([[0, -k, j], [k, 0, -i], [-j, i, 0]])
    return LEFT + cross + cross @ cross / max(1e-8, 1 + a @ b)


def head(t):
    # Look out of the stall, see a friend, then track the flake.
    angles = curve(
        t,
        (0, 6, -15, -2),
        (0.76, 7, -16, -3),
        (0.99, 3, -8, -2),
        (1.35, -3.6, 6, 3),
        (1.68, -1.4, 5, 2.3),
        (2.04, 2, 5, 1.5),
        (2.54, -1.7, 7, 6.4),
        (2.99, 1, 8, 5.6),
        (3.52, 2, 5, 3.8),
        (3.79, 1.8, 3, 3.2),
        (4.14, 6, 4, 2),
        (4.38, 3, 7, 0.4),
        (4.77, -6.7, 17, -4),
        (5.07, -6, 18, -4.8),
        (5.7, -1.5, 19, -2.6),
        (6.31, 6, 17, -2.7),
        (6.93, 8, 18, -1.5),
        (7.28, 5.1, 14, 2.5),
        (7.74, 6.4, 12, 2.1),
        (8.13, 9.8, 10, 1),
        (8.5, 1.3, 9, -0.1),
        (8.85, -4, 3, -1),
        (9.19, -1.6, -2, 2),
        (9.46, 2.1, 0, 5.8),
        (9.86, 0.3, 2, 4.2),
        (10.45, -0.6, 1, 3.8),
    )
    return angles + [0.48 * sin(2.7 * t), 0.38 * cos(2.2 * t), 0.35 * sin(3.28 * t)]


def chest(t):
    inhale = sin(2.38 * t - 0.72)
    reach = between(t, 4.53, 5.87, 6.89, 8.4)
    lean = bump(t, 2.13, 0.42) + 0.66 * bump(t, 4.07, 0.29)
    twist = curve(
        t,
        (0, -9, 0),
        (0.93, -10, 1),
        (1.73, -3, 0),
        (2.56, 1, -2),
        (3.77, 1.2, -1.6),
        (4.21, -1, 0.2),
        (5.4, 6, 1.8),
        (6.13, 7.3, 1.4),
        (7.92, 1.3, -1.5),
        (8.8, -2, 0),
        (9.6, -4, 1.46),
        (10.41, -4, 1),
    )
    return rot(
        2.8 * lean + 2.5 * reach - 0.45 * inhale + 2.9 * bump(t, 8.2, 0.3),
        twist[0],
        twist[1] + 0.25 * sin(2.6 * t),
    )


def wave(t):
    return between(t, 1.87, 2.84, 3.82, 4.73)


def catch(t):
    return between(t, 4.41, 5.6, 8.58, 9.68)


def guide(t):
    return curve(
        t,
        (0, 494, -1318, 200),
        (1.77, 492, -1316, 211),
        (2.03, 530, -1270, 228),
        (2.21, 590, -1057, 370),
        (2.38, 564, -700, 493),
        (2.59, 479, -365, 487),
        (2.81, 452, -206, 404),
        (2.98, 474, -222, 381),
        (3.23, 554, -209, 366),
        (3.52, 476, -198, 398),
        (3.79, 531, -220, 405),
        (4.0, 474, -273, 418),
        (4.24, 485, -455, 428),
        (4.49, 535, -593, 479),
        (4.78, 572, -591, 556),
        (5.46, 600, -396, 645),
        (5.96, 568, -352, 647),
        (6.38, 527, -415, 589),
        (6.8, 463, -388, 562),
        (7.24, 376, -362, 538),
        (7.79, 298, -339, 486),
        (8.16, 266, -317, 470),
        (8.44, 299, -340, 480),
        (8.95, 407, -562, 482),
        (9.43, 483, -1072, 353),
        (9.87, 486, -1284, 229),
        (10.24, 487, -1302, 224),
    )


def palm(t):
    return curve(
        t,
        (0, -0.96, -0.18, -0.25),
        (1.98, -0.97, -0.14, -0.18),
        (2.25, -0.94, -0.53, 0.03),
        (2.45, -0.76, -0.65, 0.34),
        (2.69, -0.36, -0.22, 1),
        (2.95, 0.04, -0.10, 1),
        (3.23, -0.22, 0.01, 1),
        (3.52, 0.17, 0.0, 1),
        (3.79, -0.16, 0.01, 1),
        (4.02, -0.08, 0.16, 1),
        (4.36, -0.74, 0.42, 0.62),
        (4.69, -0.67, 0.92, 0.16),
        (5.24, -0.36, 1, -0.19),
        (5.86, -0.27, 1, -0.26),
        (6.67, -0.29, 1, -0.34),
        (7.31, -0.29, 1, -0.39),
        (8.08, -0.24, 1, -0.46),
        (8.61, -0.40, 1, -0.3),
        (8.95, -0.66, 0.86, -0.24),
        (9.49, -0.97, 0.14, -0.39),
        (10.02, -0.95, -0.18, -0.26),
    )


def solve_arm(t):
    """Find a two-link solution about a moving clavicle and an outside elbow pole."""
    a = wave(t + 0.14)
    c = catch(t + 0.12)
    brace = between(t, 2.01, 2.39, 2.48, 2.79)
    shoulder = rot(
        0, -6.8 * a - 12 * c - 3.1 * brace, 6.3 * a + 2.75 * c - 2.9 * brace + 1.15 * sin(2.03 * t)
    )
    start = CLAVICLE + shoulder @ (SHOULDER - CLAVICLE)
    target = guide(t)
    axis = unit(target - start)
    d = min(L1 + L2 - 3, np.linalg.norm(target - start))
    along = (L1 * L1 - L2 * L2 + d * d) / (2 * d)
    # The elbow travels out and then down as the hand turns to collect snow.
    pole = curve(
        t,
        (0, 0.33, -0.68, -1),
        (2, 0.3, -0.66, -1),
        (2.4, 0.73, -0.88, -0.38),
        (2.88, 0.36, -1, -0.17),
        (3.84, 0.31, -1, -0.14),
        (4.65, 0.14, -1, -0.38),
        (5.46, -0.19, -1, -0.41),
        (6.7, -0.105, -1, -0.33),
        (7.86, 0.11, -1, -0.19),
        (8.59, 0.15, -1, -0.27),
        (9.62, 0.4, -0.72, -1),
        (10.16, 0.33, -0.68, -1),
    )
    elbow = start + axis * along + unit(pole - axis * (axis @ pole)) * np.sqrt(max(0, L1**2 - along**2))
    wrist = start + axis * d
    u, f = unit(elbow - start), unit(wrist - elbow)
    up = axes(u, f + 0.51 * FORWARD) @ axes(UPPER, FORWARD).T
    fore = axes(f, np.cross(u, f)) @ axes(LOWER, HAND[:, 2]).T
    roll = axes(f, palm(t)) @ axes(LOWER, HAND[:, 2]).T
    # Wrist deviation and flexion are local to the rotating forearm.
    flex, side, rolloff = curve(
        t,
        (0, 2, 3, 0),
        (2.08, 9, -1, 0),
        (2.39, 22, 4, -4),
        (2.62, 9, 8, 1),
        (2.88, -5, 11, 3),
        (3.16, -6, -8, -9),
        (3.28, -5, -10, -12),
        (3.54, -3, 11, 1.4),
        (3.81, -6, -8, -8),
        (4.06, 4, 5, -2),
        (4.43, 13, 9, -5),
        (4.86, -7, 3, -6),
        (5.45, -38, 6, 0),
        (6.05, -41, 7, 0),
        (6.51, -44, 9, 1),
        (7.37, -53, 10, -2),
        (8.13, -57, 12, -5),
        (8.75, -36, 6, -5),
        (9.13, 7, 2, 1),
        (9.67, 6, -1, 0),
        (10.04, 2, 3, 0),
    )
    hand = axes(f, palm(t)) @ rot(flex, rolloff, side) @ HAND.T
    return shoulder, up, fore, roll, hand, elbow, wrist


def curls(t):
    """Flexion at the three joints, plus roll and spread at the knuckle."""
    for i, name in enumerate(DIGITS):
        time = t - 0.033 * i
        spread = between(time, 2.36, 2.8, 3.91, 4.49)
        reach = between(time, 4.47, 5.54, 8.57, 9.3)
        cup = between(time, 5.87, 6.5, 6.83, 7.75)
        transit = bump(time, 4.37, 0.28) + 0.62 * bump(time, 2.27, 0.27) + 0.56 * bump(time, 9.18, 0.38)
        bend = 1 - spread - reach
        if name == "Thumb":
            # The thumb trails each change of direction during the wave.
            # Opposition brings the pad over the palm when she cups the ice.
            lag = between(t, 2.7, 2.97, 3.93, 4.17) * sin(10.56 * (t - 2.92))
            flex = 6 * bend + 1.4 * spread - 4 * reach - 6 * cup
            fan = -1.2 * spread + 9 * reach
            yield (
                name,
                [
                    (flex - 1.38 * lag, -6.2 * cup + 1.08 * lag, fan + 3.74 * lag),
                    (6 * transit + 6 * spread + 3 * reach - 2.4 * lag, 2 * cup, 3 * reach),
                    (4 * bend + 2 * spread - 2 * lag, 0, -4 * bend - 3 * cup - 1.35 * lag),
                ],
            )
            continue
        drift = (2.7 + 0.93 * i) * sin(10.56 * time - 0.16 * i) * spread
        gather = (bump(time, 3.04, 0.2) + 0.85 * bump(time, 3.67, 0.19)) * spread
        # The index leads the reach. The little finger folds first on contact
        # and the fingers relax again as she raises her palm to her lips.
        settle = between(t + 0.028 * i, 6.11, 6.53, 7.05, 7.94)
        lift = bump(time, 6.29, 0.17)
        mcp = (6 + 3 * i) * bend + (-3, -2, 2.7, 8.6)[i] * spread + 3 * gather + drift
        mcp += (4, 0, 0, 2)[i] * reach + (7, 5, 1, -2)[i] * settle + 7 * transit - 3 * lift
        pip = (13 + 2 * i) * bend + (0, 2.4, 6, 10.2)[i] * spread + 4 * gather + 0.57 * drift
        pip += (7, 5, 6, 6)[i] * reach + (9, 9, 6, 8)[i] * cup + 7 * transit
        dip = 6 * bend + (-2, -1, 1, 4)[i] * spread + (3, 4, 3, 6)[i] * cup + 3 * transit
        fan = (7.1, -0.27, 1.25, -6.8)[i] * spread + (1.2, -0.1, -0.3, -0.8)[i] * reach
        fan += (1.3, -0.25, 0.7, 1.9)[i] * settle + 0.18 * drift + (-3, -0.43, 0.37, 2.4)[i] * gather
        roll = (-6, -2, 3, 8)[i] * reach + (-4.2, -1.5, 2.5, 5)[i] * spread
        inward = (-3.1, -0.3, 0.4, 3.8)[i] * spread
        yield name, [(mcp, roll, fan), (pip, 0, inward), (dip, 0, 0.48 * inward)]
