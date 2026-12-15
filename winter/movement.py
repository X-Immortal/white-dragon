"""Rotations and arm articulation in character space."""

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


def wave(t):
    return between(t, 1.87, 2.84, 3.82, 4.73)


def catch(t):
    return between(t, 4.41, 5.6, 8.58, 9.68)


# Rest orientations differ slightly across the joint.
FOREARM = axes(LOWER, HAND[:, 2])


def solve_arm(pose):
    """Aim the elbow at the pole while keeping both segment lengths fixed."""
    shoulder = rot(0, -pose["advance"], pose["shrug"])
    start = CLAVICLE + shoulder @ (SHOULDER - CLAVICLE)
    wrist = np.array([pose["wristX"], pose["wristY"], pose["wristZ"]])
    pole = np.array([pose["poleOut"], -100, -pose["poleBack"]])
    axis = unit(wrist - start)
    d = np.linalg.norm(wrist - start)
    if not abs(L1 - L2) < d < L1 + L2:
        raise ValueError(f"Wrist out of reach on frame {int(pose['frame'])}")
    along = (L1 * L1 - L2 * L2 + d * d) / (2 * d)
    elbow = start + axis * along + unit(pole - axis * (axis @ pole)) * np.sqrt(L1**2 - along**2)
    u, f = unit(elbow - start), unit(wrist - elbow)
    up = axes(u, f + 0.51 * FORWARD) @ axes(UPPER, FORWARD).T
    hinge = axes(f, np.cross(u, f))
    # Pronation follows the radius. Bend the wrist in the rotated palm frame.
    palm = hinge @ rot(y=pose["roll"])
    hand = palm @ rot(x=pose["flex"], z=pose["side"]) @ HAND.T
    return shoulder, up, hinge @ FOREARM.T, palm @ FOREARM.T, hand


def curls(pose):
    """Local joint rotations, proximal to distal, in the palm frame."""
    splay = pose["splay"] / 100
    for name in DIGITS:
        base = pose[name.lower() + "Base"]
        middle = pose[name.lower() + "Mid"]
        if name == "Thumb":
            opposition = pose["opposition"]
            yield (
                name,
                [
                    (base, opposition, pose["thumbSpread"]),
                    (middle, -0.2 * opposition, 0.22 * pose["thumbSpread"]),
                    (0.41 * middle, 0, -2.5),
                ],
            )
            continue

        # The finger pads roll towards the palm as the knuckles bend.
        # Keep the two middle fingers together and fan out the outside pair.
        roll, fan, inward = {
            "Index": (-4.5, pose["indexSpread"], -2.8),
            "Middle": (-1.5, 0.25 * splay, -0.35),
            "Ring": (2.8, 0.93 * splay, 0.42),
            "Little": (6.1, -7.1 * splay, 3.7),
        }[name]
        roll *= 0.71 + 0.016 * max(0, base)
        tip = 0.43 * middle - 1.6 * splay
        yield (
            name,
            [
                (base, roll, fan),
                (middle, 0, inward * splay),
                (tip, 0, 0.5 * inward * splay),
            ],
        )
