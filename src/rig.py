"""White dragon rest joints, vertex weights and periodic motion in drawing coordinates."""

from dataclasses import dataclass

import numpy as np
from numpy import cos, pi, sin

from mesh import GROUND, Array, smooth
from tail import CURVE
from wings import ELBOW, ROOT, WRIST

DURATION = 8
TIMES = np.linspace(0, DURATION, DURATION * 60 + 1, dtype=np.float32)
PHASE = TIMES.astype(float) * (2 * pi / DURATION)


def hold(t, start, peak, release, end):
    return smooth(start, peak, t) * smooth(end, release, t)


def turn(t):
    return hold(t, 0.65, 2.04, 5.98, 7.59)


def tilt(t):
    return hold(t, 1.5, 2.49, 3.24, 4.54)


def nod(t):
    return hold(t, 2.70, 3.09, 3.16, 3.85)


def stretch(t):
    return hold(t, 3.32, 4.65, 4.83, 6.34)


def expressions():
    t = TIMES.astype(float)
    blink = (
        hold(t, 0.77, 0.86, 0.91, 1.07) + hold(t, 2.91, 3.05, 3.17, 3.39) + hold(t, 5.81, 5.90, 5.94, 6.12)
    )
    smile = hold(t, 1.83, 2.91, 4.25, 5.97)
    # The eyes find the viewer first, then settle as the head catches up.
    glance = 0.89 * hold(t, 0.46, 0.65, 0.86, 1.89) - 0.83 * hold(t, 5.98, 6.18, 6.44, 7.42)
    glance -= 0.18 * hold(t, 1.67, 2.07, 3.63, 4.5)
    return {
        "Blink": blink + 0.095 * smile * (1 - blink),
        "Smile": smile,
        "LookLeft": np.maximum(glance, 0) * (1 - blink),
        "LookRight": np.maximum(-glance, 0) * (1 - blink),
    }


@dataclass
class Joint:
    name: str
    parent: str | None
    pivot: tuple[float, float, float]
    rotation: Array | None
    travel: Array | None


def quaternion(x, y, z):
    # Compose local X, Y and Z rotations in the glTF Y-up basis.
    a, b, c = np.radians(np.broadcast_arrays(x, y, z, PHASE)[0:3]) / 2
    u, v, w = cos(a), cos(b), cos(c)
    i, j, k = sin(a), sin(b), sin(c)
    return np.column_stack(
        (i * v * w - u * j * k, u * j * w + i * v * k, u * v * k - i * j * w, u * v * w + i * j * k)
    )


def skeleton() -> list[Joint]:
    t = TIMES.astype(float)
    p = PHASE
    breath = 0.5 * (1 - cos(2 * p - 0.86)) + 0.08 * sin(4 * p - 1.0)
    arc = turn(t)
    tilt_angle = 4.25 * tilt(t) - 0.94 * cos(p + 0.15)
    pitch = 3.2 - 4.4 * arc + 5.4 * nod(t) - 0.76 * sin(2 * p - 0.8)
    yaw = -10.4 + 12.6 * arc - 2.8 * stretch(t) + 0.49 * sin(p)
    shoulder = 0.68 * cos(p - 0.32) + 0.37 * sin(2 * p)
    bones = [Joint("Root", None, (0, GROUND, 0), None, None)]

    def add(name, parent, pivot, rx=0, ry=0, rz=0, travel=None):
        bones.append(Joint(name, parent, pivot, quaternion(rx, ry, rz), travel))

    travel = np.column_stack((3 * sin(p), 13 * breath, 6 * breath - 2))
    add("Chest", "Root", (0, 1740, 0), 0.35 - 0.62 * breath, 1.75 * (arc - 0.5), shoulder, travel)
    add("Head", "Chest", (0, 727, 0), pitch, yaw, tilt_angle)
    # The hanging chain trails the turn, while gravity keeps it nearly vertical.
    lead = turn(t) - turn(t - 0.26)
    add(
        "Pendant",
        "Head",
        (274, 547, -60),
        -0.7 * pitch + 3 * lead - 1.6,
        0,
        2.15 - 0.28 * tilt_angle - shoulder + 1.21 * sin(4 * p),
    )
    add(
        "Tassel",
        "Pendant",
        (285, 672, -65),
        2.7 * sin(4 * p - 0.53) - 0.9,
        0,
        2.6 * sin(5 * p - 0.82) + 1.6,
    )
    add(
        "Crest",
        "Head",
        (0, 274, 171),
        3.2 * sin(3 * p) + 3 * nod(t - 0.17),
        0,
        4.3 * sin(2 * p) - 13 * lead,
    )
    add("Bangs", "Head", (0, 360, 237), -1.25 * nod(t - 0.13), 0, 0.67 * sin(3 * p) + 3.1 * lead)
    add("Hair", "Chest", (0, 1210, -248), 4.6 + 0.42 * sin(2 * p), 0.9 * sin(p), 1.24 * sin(2 * p - 0.53))
    add(
        "Ends",
        "Hair",
        (0, 1630, -411),
        1.1 * sin(2 * p - 1.03),
        1.8 * sin(p - 0.77),
        2.98 * sin(2 * p - 1.39),
    )

    for side, sign in (("L", 1), ("R", -1)):

        def joint(name, parent, pt, *angles, side=side, sign=sign):
            x, y, z = pt
            add(f"{name}.{side}", parent, (x * sign, y, z), *angles)

        wave = 2 * p + 0.15 * sign
        flick = hold(t, 0.39, 0.58, 0.63, 0.93) + 0.6 * hold(t, 3.72, 3.99, 4.08, 4.52)
        joint("Ear", "Head", (163, 607, -29), 0, 0, sign * (3.8 * flick + 0.48 * sin(wave)))
        joint(
            "Lock",
            "Head",
            (185, 642, 127),
            -pitch + 1.6 * sin(wave),
            0,
            -tilt_angle - 4 * lead + 2.4 * sin(wave - 0.64),
        )
        joint(
            "Arm",
            "Chest",
            (245, 970, 18),
            0.9 * sin(wave),
            0,
            -shoulder + sign * (1.1 * stretch(t) + 0.43 * sin(wave)),
        )
        joint(
            "Wrist",
            f"Arm.{side}",
            (709, 1920, -45),
            2.3 * sin(wave - 0.59),
            0,
            sign * (2.9 * sin(wave - 0.72) - 1.3),
        )
        joint(
            "Sleeve",
            f"Arm.{side}",
            (528, 1649, -43),
            -0.86 * sin(wave - 0.27),
            0,
            sign * (-0.86 * stretch(t) + 0.63 * sin(wave - 0.93)),
        )
        # The wing opens at the elbow before the outer spar follows through.
        beat = stretch(t - sign * 0.047)
        joint(
            "Wing",
            "Chest",
            ROOT,
            1.7 * sin(wave),
            sign * (1.0 * sin(wave) - 1.8 * beat),
            sign * (2.1 * sin(wave - 0.6) + 4.4 * beat),
        )
        joint(
            "Elbow",
            f"Wing.{side}",
            ELBOW,
            0,
            -sign * 3.0 * beat,
            sign * (2.4 * sin(wave - 1.1) + 5.4 * stretch(t - 0.13)),
        )
        joint(
            "Fan",
            f"Elbow.{side}",
            WRIST,
            2.2 * sin(wave - 1.74),
            0,
            sign * (3.0 * sin(wave - 1.67) + 6.6 * stretch(t - 0.31)),
        )

    parent = "Root"
    for i, index in enumerate(TAIL_JOINTS):
        name = f"Tail.{i + 1}"
        ripple = sin(p - 0.66 * i)
        lift = hold(t, 2.5 + 0.31 * i, 4.1 + 0.31 * i, 4.3 + 0.31 * i, 6.35 + 0.31 * i)
        add(
            name,
            parent,
            CURVE[index][:3],
            (4.2 if i == 0 else 0.0) + 0.46 * ripple,
            (0.94 + 0.24 * i) * ripple,
            [1.85, 1.85, 2.9, 4.9, 8.2][i] * ripple - [0, 0, 2.8, 4.5, 6.3][i] * lift,
        )
        parent = name
    return bones


TAIL_JOINTS = (2, 5, 8, 10, 12)


def tail_path(vertices: Array):
    """Project the scales and spines onto the same centreline as the skin."""
    path = np.array(CURVE)[:, :3]
    best = np.full(len(vertices), np.inf)
    coord = np.zeros(len(vertices))
    for i, d in enumerate(np.diff(path, axis=0)):
        offset = vertices - path[i]
        t = np.clip((offset @ d) / (d @ d), 0, 1)
        dist = np.sum((offset - t[:, None] * d) ** 2, axis=1)
        coord = np.where(dist < best, i + t, coord)
        best = np.minimum(dist, best)
    return coord


def skin(group: str, vertices: Array, joints: dict[str, int]):
    """Adjacent bones share a smooth transition. Matching seams use the same weight field."""
    x, y, z = vertices.T
    side = "L" if x.mean() > 0 else "R"
    u = abs(x)

    def pair(first, second=None, weight=0):
        ids = np.zeros((len(x), 4), np.uint8)
        weights = np.zeros((len(x), 4), np.uint16)
        ids[:, 0] = joints[first]
        if second:
            ids[:, 1] = joints[second]
            weights[:, 1] = np.rint(65535 * weight)
        weights[:, 0] = 65535 - weights[:, 1]
        return ids, weights

    def chain(names, factors):
        ids, weights = pair(names[0])
        for a, b, value in zip(names, names[1:], factors):
            mask = value > 0
            ids[mask, 0] = joints[a]
            ids[mask, 1] = joints[b]
            weights[mask, 1] = np.rint(65535 * value[mask])
        weights[:, 0] = 65535 - weights[:, 1]
        return ids, weights

    if group in {"Face", "Eyes", "Eyelids", "Hair", "Horns", "Pearl knot"}:
        return pair("Head")
    if group == "Ears":
        return pair("Head", f"Ear.{side}", smooth(165, 240, u))
    if group == "Tassel":
        return chain(["Head", "Pendant", "Tassel"], [smooth(547, 570, y), smooth(660, 697, y)])
    if group == "Parting":
        return pair("Head", "Crest", smooth(286, 203, y))
    if group == "Fringe":
        lock = smooth(615, 853, y)
        bangs = smooth(398, 619, y) * smooth(149, 58, u)
        ids, weights = pair("Head", f"Lock.{side}", lock)
        ids[:, 2] = joints["Bangs"]
        weights[:, 2] = np.rint(weights[:, 0] * bangs)
        weights[:, 0] -= weights[:, 2]
        return ids, weights
    if group in {"Back hair", "Underlayer"}:
        # Anchor the shoulder section to the chest, then let the free ends trail behind.
        ids, weights = chain(
            ["Head", "Chest", "Hair", "Ends"],
            [smooth(766, 881, y), smooth(1240, 1550, y), smooth(1600, 2060, y)],
        )
        # Strands resting against a wing lift with the proximal spar.
        contact = smooth(910, 1085, y) * smooth(1580, 1450, y) * smooth(182, 306, u) * smooth(-200, -305, z)
        ids[:, 2] = np.where(x > 0, joints["Wing.L"], joints["Wing.R"])
        weights[:, 2] = np.rint(contact * 65535)
        # Split the remaining integer weight so rounding cannot underflow the head slot.
        remaining = 65535 - weights[:, 2]
        weights[:, 1] = np.rint(remaining * (weights[:, 1] / 65535.0))
        weights[:, 0] = remaining - weights[:, 1]
        return ids, weights
    if group in {"Silk", "Brooch", "Bodice embroidery", "Torso"}:
        return pair("Root", "Chest", smooth(1840, 1170, y))
    if group == "Arms":
        return chain(["Head", "Chest", f"Arm.{side}"], [smooth(695, 805, y), smooth(988, 1140, y)])
    if group in {"Hands", "Bracelets"}:
        return pair(f"Arm.{side}", f"Wrist.{side}", smooth(1885, 1993, y))
    if group in {"Sleeves", "Sleeve knots", "Sleeve pendants", "Armlets"}:
        return pair(f"Arm.{side}", f"Sleeve.{side}", smooth(1650, 2510, y))
    if group == "Wings":
        return chain(
            [f"Wing.{side}", f"Elbow.{side}", f"Fan.{side}"], [smooth(510, 661, u), smooth(724, 932, u)]
        )
    if group == "Tail":
        path = tail_path(vertices)
        return chain(
            ["Root"] + [f"Tail.{j + 1}" for j in range(len(TAIL_JOINTS))],
            [smooth(i - 0.91, i + 0.91, path) for i in TAIL_JOINTS],
        )
    return None
