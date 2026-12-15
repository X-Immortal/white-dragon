"""Anatomical joints and weights for the existing quad meshes, in eye-centred Y-up units."""

from dataclasses import dataclass
from itertools import pairwise

import numpy as np

import rig
from arms import arm
from mesh import smooth, unit

FLIP = np.diag([-1.0, 1.0, 1.0])
LEFT = np.eye(3)
SIDES = (("L", LEFT), ("R", FLIP))
UP = np.array([0.0, 1.0, 0.0])
FORWARD = np.array([0.0, 0.0, 1.0])
SHOULDER = np.array([245.0, -370.0, 18.0])
ELBOW = np.array([446.0, -858.0, -38.0])
WRIST = np.array([716.0, -1336.0, -45.0])
CLAVICLE = np.array([51.0, -325.0, 21.0])
BANGLE = arm(-1.14, 1943, 11) * [1, -1, 1] + [0, 600, 0]
KNOT = BANGLE + [-10, -62, 6]


def axes(direction, palm):
    y = unit(np.asarray(direction))
    x = unit(np.cross(y, palm))
    return np.column_stack((x, y, np.cross(x, y)))


HAND = axes([0.563, -0.824, 0.018], [-0.50, -0.34, -0.84])
# Knuckle, proximal joint, distal joint, fingertip. Coordinates are measured
# along the sculpted centreline, with positive depth towards the palm.
DIGITS = {
    "Index": [(-46, 149, 2), (-49, 214, 1), (-50, 254, 5), (-49, 288, 11)],
    "Middle": [(-14, 154, -2), (-15, 224, 0), (-15, 267, 6), (-14, 304, 15)],
    "Ring": [(17, 147, -1), (19, 213, 2), (20, 254, 10), (20, 288, 20)],
    "Little": [(46, 132, 5), (50, 189, 9), (53, 222, 15), (54, 252, 23)],
    "Thumb": [(-38, 53, 8), (-91, 120, 29), (-108, 157, 37), (-113, 191, 45)],
}


@dataclass
class Joint:
    parent: str | None
    head: np.ndarray
    tip: np.ndarray


def bones():
    joints = {}
    for j in rig.skeleton():
        h = np.array(j.pivot) * [1, -1, 1] + [0, 600, 0]
        joints[j.name] = Joint(j.parent, h, h + UP * 110)

    def add(name, parent, h, tip):
        joints[name] = Joint(parent, np.array(h), np.array(tip))

    for name, tip in {
        "Root": [0, -2980, 0],
        "Chest": [0, -325, 0],
        "Head": [0, 263, -2],
        "Pendant": joints["Tassel"].head,
        "Tassel": [285, -195, -65],
        "Hair": joints["Ends"].head,
        "Ends": [0, -1820, -386],
        "Crest": [20, 386, 181],
        "Bangs": [0, 15, 210],
    }.items():
        joints[name].tip = np.asarray(tip)
    for i in range(1, 5):
        joints[f"Tail.{i}"].tip = joints[f"Tail.{i + 1}"].head
    joints["Tail.5"].tip = np.array([100, -3650, -682])
    for side, mirror in SIDES:

        def bone(name, parent, h, tip, side=side, mirror=mirror):
            add(name + "." + side, parent, mirror @ h, mirror @ tip)

        bone("Clavicle", "Chest", CLAVICLE, SHOULDER)
        bone("Arm", "Clavicle." + side, SHOULDER, ELBOW)
        bone("Forearm", "Arm." + side, ELBOW, WRIST)
        bone("Radius", "Forearm." + side, ELBOW, WRIST)
        bone("Wrist", "Radius." + side, WRIST, WRIST + HAND[:, 1] * 146)
        bone("Charm", "Radius." + side, BANGLE, KNOT)
        bone("CharmSilk", "Charm." + side, KNOT, KNOT + [-4, -76, 6])
        bone("Chain", "Arm." + side, [357, -613, 121], [377, -674, 130])
        bone("Fringe", "Chain." + side, [377, -674, 130], [386, -775, 144])
        bone("Sleeve", "Arm." + side, ELBOW, ELBOW - UP * 1010)
        bone("Train", "Sleeve." + side, ELBOW - UP * 1010, ELBOW - UP * 2044)
        bone("Ear", "Head", [163, -7, -29], [347, 8, -65])
        for name, parent in [("Elbow", "Wing"), ("Fan", "Elbow")]:
            joints[parent + "." + side].tip = joints[name + "." + side].head
        joints["Fan." + side].tip = mirror @ [1395, -977, -1110]
        joints["Lock." + side].tip = mirror @ [185, -369, 215]
        for digit, knots in DIGITS.items():
            points = WRIST + np.array(knots) @ HAND.T
            parent = "Wrist." + side
            for i, (a, b) in enumerate(pairwise(points)):
                name = f"{digit}.{i + 1}"
                bone(name, parent, a, b)
                parent = name + "." + side
    return joints


def hand_weights(pos, edges):
    local = (pos - WRIST) @ HAND
    u, t, d = local.T
    # Distinguish the thumb from the forefinger even where their centres
    # project to the same distance from the wrist.
    dist = []
    for path in DIGITS.values():
        center = np.array(path)
        x = np.interp(t, center[:, 1], center[:, 0])
        z = np.interp(t, center[:, 1], center[:, 2])
        dist.append((x - u) ** 2 + 0.42 * (z - d) ** 2)
    digit = np.argmin(dist, axis=0)
    weights = {"Wrist": np.ones(len(t))}
    for i, (name, knots) in enumerate(DIGITS.items()):
        thumb = name == "Thumb"
        if thumb:
            a = smooth(24, 94, t) * smooth(-25, -76, u)
        else:
            a = smooth(knots[0][1] - 27, knots[0][1] + 20, t)
        a *= digit == i
        b = smooth(knots[1][1] - 20, knots[1][1] + 20, t)
        c = smooth(knots[2][1] - 13, knots[2][1] + 14, t)
        weights["Wrist"] -= a
        weights[name + ".1"] = a * (1 - b)
        weights[name + ".2"] = a * b * (1 - c)
        weights[name + ".3"] = a * b * c
    if edges is None:
        return weights

    # Relax weights along mesh edges, keeping facing fingers independent.
    p, q = np.concatenate((edges, edges[:, ::-1])).T
    scale = 1 / np.linalg.norm(pos[q] - pos[p], axis=1)
    influence = scale / np.bincount(p, weights=scale)[p]

    def blend(amount, steps):
        mask = amount[p] > 0
        targets, indices = np.unique(p[mask], return_inverse=True)
        neighbours, factors = q[mask], influence[mask]
        amount = amount[targets]
        for values in weights.values():
            if not values[neighbours].any():
                continue
            for _ in range(steps):
                near = np.bincount(indices, weights=values[neighbours] * factors)
                values[targets] += amount * (near - values[targets])

    blend(0.66 * smooth(210, 153, t), 72)
    # Let the skin between the thumb and index finger stretch across a wider area.
    web = smooth(-25, -54, u) * smooth(-124, -87, u)
    blend(0.84 * web * smooth(55, 90, t) * smooth(168, 130, t), 800)
    blend(0.72 * smooth(95, 142, t) * smooth(208, 167, t), 120)
    return weights


def weights(group, points, hand_edges=None):
    x, y, z = points.T
    side = "L" if x.mean() > 0 else "R"
    pos = np.column_stack([abs(x), 600 - y, z])
    down = unit(WRIST - ELBOW)
    fore_pos = (pos - ELBOW) @ down

    def paired(data):
        return {k + "." + side: v for k, v in data.items()}

    if group == "Hands":
        return paired(hand_weights(pos, hand_edges))
    if group == "Bracelets":
        if y.min() > 2025:
            return paired({"CharmSilk": 1.0})
        return paired({"Charm" if y.max() > 1990 else "Radius": 1.0})
    if group == "Sleeve pendants":
        if y.min() > 1273:
            return paired({"Fringe": 1.0})
        if y.min() > 1218:
            return paired({"Chain": 1.0})
        if y.max() > 1250:
            # Only the cord crosses the pivot below the second stone.
            free = smooth(1203, 1225, y)
            return paired({"Arm": 1 - free, "Chain": free})
        return paired({"Arm": 1.0})
    if group == "Winter" and y.max() < 1210:
        # Keep the fur ring round as the shoulder rolls under it.
        return paired({"Arm": 1.0})
    if group in {"Arms", "Winter"}:
        neck = smooth(799, 693, y)
        clav = smooth(793, 939, y) * smooth(77, 240, abs(x))
        upper = smooth(953, 1148, y) if group == "Arms" else np.ones_like(y)
        hinge = smooth(-112, 119, fore_pos)
        twist = smooth(21, 448, fore_pos)
        wrist = 0.76 * smooth(504, 571, fore_pos)
        return {
            "Head": neck,
            "Chest": (1 - clav) * (1 - upper) - neck,
            **paired(
                {
                    "Clavicle": clav * (1 - upper),
                    "Arm": upper * (1 - hinge),
                    "Forearm": hinge * (1 - twist),
                    "Radius": hinge * twist - wrist,
                    "Wrist": wrist,
                }
            ),
        }
    if group in {"Sleeves", "Sleeve knots"}:
        hang = smooth(1350, 1715, y)
        fall = smooth(2170, 2945, y)
        return paired({"Arm": 1 - hang, "Sleeve": hang * (1 - fall), "Train": fall})
    if group == "Oral":
        return {"Head": 1.0}
    typical = {j.name: i for i, j in enumerate(REST)}
    skin = rig.skin(group, points, typical)
    if skin is None:
        return {"Root": 1.0}
    ids, w = skin
    return {REST[k].name: np.where(ids == k, w / 65535.0, 0).sum(1) for k in np.unique(ids[w > 0])}


REST = rig.skeleton()
