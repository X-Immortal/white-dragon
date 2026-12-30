"""Fit the resting proportions of the arms, torso, skirt and legs."""

import numpy as np
from movement import LOWER, UPPER
from numpy import cos, sin

from export import UNIT
from mesh import GROUND, bell, smooth, unit

MM = 1000 * UNIT
# Lengthen the spans between the armlet, elbow and wrist. The bracelet
# sits on the forearm, just above the moving joint.
ELBOW_SHIFT = 0.245 * UPPER
WRIST_SHIFT = ELBOW_SHIFT + 0.205 * LOWER
BRACELET_SHIFT = WRIST_SHIFT - 19 * unit(LOWER)
HIP = np.array([-15.0, -3.0, 19.0])
LOWER_BODY = {
    "Anklets",
    "Bodice embroidery",
    "Brooch",
    "Garter",
    "Girdle pendants",
    "Hem knots",
    "Legs",
    "Sash",
    "Shoes",
    "Shoe ornaments",
    "Silk",
    "Skirt",
    "Torso",
}


def fit_arm(drawing, group):
    # Keep the original elbow and wrist cross sections. The extra length
    # is distributed along the shafts, without scaling fingers or jewellery.
    if group == "Arms":
        height = drawing[:, 1, None]
        shift = np.clip((height - 1237) / (1410 - 1237), 0, 1) * ELBOW_SHIFT
        shift += np.clip((height - 1510) / (1860 - 1510), 0, 1) * (WRIST_SHIFT - ELBOW_SHIFT)
    else:
        shift = BRACELET_SHIFT if group == "Bracelets" else WRIST_SHIFT
    side = np.sign(drawing[:, 0])
    return drawing + shift * np.column_stack((side, -np.ones_like(side), np.ones_like(side)))


def drape(points, *, pendants=False):
    # The same displacement field carries the cut edge of the skirt, its
    # piping, the garter and the exposed leg. Positive X faces the lifted palm.
    x, h, z = points.T
    hip = smooth(140, 805, h) * smooth(1160, 832, h)
    waist = smooth(380, 790, h) * smooth(1115, 942, h)
    front = smooth(-165, 145, x)
    foot = smooth(460, 137, h)
    angle = np.deg2rad((front * 6 - 6) * foot - 2.4 * waist)
    if pendants:
        # The outer tassels hang forward over the skirt, clear of the wrists.
        fall = smooth(930, 868, h) * smooth(72, 119, abs(x))
        angle -= np.sign(x) * np.deg2rad(7) * fall
    cx = (front * 111 - 61) * foot
    cz = (front * 120 + 2) * foot
    dx = (x - cx) * (cos(angle) - 1) + (z - cz) * sin(angle)
    dz = (z - cz) * (cos(angle) - 1) - (x - cx) * sin(angle)
    step = bell(h, 455, 204) * smooth(790, 620, h)
    dx += hip * HIP[0] + foot * (front * 12 - 7) + 6 * front * step
    dz += hip * HIP[2] + foot * (front * 19 - 14) + (19 * front + 3) * step
    # Lift the supporting hip. Keep the tips of the two shoes on the ground.
    dh = HIP[1] * hip - 0.035 * x * waist - 5 * front * step
    return points + np.column_stack([dx, dh, dz])


def settle(scene):
    import studio
    from portrait import set_points

    for ob in scene.objects:
        if ob.type != "MESH":
            continue
        group = ob.users_collection[0].name
        if group == "Tail":
            ob.location = np.array(ob.location) + (HIP * 0.001)[[0, 2, 1]] * [1, -1, 1]
        elif group in {"Arms", "Hands", "Bracelets"}:
            set_points(ob, fit_arm(studio.vertices(ob), group))
        elif group in LOWER_BODY:
            drawing = studio.vertices(ob)
            drawing[:, 1] = GROUND - drawing[:, 1]
            posed = drape(drawing * MM, pendants=group == "Girdle pendants") / MM
            posed[:, 1] = GROUND - posed[:, 1]
            set_points(ob, posed)
