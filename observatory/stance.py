"""Fit the skirt, legs and belt to a weight-bearing right hip before posing the chest."""

import numpy as np
from numpy import cos, sin

from export import UNIT
from mesh import GROUND, bell, smooth

MM = 1000 * UNIT
HIP = np.array([-49.0, -8.0, -10.0])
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


def drape(points):
    # The same displacement field carries the cut edge of the skirt, its
    # piping, the garter and the exposed leg. Positive X faces the lifted palm.
    x, h, z = points.T
    hip = smooth(140, 805, h) * smooth(1160, 832, h)
    waist = smooth(380, 790, h) * smooth(1115, 942, h)
    front = smooth(-165, 145, x)
    foot = smooth(460, 137, h)
    angle = np.deg2rad((front * 6 - 6) * foot - 6.3 * waist)
    cx = (front * 111 - 61) * foot
    cz = (front * 120 + 2) * foot
    dx = (x - cx) * (cos(angle) - 1) + (z - cz) * sin(angle)
    dz = (z - cz) * (cos(angle) - 1) - (x - cx) * sin(angle)
    step = bell(h, 455, 204) * smooth(790, 620, h)
    dx += hip * HIP[0] + foot * (front * 12 - 7) + 6 * front * step
    dz += hip * HIP[2] + foot * (front * 38 - 14) + (34 * front + 3) * step
    # Lift the supporting hip. Keep the tips of the two shoes on the ground.
    dh = HIP[1] * hip - 0.106 * x * waist - 8 * front * step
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
        elif group in LOWER_BODY:
            drawing = studio.vertices(ob)
            drawing[:, 1] = GROUND - drawing[:, 1]
            posed = drape(drawing * MM) / MM
            posed[:, 1] = GROUND - posed[:, 1]
            set_points(ob, posed)
