"""Weight-bearing leg, trailing leg and arched pumps with fitted toplines."""

import numpy as np
from numpy import cos, sin

from mesh import GROUND, Finish, Sculpture, angles, bell, mix, profile, samples, smooth, xyz

# Height, centre in the frontal and side projections, half width, half depth.
SUPPORT = [
    (1840, -137, 54, 123, 153),
    (2010, -157, 87, 142, 175),
    (2200, -176, 118, 133, 159),
    (2338, -180, 143, 126, 147),
    (2480, -184, 167, 112, 128),
    (2628, -181, 198, 96, 107),
    (2753, -176, 216, 82, 91),
    (2825, -175, 224, 79, 86),
    (2884, -176, 218, 81, 85),
    (2949, -178, 207, 77, 80),
    (3058, -184, 187, 91, 96),
    (3164, -188, 176, 96, 103),
    (3261, -188, 180, 90, 96),
    (3408, -181, 204, 76, 83),
    (3574, -170, 241, 61, 69),
    (3705, -161, 270, 54, 61),
    (3876, -151, 302, 51, 57),
    (3959, -146, 316, 54, 61),
    (4014, -143, 327, 56, 63),
]
TRAIL = [
    (1840, 138, 36, 123, 150),
    (2005, 145, 19, 138, 168),
    (2149, 149, -8, 132, 159),
    (2352, 154, -29, 118, 139),
    (2592, 156, -38, 95, 108),
    (2745, 157, -41, 81, 90),
    (2825, 161, -36, 78, 85),
    (2880, 160, -39, 80, 83),
    (2946, 157, -52, 74, 81),
    (3075, 160, -81, 92, 96),
    (3183, 162, -89, 94, 99),
    (3308, 163, -77, 83, 91),
    (3454, 162, -51, 70, 78),
    (3610, 160, -22, 59, 66),
    (3702, 159, -8, 54, 60),
    (3875, 158, 10, 51, 57),
    (3959, 158, 22, 54, 61),
    (4014, 158, 28, 56, 63),
]


def shin(section, a, y, extra=0):
    x, z, w, d = np.moveaxis(profile(section, y), -1, 0)
    u = sin(a)
    v = cos(a)
    # A shallow hollow under the kneecap and the outer ankle bone.
    x = x + (w + extra + 4 * bell(y, 3982 + u * 16, 23) * u * u) * u
    z = (
        z
        + (d + extra) * v
        + 10 * bell(y, 2831, 54) * smooth(0.48, 1, v)
        - 4 * bell(y, 2925, 29) * smooth(0.5, 1, v)
    )
    return xyz(x, y, z)


def foot_basis(section):
    angle = 0.115 if section is SUPPORT else -0.315
    x, z = section[-1][1:3]
    return np.array([x, 0, z]), np.array(
        [[cos(angle), 0, -sin(angle)], [0, 1, 0], [sin(angle), 0, cos(angle)]]
    )


def sole(z, x):
    return (
        GROUND
        - 159 * smooth(264, -41, z)
        - 5 * smooth(286, 334, z)
        - 33 * (x / 90) ** 2 * smooth(7, 178, z)
    )


def shoe(model, section):
    origin, basis = foot_basis(section)
    a = angles(72)
    x, z = sin(a), cos(a)
    s = (1 + z) * 0.5
    rim = xyz(x * (68 + 9 * z), 4152 + 128 * s + 16 * x * x, 48 + 120 * z)
    t = samples(37)
    ankle = shin(section, a, 4014)
    v = t * t * (2.33 - 1.33 * t)
    foot = ankle + (rim @ basis + origin - ankle) * v[..., None]
    foot[..., 1] = 4014 + (rim[..., 1] - 4014) * t
    foot += xyz(-x * 3, 0, -9 * z + 11) @ basis * (4 * t * (1 - t))[..., None]
    skin = mix(
        "ffefe9",
        "e39998",
        0.14
        + 0.22 * bell(t, 0.98, 0.22)
        + 0.11 * bell(t, 0.0, 0.2)
        + 0.11 * smooth(0.07, 0.92, abs(x))
        + 0.12 * (1 - smooth(0.45, 1, z)),
    )
    model.surface("Instep", foot, skin, Finish.SKIN, loop=True)

    model.group = "Shoes"
    u = samples(34)
    ease = 1 - (1 - u) ** 2.34
    length = 114 + 219 * z
    spread = 94 - 16 * bell(z, -0.29, 0.34) + 13 * bell(z, -0.75, 0.24) - 53 * smooth(0.38, 1, z)
    width = x * spread
    outsole = xyz(width, sole(length, width + 3 * x) - 17, length)
    boat = rim + (outsole - rim) * ease[..., None]
    boat[..., 1] = rim[..., 1] + (outsole[..., 1] - rim[..., 1]) * (u * 0.35 + 0.65 * u**2.4)
    boat += xyz(x * 3, -2, z * 3)
    lining = origin + np.concatenate([rim, boat[:1]]) @ basis
    model.surface("Lining", lining, "ab8fb9", Finish.SILK, loop=True)
    pigment = mix(
        "fffbff",
        "b49ace",
        0.12 + 0.35 * bell(u, 0.95, 0.09) + 0.28 * bell(u, 0.021, 0.035) + 0.16 * bell(z, -0.18, 0.28),
    )
    model.surface("Satin pump", origin + boat @ basis, pigment, Finish.SILK, loop=True)
    for row, r, name, col in [
        (0, 3.1, "Topline", "876c9e"),
        (4, 1.6, "Braid", "dbc5e9"),
        (-1, 2.7, "Welt", "806e95"),
    ]:
        p = origin + boat[row] @ basis
        model.stroke(
            name,
            np.c_[np.vstack((p, p[0])), np.full(p.shape[0] + 1, r)],
            col,
            Finish.SILVER,
            n=8,
            steps=1,
            closed=True,
        )
    band = []
    for scale, h in [
        (1, 19),
        (1.012, 13),
        (1.005, 6),
        (0.971, 1),
        (0.913, 0),
        (0.76, 0),
        (0.58, 0),
        (0.44, 0),
        (0.25, 0),
        (0.12, 0),
        (0.002, 0),
    ]:
        d = (length - 114 + z * 3) * scale + 114
        band.append(xyz((width + 3 * x) * scale, sole(d, (width + 3 * x) * scale) - h, d)[0])
    band = np.array(band)
    color = mix("b5a4cb", "675877", smooth(0.06, 0.4, samples(len(band))))
    model.surface("Outsole", origin + band @ basis, color, Finish.SILVER, loop=True)
    heels = [
        (4215, 2, 3, -47),
        (4247, 51, 48, -46),
        (4265, 43, 40, -53),
        (4282, 31, 26, -60),
        (4314, 22, 17, -63),
        (4365, 15, 14, -65),
        (4396, 16, 14, -66),
        (4408, 16, 14, -66),
        (4408, 0.1, 0.1, -66),
    ]
    h, w, d, c = np.array(heels).T[:, :, None]
    heel = xyz(w * x, h, c + d * z)
    tint = mix("e9dff5", "564161", smooth(4388, 4400, h) + 0.38 * bell(h, 4272, 30))
    model.surface("Heel", origin + heel @ basis, tint, Finish.SILK, loop=True)


def legs(model: Sculpture):
    for section, side in [(SUPPORT, "R"), (TRAIL, "L")]:
        start = len(model.parts)
        model.group = "Legs"
        y = np.linspace(1840, 4014, 147)[:, None]
        a = angles(72)
        grid = shin(section, a, y)
        light = smooth(0.45, 1, cos(a))
        shade = 0.125 + 0.19 * bell(y, 2180, 345) + 0.15 * bell(y, 2855, 92) + 0.12 * bell(y, 3989, 49)
        color = mix("ffefe9", "e39998", shade + 0.11 * smooth(0.07, 0.92, abs(sin(a))) + 0.12 * (1 - light))
        gleam = bell(sin(a), -0.18, 0.23) * bell(y, 2835, 26) + 0.54 * bell(y, 3142, 172) * bell(
            sin(a), -0.23, 0.16
        )
        color = mix(color, "fffafa", 0.77 * gleam * light)
        model.surface("Leg", grid, color, Finish.SKIN, loop=True)
        shoe(model, section)
        for p in model.parts[start:]:
            p.name += " · " + side
