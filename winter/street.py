"""An old trading street at dawn, seen past a covered fruit stall."""

import numpy as np
from numpy import cos, pi, sin
from scenery import SetPiece, material, paint
from studio import collection

from mesh import bell, mix, smooth, xyz

DARK = "242137"
BARK = "4b3643"
BRASS = "d5a063"
TILE = "556379"
FROST = "bbcde5"


def lantern(batch, x, y, z, r=0.125):
    center = np.array([x, y, z])
    u = np.arange(48)[None, :] * 2 * pi / 48
    t = np.linspace(-1.0, 1.0, 34)[:, None]
    distance = r * (1 - 0.63 * t**2 + 0.021 * cos(t * 10 * pi) + 0.023 * sin(12 * u))
    glow = (1 - 0.84 * np.abs(t) ** 2) * (0.86 + 0.12 * cos(t * 10 * pi)) * (0.86 + 0.15 * cos(12 * u))
    tones = mix(paint("771b23"), [1.74, 0.227, 0.052], glow)
    batch.grid(center + xyz(distance * sin(u), -distance * cos(u), 1.16 * r * t), tones, loop=True)
    for side in (-1, 1):
        origin = center + [0, 0, 1.13 * r * side]
        batch.spindle(
            origin,
            np.array([[-0.084, 0.5], [-0.077, 0.53], [0.097, 0.53], [0.107, 0.45]]) * r,
            "753824",
            24,
        )
        batch.spindle(origin, np.array([[-0.023, 0.54], [0.024, 0.54]]) * r, BRASS, 24)
    batch.rod(center + [0, 0, r], center + [0, 0, 2.78 * r], r * 0.046, BARK)
    batch.rod(center - [0, 0, r], center - [0, 0, 1.69 * r], r * 0.047, BRASS)
    batch.ellipse(center - [0, 0, 1.52 * r], np.array([0.115, 0.115, 0.132]) * r, BRASS)
    batch.spindle(
        center, np.array([[-2.24, 0.147], [-2.18, 0.144], [-1.69, 0.098], [-1.61, 0.044]]) * r, "b7332f"
    )


def shop(batch, light, x, y, width, storey, rng):
    # The local Y axis recedes down the street. Windows face the centre of the lane.
    v = 1 if x < 0 else -1
    timber = rng.choice(["422e3c", "372936", "393344"])
    wall = rng.choice(["6c7282", "858698", "6f7181", "636f7e"])
    beam = rng.choice(["613844", "45415b", "85474c"])
    w = width

    def block(dx, dy, h, a, b, c, color):
        batch.box([x + v * dx, y + dy, h], [a, b, c], color)

    block(-0.68, 0, 2.12, 1.44, w, 4.35, wall)
    block(0.04, 0, 1.134, 0.09, w, 2.23, "353349")
    block(0.134, 0, 0.23, 0.145, w, 0.51, "55556a")
    block(0.176, 0, 0.49, 0.163, w, 0.06, TILE)
    for h, span in [(2.05, 0.09), (2.38, 0.37), (2.66, 0.086)]:
        block(0.15, 0, h, 0.185, w, span, beam)
    for i in (-1, 1):
        block(0.185, i * (w / 2 - 0.092), 1.19, 0.247, 0.23, 2.46, timber)
        block(0.19, i * (w / 2 - 0.092), 0.31, 0.31, 0.3, 0.54, TILE)
        block(0.39, i * (w / 2 - 0.092), 2.26, 0.51, 0.22, 0.14, timber)
    board = rng.choice(["602638", "263a50", "563039"])
    block(0.336, 0, 2.334, 0.088, w * 0.67, 0.425, board)
    for z in [2.132, 2.53]:
        block(0.392, 0, z, 0.022, w * 0.67, 0.024, BRASS)
    for dy in [-1, 1]:
        block(0.388, dy * w * 0.327, 2.33, 0.026, 0.021, 0.404, BRASS)
        for j in [-1, 1]:
            batch.beam(
                (x + v * 0.398, y + dy * w * 0.27, 2.421),
                (x + v * 0.398, y + dy * w * 0.27 + j * 0.08, 2.33),
                0.016,
                "deac78",
            )
            batch.beam(
                (x + v * 0.398, y + dy * w * 0.27, 2.239),
                (x + v * 0.398, y + dy * w * 0.27 + j * 0.08, 2.33),
                0.016,
                "deac78",
            )
    for level in (1.24, 3.31):
        room = 1.0 if level < 2 else 0.718
        dx = 0.112 if level < 2 else 0.059
        bays = 5 if level < 2 else 4
        for i in range(bays):
            u = w * 0.86 / bays
            dy = u * (i - 0.5 * (bays - 1))
            tint = rng.choice(["d98458", "534651", "815253", "5a596b", "4d4555"]) if level < 2 else "45536c"
            if level < 2 and i == 2:
                tint = "252539"
            block(dx, dy, level, 0.06, u - 0.04, 1.358 * room, tint)
            for j in (-1, 1):
                block(dx + 0.064, dy + j * 0.5 * u, level, 0.064, 0.064, 1.48 * room, timber)
                block(dx + 0.054, dy, level + j * 0.419 * room, 0.08, u, 0.049, timber)
                block(dx + 0.053, dy + j * 0.242 * u, level, 0.058, 0.022, 1.31 * room, timber)
            for h in (-0.716, -0.168, 0.322, 0.712):
                block(dx + 0.043, dy, level + h * room, 0.09, u, 0.033, timber)
            if level < 2 and rng.random() < 0.56:
                # Leave the two windows directly behind the wave unlit so
                # a bright disk never becomes part of the finger silhouette.
                if x < 0 and 8.4 < y + dy < 12:
                    continue
                light.ellipse(
                    (x + v * 0.225, y + dy, level + 0.078), (0.032, 0.041, 0.079), [3.56, 1.316, 0.389]
                )
    # Snow caps along the roof, small icicles and brackets in the shade.
    for h in (2.725, 4.255):
        block(0.365, 0, h, 0.87, w + 0.11, 0.137, timber)
        block(0.36, 0, h + 0.097, 0.966, w + 0.13, 0.172, FROST)
        for j in range(26):
            dy = w * ((j + 0.5) / 26 - 0.5)
            height = h + 0.064 + 0.102 * (2 * dy / w) ** 6
            batch.ellipse(
                (x + v * 0.796, y + dy, height),
                (0.092, 0.183, 0.068 + rng.random() * 0.044),
                FROST,
                n=7,
                rows=5,
            )
            block(0.54, dy, h - 0.117, 0.42, 0.063, 0.124, beam)
            if rng.random() < 0.41:
                length = rng.uniform(0.06, 0.304)
                batch.spindle(
                    (x + v * 0.805, y + dy, height - 0.023),
                    [(-length, 0.002), (-0.025, 0.036), (0.016, 0.046)],
                    "acc1db",
                    6,
                )
    if storey % 3 != 1:
        lantern(light, x + v * 0.57, y - 0.34 * w, 1.97, 0.175)
        lantern(light, x + v * 0.57, y + 0.34 * w, 1.97, 0.175)
    else:
        block(0.484, 0, 2.077, 0.92, w - 0.236, 0.076, board)
        block(0.936, 0, 1.987, 0.049, w - 0.264, 0.21, board)
        block(0.958, 0, 1.92, 0.014, w - 0.294, 0.024, BRASS)
        for i in [-1, 1]:
            block(0.918, i * (w * 0.5 - 0.24), 0.956, 0.068, 0.065, 1.912, timber)
    for _ in range(5):
        dy = rng.uniform(-w / 2, w / 2)
        batch.ellipse((x + v * 0.271, y + dy, 0.03), (0.52, 0.7, 0.186), FROST, n=8, rows=5)
    chimney = [x - v * 0.387, y + 0.324 * w, 4.49]
    batch.box(chimney, [0.338, 0.368, 1.029], wall)
    batch.box(np.array(chimney) + [0, 0, 0.55], [0.473, 0.478, 0.129], FROST)


def tree(batch, x, y, rng):
    bark = "495068"

    def branch(p, d, r, k):
        q = p + d
        batch.rod(p, q, r, bark, 6)
        if k <= 0:
            return
        for sign in (-1, 1):
            theta = rng.uniform(-1.3, 1.3)
            f = sign * np.linalg.norm(d) * rng.uniform(0.19, 0.51)
            v = d * 0.68 + [cos(theta) * f, sin(theta) * f, rng.uniform(-0.095, 0.082)]
            branch(q, v, r * 0.685, k - 1)

    branch(np.array([x, y, 0.0]), np.array([0.066, 0.15, 1.736]), 0.069, 6)
    batch.ellipse([x, y, 0.03], [0.718, 0.541, 0.176], FROST)


def horizon(col):
    # A low sun in a cold, peach-coloured haze.
    bg = SetPiece()
    x = np.linspace(-1.38, 1.45, 288)[None, :]
    y = np.linspace(-0.53, 0.81, 202)[:, None]
    radius = np.hypot(x - 0.254, y - 0.053)
    color = mix([0.567, 0.674, 0.824], [0.264, 0.511, 0.939], smooth(-0.02, 0.388, y))
    color = color + bell(radius, 0, 0.078)[..., None] * [0.539, 0.271, 0.165]
    color += bell(radius, 0, 0.011)[..., None] * [6.0, 2.9, 1.6]
    bg.grid(xyz(x * 35, 35, y * 35 + 1.36), color)
    for k, tone in enumerate(["c5d1e4", "afc1d8", "98b0cf"]):
        f = np.linspace(-1, 1.1, 210)
        altitude = (
            2.41
            - 0.47 * k
            + 0.53 * cos(f * 26 + k * 2.14)
            + 0.12 * cos(108 * f - k * 1.34)
            + 0.031 * sin(812 * f)
        )
        bg.grid(xyz(f * 29, 31 - k, np.stack([-2 * np.ones_like(f), altitude])), tone)
    bg.build(col, "Dawn", material("Apricot sky"))
    ground = SetPiece()
    x = np.linspace(-11.0, 15.0, 88)[None, :]
    y = np.linspace(-6.0, 32.0, 148)[:, None]
    shadow = bell(x, 0.391 * y - 1.61, 1.62) * 0.704 + 0.26 * (sin(0.69 * y - 0.57 * x) > 0.52)
    snow = mix(paint("d9e6f8"), paint("7794c0"), shadow)
    ground.grid(xyz(x, y, 0.009 * sin(3 * y + 4 * x)), snow)
    ground.build(col, "Snowpack", material("Powder", mist=0.66, texture=2.5))


def street():
    col = collection("Dawn market")
    horizon(col)
    town = SetPiece()
    lighting = SetPiece()
    rng = np.random.default_rng(4712)
    for side in (-1, 1):
        y = 0.846 if side == -1 else 2.02
        for i in range(7):
            width = rng.uniform(3.61, 4.49)
            shop(town, lighting, side * 3.29, y + 0.5 * width, width, i, rng)
            y += width + 0.16
    for k in range(6):
        tree(town, (-1 if k % 2 == 0 else 1) * 1.916, 5.17 + k * 4.05, rng)
    for i in range(8):
        y = 3.36 + 3.56 * i
        t = np.linspace(0, 1, 32)
        string = xyz((t - 0.5) * 5.67, y + 1.4 * t, 2.81 - 0.61 * sin(pi * t))
        for j, p in enumerate(string[1:]):
            town.rod(string[j], p, 0.014, DARK, 5)
            if j % 2 == 1:
                lighting.ellipse(p, [0.036, 0.036, 0.052], [4.45, 2.398, 0.869], n=7, rows=5)
    for geometry, name, shade in [
        (town, "Covered shopfronts", material("Lacquer, tile and stone", mist=0.63, texture=4.52)),
        (lighting, "Lanterns across the lane", material("Rice paper lights", mist=0.73)),
    ]:
        obj = geometry.build(col, name, shade)
        obj.rotation_euler.z = -0.373
    return col


def awning(col):
    stall = SetPiece()
    left, right = -1.38, 1.897
    for x in (left, right):
        stall.rod([x, 1.89, 0], [x, 1.89, 2.18], 0.036, "32222a", 18)
        stall.beam([x, 1.89, 1.506], [x - 0.47 * np.sign(x), 1.89, 1.93], 0.0178, BARK)
        stall.rod([x, 1.89, 1.824], [x, 1.89, 1.889], 0.042, BRASS)
        for j in range(7):
            y = 1.516 + 0.009 * j
            stall.rod([x, 1.89, y], [x, 1.89, y + 0.007], 0.041, "694335")
    stall.rod([-1.68, 1.89, 1.916], [2.18, 1.89, 1.916], 0.025, BARK, 14)
    stall.rod([-1.67, 1.89, 1.96], [2.18, 1.89, 1.96], 0.016, DARK)
    u = np.linspace(-1.63, 2.18, 316)[None, :]
    t = np.linspace(0.0, 1.0, 44)[:, None]
    ripple = sin(22 * u + 0.7 * t) + 0.45 * sin(44 * u - 0.3 * t) + 0.17 * cos(95 * u)
    height = 2.55 - 0.578 * t - 0.18 * sin(pi * t) + 0.018 * ripple
    sheet = xyz(u, -0.21 + 2.128 * t, height)
    stall.grid(sheet, mix(paint("1e2336"), paint("363351"), 0.58 + 0.29 * ripple))
    sag = 0.117 + 0.11 * np.abs(sin(4.86 * u - 1.03)) + 0.025 * ripple
    sag += 0.093 * smooth(0.12, 1.04, abs(u))
    frill = sheet[-1] + xyz(0.014 * sin(19 * u) * t, 0.053 * t + 0.032 * ripple * t, -t * sag)
    shade = 0.1 + 0.36 * (ripple + 0.36) + 0.21 * cos(9 * u + t * 3.5)
    stripe = bell(t, 0.92, 0.026) + 0.67 * bell(t, 0.84, 0.018)
    cloth = mix(paint("272339"), paint("47435a"), shade)
    stall.grid(frill, mix(cloth, paint("a57552"), stripe))
    for j in range(8):
        x = left + (right - left) * j / 7
        stall.rod([x, -0.37, 2.52], [x, 1.91, 1.905], 0.014, "423344")
    stall.build(col, "Indigo awning", material("Faded canvas", texture=16.0, light=0.043))
    light = SetPiece()
    for x, y, z, r in [
        (-0.887, 1.848, 1.573, 0.116),
        (1.162, 1.921, 1.677, 0.112),
        (1.73, 1.12, 1.449, 0.14),
        (-1.348, 1.916, 1.409, 0.159),
    ]:
        lantern(light, x, y, z, r)
    light.build(col, "Paper lanterns", material("Persimmon and gold"))


def fruit(col):
    rng = np.random.default_rng(3141)
    market = SetPiece()
    berries = SetPiece()
    candy = SetPiece()
    for side in (1, -1):
        c = np.array([side * 0.672, -0.319, 0.962])
        market.box(c, [0.673, 0.573, 0.095], "613844")
        for i in (-1, 1):
            market.box(c + [0.337 * i, 0, 0.106], [0.027, 0.576, 0.14], BARK)
            market.box(c + [0, 0.279 * i, 0.106], [0.685, 0.029, 0.14], "874433")
            market.box(c + [0, 0.28 * i, 0.173], [0.699, 0.036, 0.012], "a16d44")
        for row in range(7):
            for j in range(8):
                h = 0.153 + 0.031 * rng.random() + 0.036 * sin(pi * j / 7) * sin(pi * row / 7)
                p = c + np.array([(j - 3.5) * 0.08, (row - 3) * 0.081, h]) + rng.normal(0, 0.004, 3)
                size = 0.036 + 0.007 * rng.random()
                berry = paint(rng.choice(["72212b", "69232c", "49112d", "481331", "792331"]))
                rim = np.linspace(0.396, 1.0, 12)[:, None, None]
                berries.ellipse(p, [size, size, size * 0.93], berry * rim, n=15, rows=12)
                market.rod(p + [0, 0, size * 0.83], p + [0.009, 0, size * 1.29], 0.00247, DARK, 6)
    for x, y, z, tilt in [
        (-0.364, -0.42, 1.42, 0.073),
        (-0.425, -0.431, 1.39, -0.148),
        (0.473, -0.341, 1.526, 0.16),
        (0.563, -0.365, 1.463, 0.249),
        (0.662, -0.42, 1.406, 0.387),
    ]:
        axis = np.array([tilt, -0.018, 0.998])
        end = np.array([x, y, z])
        market.rod(end - axis * 0.358, end, 0.00264, "93583f")
        for h in range(5):
            p = end - axis * (0.033 + h * 0.045) + rng.normal(0, 0.0014, 3)
            top = p + [0.003, -0.022, 0.001]
            candy.ellipse(p, [0.023, 0.022, 0.0245], paint("ad1620") * rng.uniform(0.61, 0.95), n=16)
            candy.ellipse(top + [-0.009, 0.005, 0.011], [0.004, 0.001, 0.003], [1.52, 0.85, 0.51])
    market.build(col, "Stall and fruit stems", material("Pear wood", light=0.14, texture=23.0))
    berries.build(col, "Apples", material("Russet apples", shine=0.0036, light=0.28, texture=49.0))
    candy.build(col, "Candied hawthorn", material("Toffee", shine=0.41, light=0.25))
