"""Cues for the practical lights, cursor, music and reflections."""

from math import cos, pi, sin, tau

import numpy as np
from acting import ease, hold, key
from light import GOLD, IVORY, LILAC, SKY, Lights
from shots import MID, cursor
from whale import BODY, journey


def trace(lights: Lights, t):
    """Project the leading stroke onto the animated spine."""
    anchor, size, rotation = journey(t)
    x = key(t, (31.84, -0.025), (33.3, 0.395), (35.76, 1.21))
    if x > 1.16:
        return
    h = np.array(BODY)
    high = np.interp(x, h[:, 0], h[:, 1])
    low = np.interp(x, h[:, 0], h[:, 2])
    width = np.interp(x, h[:, 0], h[:, 3])
    a = sin((x + 0.026) * 14.2) * 1.36
    z = width * cos(a)
    d = 1.92 * (t - 36.0) - 5.4 * (x - 0.9)
    y = (high + low) * 0.5 + (high - low) * 0.5 * sin(a)
    y += 0.095 * max(x, 0) ** 2.34 * sin(d) + 0.014 * cos(2.02 * t - 1.1 * x)
    z += 0.031 * x * x * sin(d * 0.77 + 0.6)
    v = rotation @ [x - 0.5, y, z]
    p = anchor + size * v[:2] * [1, -1] / (1.0 - 0.35 * v[2])
    if x < 0:
        p = MID + (p - MID) * ease(31.96, 32.17, t)
    f = ease(1.16, 1.04, x)
    lights.star(p, f * 40, IVORY, 0.18 * t)
    lights.sprites(*p, 140, 126, 0, 0, GOLD * 0.59 * f)
    lights.sprites(*p, 207, 5, 0, 0, IVORY * f)


def reflection(lights, t, x, y, scale):
    lights.sprites(x, y, 430 * scale, 65 * scale, 0, 0, SKY * 0.195)
    for i in range(3):
        f = (t * 0.52 + i / 3.0) % 1.0
        size = (183 + 379 * f) * scale
        lights.arc((x, y), (size, size * 0.128), IVORY * sin(pi * f) * 0.47, 1.0 + 1.3 * (1 - f))
    b = np.linspace(0.0, 1.0, 193)
    px = 156 * np.sin(b * 31671.0 + 0.31 * t) * (1.0 - b * 0.73) * scale
    py = 146 * b * scale + 6 * sin(2.91 * t)
    ray = (5.0 + 30 * np.sin(b * 4819) ** 2) * scale
    strength = ((1 - b) * (0.12 + 0.17 * np.sin(t * 2.74 + 783.0 * b) ** 2))[:, None]
    lights.sprites(x + px, y + py, ray, 1.8, 0, 0, strength * IVORY)


def spiral(lights, t, cam, front):
    a = hold(t, 16.03, 16.47, 19.23, 19.95)
    f = ease(15.87, 20.28, t)
    ms = np.linspace(0.0, 1.0, 406)
    az = ms * 5.1 + f * 13.71
    radius = 1387.0 - 302 * np.cos(2.0 * az + f * 2.0)
    points = np.column_stack([radius * np.cos(az), -4830 + 4058 * f + 1844 * ms, radius * np.sin(az)])
    q = (points - cam.center) @ cam.basis.T
    screen = cam.aim + (q[:, :2] * np.array([1080.0, -1080.0]) / cam.height) / (
        1.0 - q[:, 2:3] / cam.distance
    )
    sel = q[1:, 2] > 0 if front else q[1:, 2] <= 0
    s = ms[1:][sel]
    brightness = (s**2 * a)[:, None]
    lights.segments(screen[:-1][sel], screen[1:][sel], 2.28, IVORY * brightness)
    lights.segments(screen[:-1][sel], screen[1:][sel], 16.0, GOLD * brightness * 0.26)
    lights.sprites(
        *screen[1:][sel].T,
        5.0 + 3.0 * s,
        8.0 + 6.0 * s,
        0.0,
        1,
        brightness * SKY * (np.sin(s * 3271) ** 12)[:, None],
    )
    if sel[-1]:
        lights.star(screen[-1], 35 * a, IVORY)
        lights.sprites(*screen[-1], 162.0, 162.0, 0.0, 0, GOLD * a * 0.57)


def music(lights, t, volumes):
    strength = hold(t, 39.97, 40.39, 43.56, 44)
    origin = np.array([960.0, 507.0])
    radius = 387.0 - 47.0 * ease(40.0, 43.99, t)
    for r, c in [(radius, SKY), (radius + 6.0, LILAC), (radius + 139.0, IVORY), (radius + 151.0, GOLD)]:
        lights.arc(origin, r, c * 0.59 * strength, 1.31)
    theta = np.arange(240) * tau / 240.0
    unit = np.column_stack([np.cos(theta), np.sin(theta)])
    idx = (np.minimum(np.arange(240) % 60, 60 - np.arange(240) % 60) / 30) ** 2
    h = 12 + volumes[(idx * 63).astype(int)] * 48.0
    start = origin + unit * (radius + 16.0)
    end = start + unit * h[:, None]
    color = (SKY + (IVORY - SKY) * (0.5 + 0.5 * np.cos(2 * theta + t * 2.0))[:, None]) * strength
    lights.segments(start, end, 2.12, color)
    lights.sprites(*end.T, 2.65, 2.65, 0, 3, color * 1.12)
    for i in range(5):
        x = np.linspace(-1060, 1060, 320)
        y = 36 * (i - 2) + 176 * np.sin(0.005 * x - t * 2.17)
        lights.path(origin + np.column_stack([x, y]), 1.07, (SKY + LILAC) * strength * 0.281)
    for i in range(14):
        x = ((i * 149 + t * 207) % 2052) - 1026
        y = 36 * (i % 5 - 2) + 176 * sin(0.005 * x - t * 2.17)
        p = origin + [x, y]
        c = IVORY * strength * (0.69 + 0.31 * cos(x / 41))
        lights.sprites(*p, 15, 10, -0.53, 3, c)
        lights.sprites(*(p + [11, -28]), 1.83, 34.0, 0.0, 2, c)
        lights.sprites(*p, 66.0, 66.0, 0.0, 0, GOLD * strength * 0.31)


def behind(lights, cam, sound, t):
    lights.dust(t, False)
    if 16 <= t < 20 or 56 <= t < 60.82:
        x, y = cam.project((0.0, -3808.0, 0.0))
        if y < 1160:
            reflection(lights, t, x, y, 5220.0 / cam.height)
    if 16 <= t < 20:
        spiral(lights, t, cam, False)
    if 30.66 <= t < 32:
        lights.starflight(t)
    if 40 <= t < 44:
        music(lights, t, sound.levels(t))
    if 55.85 <= t < 64:
        for i, (at, x, y, r) in enumerate(
            [
                (56.31, 522, 284, 247),
                (57.35, 1572, 306, 264),
                (58.24, 294, 401, 194),
                (58.96, 1393, 207, 158),
                (59.43, 643, 161, 207),
                (60.53, 1702, 395, 241),
                (61.59, 289, 271, 191),
                (62.94, 1507, 213, 187),
            ]
        ):
            lights.burst(t - at, (x, y), r, [GOLD, SKY, IVORY, LILAC][i % 4])


def in_front(lights, actor, cam, beacon, t):
    if 16 <= t < 20:
        spiral(lights, t, cam, True)
    if beacon is not None:
        if 29.81 < t < 32:
            trail = np.linspace(max(29.81 if t < 30.66 else 30.66, t - 0.24), t, 59)
            points = np.array([cursor(t0, actor, cam) for t0 in trail])
            u = np.linspace(0.0, 1.0, 58)
            lights.path(points, 1.84 * u + 0.4, IVORY * u[:, None])
            lights.path(points, 11 * u + 0.8, GOLD * (0.275 * u[:, None]))
        lights.cursor(t, beacon)
    if 32 <= t < 35.88:
        trace(lights, t)
    if 28.12 < t < 32.0:
        phase, _, _, speed, _ = lights.sparks
        a = phase * tau + 9 * t
        r = 275 * (1 - ease(28.05, 29.79, t)) + 83 * speed
        f = hold(t, 28.13, 28.7, 29.96, 30.69)
        lights.sprites(
            beacon[0] + r * np.cos(a), beacon[1] + r * 0.37 * np.sin(a), 2.8, 2.8, 0, 3, SKY * f * 0.59
        )
    lights.dust(t, True)
