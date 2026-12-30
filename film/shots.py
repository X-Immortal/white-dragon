"""Camera blocking and the cursor's path, in a 1920 × 1080 composition."""

from math import cos, pi, sin

import numpy as np
from acting import ease, hold, pulse, rotation
from acting import interpolate as mix

from rendering.graphics import camera

FRAME = np.array([1920, 1080])
MID = np.array([960.0, 540.0])


class Camera:
    def __init__(self, yaw, pitch, height, center, aim=(960, 540), roll=0.0, distance=6400):
        self.basis = rotation(z=roll) @ camera(yaw, pitch)
        self.center = np.asarray(center)
        self.pan = (aim[0] / 960 - 1, 1 - aim[1] / 540)
        self.height = height
        self.distance = distance
        self.aim = np.array(aim)

    def project(self, point):
        q = self.basis @ (point - self.center)
        return self.aim + q[:2] * np.array([1, -1]) * (1080 / self.height) / (1 - q[2] / self.distance)


def offscreen(t):
    return t < 1.66 or 30.66 <= t < 37.84 or t >= 64


def camera_at(t, actor):
    # Follow a little of the movement in a close-up, leaving room to act.
    eyes = actor.anchor("Head", (0, 0, 154))
    home = eyes * 0.52 + np.array([0, 0, 154]) * 0.48
    palm = actor.anchor("Wrist.L", (795, -1451, -42))
    if t < 4:
        lift = ease(1.71, 2.29, t)
        return Camera(
            -6 + 10 * ease(2, 4, t),
            1,
            1025 - 85 * ease(2.2, 4, t),
            home,
            (961, 512 + 980 * (1 - lift) - 39 * pulse(t, 2.27, 0.13)),
            2.9 * (1 - lift),
        )
    if t < 6.24:
        v = ease(4, 6.36, t)
        return Camera(-12 + 13 * v, -4, 1770 + 336 * v, (0, -289, 46), (963 - 157 * v, 554), 0, 7700)
    if t < 8:
        v = ease(6.2, 8.45, t)
        return Camera(7 - 10 * v, 3, 716 + 112 * v, home, (947 + 45 * v, 514), -3 + 3 * v)
    if t < 12:
        u = ease(7.91, 12.42, t)
        return Camera(
            -16 + 22 * u, 0.5 + 3 * u, 2080 - 518 * u, (0, -211, 37), (1215 + 100 * u, 559), 0, 7150
        )
    if t < 16:
        u = ease(11.68, 16, t)
        return Camera(-12 + 18 * u, 3.0, 1715 - 256 * u, (0, -141, 48), (537 - 38 * u, 561), 0.0, 6950)
    if t < 20:
        # Dolly around the swept wing, pass the profile and come to eye level.
        v = ease(15.6, 20.38, t)
        return Camera(
            161 - 144 * v,
            7 - 11 * v,
            6030 - 3990 * v,
            (0, -1541 + 1261 * v, -36),
            (965, 477 + 46 * v),
            -4.3 * sin(v * pi),
            11200 - 2500 * v,
        )
    if t < 24:
        v = ease(21, 22.5, t)
        u = ease(22.42, 24.26, t)
        center = mix(home, [0, -179, 130], v)
        return Camera(
            4 - 26 * v - 3 * u,
            0.4 + 1.2 * v,
            880 + 855 * v - 148 * u,
            center,
            (937 - 423 * v - 63 * u, 484 + 68 * v),
            1.8 * v,
            6800,
        )
    if t < 28:
        u = ease(23.74, 28.64, t)
        return Camera(
            -34 + 9 * u, 4 + 5 * u, 924 - 265 * u, palm, (885 - 68 * u, 675 + 18 * u), -4 + 2 * u, 5450
        )
    if t < 30.66:
        v = ease(28, 29.86, t)
        push = ease(29.69, 30.85, t)
        return Camera(
            -19 + 14 * v,
            3 - 7 * push,
            1480 + 371 * v - 452 * push,
            (0, -165, 135),
            (525 + 93 * v - 820 * push, 578 + 144 * push),
            -1.5 - 13 * push,
        )
    if t < 40:
        u = ease(37.61, 40.37, t)
        return Camera(
            212.0 - 23 * u, -12, 1950 - 570 * u, (0, -356, 38), (1660 - 112 * u, 898 - 93 * u), 2.4, 8100
        )
    if t < 44:
        v = ease(39.96, 44.48, t)
        return Camera(
            -18 + 34 * v,
            -5.6 + 7 * v,
            2550 - 1026 * v,
            (0, -420 + 273 * v, 18),
            (960, 588 - 35 * v),
            0,
            7400,
        )
    if t < 48:
        j = max(0, t - 44.0)
        u = ease(44.55, 45.41, t)
        wobble = sin(j * 58) * np.exp(-j * 8)
        return Camera(
            1.0 - 7 * u,
            0.8,
            478 + 958 * u + 29 * wobble,
            home,
            (960 - 420 * u + 26 * wobble, 441 + 12 * u),
            1.8 * wobble - 2 * u,
            6300,
        )
    if t < 50:
        u = ease(47.91, 50.3, t)
        return Camera(15 - 7 * u, 6, 983 - 104 * u, home, (898 - 78 * u, 440), 4.2 - 2 * u)
    if t < 56:
        v = ease(52.26, 53.34, t)
        u = ease(53.17, 56.28, t)
        return Camera(
            -3 + 11 * v - 6 * u,
            1.3,
            928 - 214 * v + 66 * u,
            home,
            (1349 - 374 * v, 459 + 61 * v),
            3.6 - 5.5 * v + 1.9 * u,
        )
    if t < 60.82:
        u = ease(56.78, 61.3, t)
        return Camera(
            47 - 55 * u,
            3.6 - 8 * u,
            5940 - 3880 * u,
            (0, -1483 + 1183 * u, 0),
            (1209 - 238 * u, 479 + 34 * u),
            -1.5 + 1.5 * u,
            11100 - 3200 * u,
        )
    v = ease(60.68, 64.38, t)
    return Camera(
        -10.0 + 13 * v,
        1.3 + 2.9 * v,
        1790 - 414 * v,
        (0, -200 + 123 * v, 89),
        (1088 - 48 * v, 551 - 4 * v),
        1.5 * sin(v * pi),
        6250,
    )


def hand_light(t, actor, shot):
    pt = actor.anchor("Wrist.L", (804, -1466, -43))
    pt[1] += 197 + 22 * sin((t - 21.8) * 4.13)
    return shot.project(pt)


def cursor(t, actor, shot):
    if 21.32 <= t < 29.81:
        hand = hand_light(t, actor, shot)
        u = ease(21.35, 22.34, t)
        p = mix(np.array([2040.0, 87.0]), hand, u)
        p[1] -= 164 * sin(u * pi)
        return p
    if 29.81 <= t < 30.66:
        u = ease(29.81, 30.65, t)
        p = mix(hand_light(t, actor, shot), np.array([1030, 498]), u)
        return p + np.array([280, -355]) * sin(pi * u)
    if 30.66 <= t < 32.0:
        u = (t - 30.66) / 1.34
        a = -1.4 + u * 8.0
        return np.array(
            [1030 + 385 * sin(pi * u) * cos(a) - 70 * u, 498 + 246 * sin(pi * u) * sin(a) + 42 * u]
        )
    if 53.61 < t < 54.63:
        u = (t - 53.61) / 1.02
        return shot.project(actor.anchor("Head", (179, 10, 102))) + np.array(
            [263 + 236 * u, -18 - 234 * u + 74 * u * u]
        )
    return None


def heat(t):
    return (
        0.33 * hold(t, 1.6, 2.1, 7.7, 8.16)
        + 0.53 * hold(t, 43.84, 44.01, 49.86, 50.1)
        + hold(t, 55.8, 56.16, 63.86, 64.18)
    )
