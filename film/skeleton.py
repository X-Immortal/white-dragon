"""Pose the GLB joints in their bind space. Forearms pivot inside the bell sleeves."""

from math import cos, sin

import numpy as np
from acting import REST_HAND, Acting, D, fingers, hold, pulse, rotation, turn_to


def place(matrix, origin, r, travel=0):
    m = np.eye(4)
    m[:3, :3] = r
    m[:3, 3] = origin - r @ origin + travel
    return matrix @ m


def side_rotation(r, sign):
    return r if sign > 0 else D @ r @ D


def pose(act: Acting, origins):
    t = act.time
    palette = {}

    def joint(name, parent, r, shift=0):
        palette[name] = place(palette[parent], origins[name], r, shift)

    breath = 0.5 - 0.5 * cos(1.9 * t - 0.9)
    bow = hold(t, 4.06, 4.72, 4.88, 5.36)
    lift = hold(t, 56.27, 57.64, 57.99, 59.85)
    sway = 1.17 * sin(t * 1.54) + 0.45 * sin(t * 2.3)
    lean = (
        2.6 * hold(t, 1.82, 2.56, 3.14, 3.93)
        + 2.3 * bow
        + 2.4 * act.sheepish
        - 1.6 * hold(t, 29.61, 30.26, 30.54, 31.94)
    )
    reach = hold(t, 20.81, 21.65, 23.4, 24.73)
    wind = act.wings(t - 0.27)
    pitch, yaw, tilt = act.head(t)
    prev = act.head(t - 0.235)
    lag = yaw - prev[1]
    bounce = pitch - prev[0]
    palette["Root"] = np.eye(4)
    palette["Root"][:3, 3] = [0, 215 * lift, 0]
    joint(
        "Chest",
        "Root",
        rotation(lean + 0.58 - 0.82 * breath, yaw * 0.224 - 5.2 * reach, sway + 0.16 * tilt),
        np.array([9 * sin(t * 1.36), 13 * breath, 8 * breath + 12 * lean]),
    )
    joint("Head", "Chest", rotation(pitch, yaw, tilt))
    joint(
        "Pendant",
        "Head",
        rotation(-0.83 * pitch + 0.63 * bounce, 0, -tilt * 0.56 - sway + 2.2 * sin(4.5 * t) - 0.31 * lag),
    )
    joint(
        "Tassel",
        "Pendant",
        rotation(4.3 * sin(t * 4.5 - 1.23) - 0.32 * bounce, 0, 3.86 * sin(t * 3.35 - 1) + 0.49 * lag),
    )
    joint(
        "Crest",
        "Head",
        rotation(
            4.5 * sin(3.1 * t) - 1.2 * bounce,
            lag * 0.12,
            6.8 * sin(3.7 * t) - 0.92 * lag + 7.0 * act.surprise,
        ),
    )
    joint("Bangs", "Head", rotation(-0.15 * bounce, 0, 1.0 * sin(3.31 * t) + 0.19 * lag))
    joint(
        "Hair",
        "Chest",
        rotation(
            5.4 + 1.6 * sin(t * 1.7) + 4.4 * wind,
            1.6 * sin(t * 1.5) - 0.09 * lag,
            2.1 * sin(t * 1.88) - 0.22 * lag,
        ),
    )
    joint(
        "Ends",
        "Hair",
        rotation(
            2.7 * sin(t * 1.7 - 1.03) + 3.2 * act.wings(t - 0.48),
            3.2 * sin(t * 1.9 - 0.8),
            5.62 * sin(t * 1.88 - 1.24),
        ),
    )
    for side, sign in (("L", 1), ("R", -1)):

        def add(name, parent, r, side=side, sign=sign):
            joint(name + "." + side, parent, side_rotation(r, sign))

        phase = t * 1.91 + 0.22 * sign
        flick = sum(
            pulse(t - sign * 0.04, s, 0.136)
            for s in (1.97, 3.16, 6.29, 10.0, 19.58, 21.76, 30.1, 44.22, 48.05, 52.63, 63.21)
        )
        add(
            "Ear",
            "Head",
            rotation(0, 1.7 * sin(phase), 6.3 * flick + 0.72 * sin(phase) - 5.8 * act.sheepish),
        )
        add(
            "Lock",
            "Head",
            rotation(
                -pitch * 0.78 + 0.52 * bounce + 2.4 * sin(phase),
                0,
                sign * (-0.72 * tilt + 0.18 * lag) + 3.1 * sin(phase - 0.64),
            ),
        )
        a = act.wings(t - 0.033 * sign)
        b = act.wings(t - 0.134 - 0.032 * sign)
        c = act.wings(t - 0.318 - 0.029 * sign)
        add(
            "Wing",
            "Chest",
            rotation(
                2.1 * sin(phase) + 1.6 * a, 3.8 * sin(phase) - 5 * a, 3.2 * sin(phase - 0.61) + 8.45 * a
            ),
        )
        add("Elbow", "Wing." + side, rotation(0, -5 * b, 3.4 * sin(phase - 1.0) + 9.65 * b))
        add(
            "Fan",
            "Elbow." + side,
            rotation(2.5 * sin(phase - 1.84), -2.6 * c, 4.6 * sin(phase - 1.79) + 10.4 * c),
        )

        wave, offer = act.gesture(sign, t)
        strength = wave + offer
        wave_swing = 13.5 * sin(9.2 * (t - 8.98)) if t < 20 else 12.7 * sin(8.83 * (t - 61.5))
        launch = hold(t, 28.75, 29.22, 29.49, 29.99)
        toss = hold(t, 29.6, 30.15, 30.54, 31.26)
        shoulder = 9 * wave + 10.8 * offer + 3.6 * a + 1.56 * sin(phase) - sign * sway
        arm = rotation(-25 * wave - 29 * offer - 3.1 * a + 1.64 * sin(phase), 0, shoulder)
        add("Arm", "Chest", arm)
        # Flex the elbow towards the viewer. Forearm, wrist and hand arrive in succession.
        w, o = act.gesture(sign, t - 0.093)
        yaw_arm = -40 * o - 47 * w - 31 * sin(3.14159265 * w)
        raised = 94.5 + 2.4 * sin(phase) - 11 * launch + 21 * toss
        flex = raised * o + (140 + wave_swing * 0.32) * w
        fore = rotation(y=yaw_arm) @ rotation(z=flex) @ rotation(x=-5 * o - 8 * w)
        bend = fore @ turn_to(arm, 1 - w - o)
        add("Forearm", "Arm." + side, arm.T @ bend)
        w, o = act.gesture(sign, t - 0.183)
        if w:
            reference = rotation(y=-47) @ rotation(z=140) @ rotation(x=-8)
            hand = (
                rotation(z=wave_swing * 0.69 - 4)
                @ fingers([0.06, 0.99, 0.12], [0.09, -0.05, 1])
                @ REST_HAND.T
            )
        else:
            reference = rotation(y=-40) @ rotation(z=94.5) @ rotation(x=-5)
            hand = (
                rotation(z=2.2 * sin(phase - 1) - 7 * launch + 7 * toss)
                @ fingers([0.87, 0.21, 0.53], [-0.26, 0.974, 0.12])
                @ REST_HAND.T
            )
        wrist = turn_to(reference.T @ hand, w + o) @ rotation(2 * sin(phase), 0, 2.6 * sin(phase - 0.72))
        add("Wrist", "Forearm." + side, wrist)
        drop = "Charm." + side
        at = palette["Forearm." + side]
        swing = rotation(
            5 * sin(t * 4.2),
            15 * sign,
            sign * (6 * sin(t * 5.41) + 9 * (act.gesture(sign, t - 0.33)[1] - offer)),
        )
        joint(drop, "Forearm." + side, at[:3, :3].T @ swing)
        # Counter-rotate the hanging silk relative to the upper arm.
        add(
            "Sleeve",
            "Arm." + side,
            rotation(
                18 * wave + 22 * offer + 2.5 * sin(phase - 0.64),
                0,
                -shoulder * 0.74 - 1.8 * a + 3.2 * sin(phase - 0.93) + strength * 1.9 * sin(3 * t),
            ),
        )

    parent = "Root"
    for i in range(5):
        name = "Tail." + str(i + 1)
        u = t - i * 0.29
        ripple = sin(1.08 * u - 0.32 * i)
        arc = act.wings(u)
        joint(
            name,
            parent,
            rotation(
                (5.3 if i == 0 else 0) + 0.53 * ripple,
                (1.21 + 0.36 * i) * ripple,
                (1.85, 2.2, 3.5, 6.6, 10.4)[i] * ripple - (0, 0, 3.4, 6.1, 7.6)[i] * arc,
            ),
        )
        parent = name
    return palette
