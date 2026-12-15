"""Blocking and focus marks in the coordinate system of the performance."""

import bpy
import numpy as np
from binding import HAND, WRIST
from movement import between, curve, ease
from performance import TIMES, transforms
from rigging import keys, to_world
from studio import frame

CUTS = [(1, "A familiar face"), (55, "A wave"), (205, "First snow"), (267, "A wish")]


def marks(performance, joints):
    eyes = []
    hands = []
    for sample in performance:
        pose = transforms(sample, joints)
        eyes.append((pose["Head"] @ [0, 0, 154, 1])[:3])
        hands.append((pose["Wrist.L"] @ [*(WRIST + HAND @ [2, 119, 34]), 1])[:3])
    return np.array(eyes), np.array(hands)


def blend(f, a, b):
    return a + (b - a) * f


def snowfall(t, hand):
    """The crystal touches the palm and then follows it until the exhale."""
    fall = curve(
        t,
        (3.84, 557, 1010, 467),
        (4.24, 534, 676, 501),
        (4.74, 682, 371, 576),
        (5.11, 589, 201, 617),
        (5.56, 743, 29, 677),
        (5.92, 715, -155, 641),
        (6.31, 667, -359, 620),
    )
    bounce = 5 * np.sin((t - 6.25) * 8.2)
    held = hand + np.array([0, 40 + bounce, 0])
    caught = blend(ease(t, 5.815, 6.33), fall, held)
    rise = curve(
        t,
        (8.0, 309, -224, 583),
        (8.32, 364, -129, 653),
        (8.57, 389, 57, 698),
        (8.91, 173, 425, 810),
        (9.32, -490, 720, 1179),
        (10, 70, 1626, 1780),
    )
    return blend(ease(t, 8.05, 8.34), caught, rise)


def track(eyes, i):
    # Let the performer move in the frame. The camera only follows the
    # slow part of her movement, with a slight delay.
    w = np.exp(-(((np.arange(len(eyes)) - i + 2.4) / 9.4) ** 2))
    return np.average(eyes, axis=0, weights=w)


def position(t, focus):
    x, y, z = focus
    if t < 1.8:
        f = ease(t, -0.63, 1.92)
        angle = -9.4 + 10.1 * f
        return (
            [x * 0.48, y * 0.55 - 8, z],
            1.14 - 0.15 * f,
            0.407 - 0.087 * f,
            angle,
            2.1,
            -0.052 + 0.036 * f,
            -1.0 + 1.6 * f,
            5.1,
            0.0,
        )
    if t < 6.8:
        width, yaw, pitch, shift, tilt, offset = curve(
            t,
            (1.55, 0.957, 7.2, 3, 0.037, 0.65, -158),
            (2.11, 0.91, 6.8, 2.5, 0.063, 0.25, -134),
            (2.77, 0.812, 4.8, 1.7, 0.112, -0.6, -83),
            (3.84, 0.753, 1.9, 1, 0.123, -0.9, -71),
            (4.48, 0.758, -2, 0.4, 0.119, -0.5, -88),
            (5.81, 0.715, -8.5, 0.72, 0.163, 0.25, -105),
            (6.49, 0.627, -11.2, 1.49, 0.197, 0.48, -145),
            (7.13, 0.574, -13, 2, 0.177, 0.71, -129),
        )
        return [x * 0.61, y * 0.66 + offset, z], 2.13 - 0.118 * t, width, yaw, pitch, shift, tilt, 3.8, 0.13
    if t < 266 / 30:
        f = ease(t, 6.61, 8.98)
        follow = ease(t, 6.69, 8.31)
        angle = -26 + 16 * f
        settle = ease(t, 8.11, 8.97)
        return (
            [x * 0.71, y - 79 + 102 * settle, z],
            1.238 - 0.23 * f,
            0.544 - 0.15 * follow,
            angle,
            4.0 - 3.6 * f,
            0.173 - 0.017 * f - 0.103 * settle,
            0.88 - f * 2.0,
            6.4,
            0.26,
        )
    f = ease(t, 8.63, 10.74)
    return (
        [x * 0.7, y * 0.42 + 10, z],
        1.03 + 0.26 * f,
        0.339 + 0.102 * f,
        6 + 4 * f,
        0.91,
        0.018 + 0.008 * f,
        0.39 + f,
        4.65,
        0,
    )


def animate(scene, cam, day, eyes, hands):
    for n, label in CUTS:
        scene.timeline_markers.new(label, frame=n)
    numbers = np.arange(1, len(TIMES) + 1)
    motion = []
    light = []
    for i, t in enumerate(TIMES):
        target, distance, width, yaw, pitch, shift, tilt, stop, bias = position(t, track(eyes, i))
        frame(cam, to_world(target), distance, width, yaw, pitch, shift, tilt, stop)
        direction = np.asarray(cam.location) - to_world(target)
        point = to_world(blend(bias, eyes[i], hands[i]))
        focus = (np.asarray(cam.location) - point) @ direction / distance
        motion.append([*cam.location, *cam.rotation_euler, cam.data.lens, shift, stop, focus])
        light.append(
            0.36
            + 1.20 * between(t, 0.45, 1.27, 1.77, 2.865)
            + 0.23 * between(t, 2.37, 2.83, 3.62, 4.49)
            + 0.81 * between(t, 8.34, 9.32, 10, 10.67)
        )
    values = np.array(motion).T
    for i in range(3):
        keys(cam, "location", values[i], numbers, "Travel", i)
        keys(cam, "rotation_euler", np.unwrap(values[3 + i]), numbers, "Orientation", i)
    for path, data in zip(("lens", "shift_x", "dof.aperture_fstop", "dof.focus_distance"), values[6:]):
        keys(cam.data, path, data, numbers, "Optics")
    keys(day, "energy", light, numbers, "Bounce")
    shader = bpy.data.materials["Frost · Face"].node_tree
    control = shader.nodes["Snow light"].outputs[0]
    keys(shader, control.path_from_id("default_value"), light, numbers, "Bounce")
    scene.frame_set(1)
