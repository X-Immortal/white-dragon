"""Blocking and focus marks in the coordinate system of the performance."""

import bpy
import numpy as np
from binding import HAND, WRIST
from cycles_render import frame_camera
from movement import FPS, between, curve, ease
from performance import TIMES, transforms
from rigging import keys, to_world

WAVE = 1.8
CONTACT = 5 + 14 / 15
BREATH = 6.9
SMILE = 8 + 13 / 15
CUTS = [
    (0, "A familiar face"),
    (WAVE, "A wave"),
    (CONTACT, "Ice"),
    (BREATH, "First snow"),
    (SMILE, "A wish"),
]


def marks(performance, joints):
    eyes = []
    hands = []
    for sample in performance:
        pose = transforms(sample, joints)
        eyes.append((pose["Head"] @ [0, 0, 154, 1])[:3])
        hands.append((pose["Wrist.L"] @ [*(WRIST + HAND @ [-5, 111, 37]), 1])[:3])
    return np.array(eyes), np.array(hands)


def blend(f, a, b):
    return a + (b - a) * f


def snowfall(t, hand):
    """The crystal settles just above the palm and follows it until the exhale."""
    fall = curve(
        t,
        (3.84, 557, 1010, 467),
        (4.24, 534, 676, 501),
        (4.74, 594, 336, 576),
        (5.11, 528, 152, 617),
        (5.56, 741, 39, 673),
        (5.92, 764, -85, 701),
        (6.15, 688, -162, 715),
        (6.34, 573, -240, 721),
    )
    # Let the crystal finish its drift as the hand yields, then float back up.
    float_offset = curve(
        t,
        (6.07, 13, 106, 10),
        (6.18, 5, 63, 20),
        (6.24, 4, 46, 28),
        (6.32, 4, 56, 34),
        (6.47, 3, 64, 38),
        (6.74, 0, 55, 26),
        (7.33, -4, 48, 5),
        (7.78, -26, 69, -5),
        (8.04, -23, 64, -7),
        (8.25, 4, 82, 24),
    )
    caught = blend(ease(t, 5.89, 6.24), fall, hand + float_offset)
    rise = curve(
        t,
        (8.0, 258, -204, 597),
        (8.32, 375, -117, 664),
        (8.57, 389, 57, 698),
        (8.91, 173, 425, 810),
        (9.32, -490, 720, 1179),
        (10, 70, 1626, 1780),
    )
    return blend(ease(t, 8.12, 8.38), caught, rise)


def track(eyes, i):
    # Let the performer move in the frame. The camera only follows the
    # slow part of her movement, with a slight delay.
    w = np.exp(-(((TIMES - TIMES[i] + 0.08) / 0.313) ** 2))
    return np.average(eyes, axis=0, weights=w)


def position(t, focus, hand):
    x, y, z = focus
    if t < WAVE:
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
    if t < CONTACT:
        width, yaw, pitch, shift, tilt, offset = curve(
            t,
            (1.55, 0.957, 7.2, 3, 0.037, 0.65, -158),
            (2.11, 0.91, 6.8, 2.5, 0.063, 0.25, -134),
            (2.77, 0.827, 4.8, 1.7, 0.112, -0.6, -68),
            (3.84, 0.797, 1.9, 1, 0.123, -0.9, -37),
            (4.48, 0.765, -2, 0.4, 0.119, -0.5, -52),
            (5.81, 0.715, -8.5, 0.72, 0.163, 0.25, -105),
            (6.49, 0.627, -11.2, 1.49, 0.197, 0.48, -145),
            (7.13, 0.574, -13, 2, 0.177, 0.71, -129),
        )
        focus_wave = between(t, 1.9, 2.79, 4.17, 5.4)
        return (
            [x * 0.61, y * 0.66 + offset, z],
            2.13 - 0.118 * t,
            width,
            yaw,
            pitch,
            shift,
            tilt,
            4.9 + 5.2 * focus_wave,
            0.13 + 0.26 * focus_wave,
        )
    if t < BREATH:
        f = ease(t, 5.66, 7.16)
        height = 85 - 63 * ease(t, 5.96, 6.32) + 18 * ease(t, 6.36, 6.74)
        center = hand + [20, height + 6, 28]
        return (
            center,
            0.588 - 0.128 * f,
            0.237 - 0.063 * f,
            -50.5 + 8.5 * f,
            6.8 + 1.6 * f,
            0.018,
            -3 + 0.79 * f,
            8.4,
            1,
        )
    if t < SMILE:
        f = ease(t, 6.61, 8.98)
        follow = ease(t, 6.69, 8.31)
        angle = -26 + 16 * f
        settle = ease(t, 8.11, 8.97)
        return (
            [x * 0.71, y - 86 + 109 * settle - 12 * between(t, 7.1, 7.42, 7.64, 7.92), z],
            1.238 - 0.23 * f,
            0.544 - 0.15 * follow,
            angle,
            4.0 - 3.6 * f,
            0.173 - 0.017 * f - 0.103 * settle,
            0.88 - f * 2.0,
            8.3,
            0.26,
        )
    f = ease(t, 8.63, 10.74)
    return (
        [x * 0.7, y * 0.42 + 10, z],
        1.03 + 0.26 * f,
        0.288 + 0.065 * f,
        6 + 4 * f,
        0.91,
        0.018 + 0.008 * f,
        0.39 + f,
        4.65,
        0,
    )


def animate(scene, cam, day, eyes, hands):
    for sec, label in CUTS:
        scene.timeline_markers.new(label, frame=1 + round(sec * FPS))
    numbers = np.arange(1, len(TIMES) + 1)
    motion = []
    light = []
    for i, t in enumerate(TIMES):
        # The camera settles behind the wrist, keeping the dip on contact visible.
        follow = blend(0.56, hands[i], hands[max(0, i - 5)])
        target, distance, width, yaw, pitch, shift, tilt, stop, bias = position(t, track(eyes, i), follow)
        frame_camera(cam, to_world(target), distance, width, yaw, pitch, shift, tilt, stop)
        direction = np.asarray(cam.location) - to_world(target)
        point = to_world(blend(bias, eyes[i], hands[i]))
        if CONTACT <= t < BREATH:
            point = to_world(blend(0.8, hands[i], snowfall(t, hands[i])))
        focus = (np.asarray(cam.location) - point) @ direction / distance
        motion.append([*cam.location, *cam.rotation_euler, cam.data.lens, shift, stop, focus])
        light.append(
            0.36
            + 1.20 * between(t, 0.45, 1.27, 1.77, 2.865)
            + 0.23 * between(t, 2.37, 2.83, 3.62, 4.49)
            + 0.81 * between(t, 8.34, 9.32, 10, 10.67)
        )
    # Cycles samples the camera on both sides of each frame time. Move each
    # cut into the shutter's closed interval, holding both poses up to it.
    cuts = np.array([round(sec * FPS) for sec, _ in CUTS[1:]])
    times = np.sort(np.concatenate([numbers, cuts + 0.38, cuts + 0.62]))
    values = np.array(motion)[np.rint(times).astype(int) - 1].T
    for i in range(3):
        keys(cam, "location", values[i], times, "Travel", i)
        keys(cam, "rotation_euler", np.unwrap(values[3 + i]), times, "Orientation", i)
    for path, data in zip(("lens", "shift_x", "dof.aperture_fstop", "dof.focus_distance"), values[6:]):
        keys(cam.data, path, data, times, "Optics")
    keys(day, "energy", light, numbers, "Bounce")
    for material in bpy.data.materials:
        if not material.name.startswith("Frost · ") or not material.node_tree:
            continue
        shader = material.node_tree
        if "Snow light" in shader.nodes:
            control = shader.nodes["Snow light"].outputs[0]
            keys(shader, control.path_from_id("default_value"), light, numbers, "Bounce")
    scene.render.use_motion_blur = True
    scene.render.motion_blur_shutter = 0.423
    scene.frame_set(1)
