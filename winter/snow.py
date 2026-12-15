"""Three-dimensional snowfall, a single dendrite and its reflected light."""

import bpy
import numpy as np
from camera import snowfall
from movement import FPS
from numpy import cos, pi, sin
from performance import TIMES
from rigging import keys, to_world
from scenery import SetPiece, material
from studio import collection

from mesh import bell, smooth, xyz

FRAMES = np.arange(1, len(TIMES) + 1)


def floating(col, shader, name, rng, n, start, span, speed, size):
    # Flakes have different speeds and phases. Two waves of wind displace
    # them together without requiring a particle cache on disk.
    p = start + rng.random((n, 3)) * span
    r = size * rng.uniform(0.32, 1.28, (n, 1))
    phi = rng.uniform(0, 2 * pi, (n, 1))
    a = phi[:, None, :] + np.arange(5) * 2 * pi / 5
    h = np.array([-0.99, 0, 0.99])[None, :, None]
    d = 1 - 0.971 * abs(h)
    surface = p[:, None, None, :] + r[:, :, None, None] * xyz(d * cos(a), d * sin(a), h)
    glow = rng.uniform(0.673, 3.6, (n, 1, 1, 1)) * [0.849, 0.94, 1.08]
    field = SetPiece()
    field.grid(surface, glow, loop=True)
    obj = field.build(col, name, shader)
    obj.shape_key_add(name="Basis")
    fall = speed * rng.uniform(0.725, 1.36, (n, 1))
    delta = np.concatenate(
        [fall * (0.11 + cos(phi) * 0.158), fall * (0.056 + 0.12 * sin(phi)), -fall], axis=1
    )

    def movement(title, offset, weights):
        target = obj.shape_key_add(name=title, from_mix=False)
        values = surface + offset[:, None, None, :]
        target.data.foreach_set("co", values.astype("f").ravel())
        target.slider_min = -1
        keys(obj.data.shape_keys, target.path_from_id("value"), weights, FRAMES, name)

    movement("Descent", delta * 10, TIMES / 10)
    phase = phi.ravel()
    for k, frequency in enumerate([1.96, 3.83]):
        distance = speed * [0.239, 0.079][k]
        for i in range(2):
            angle = phase * (k + 1) + i * pi / 2
            wind = distance * xyz(cos(angle), 0.81 * sin(angle), 0.315 * sin(angle + 0.428))
            movement("Draft " + str(2 * k + i + 1), wind, np.sin(TIMES * frequency + i * pi / 2))


def sixfold():
    """Faceted branches and the open hexagon at the centre of the crystal."""
    ice = SetPiece()
    blue = np.array([0.043, 0.118, 0.372])
    for i in range(6):
        a = i * pi / 3
        u = np.array([sin(a), 0.0, cos(a)])
        v = np.array([cos(a), 0.0, -sin(a)])
        n = np.array([0, -1.0, 0])
        bright = np.array([0.417, 1.17, 1.79])

        def spine(start, end, r, c, n=n):
            ray = end - start
            w = np.cross(ray, n)
            w *= r / np.linalg.norm(w)
            ring = np.array([-w, n * r * 0.84, w, -n * r])
            grid = np.array([start + ring, end - 0.125 * ray + ring, end + ring * 0.024])
            ice.grid(grid, np.array([blue, c, blue, blue]), loop=True)

        spine(u * 0.046, u, 0.059, bright)
        for sign in (-1, 1):
            for at, spread, r in [(0.452, 0.237, 0.043), (0.676, 0.142, 0.037)]:
                spine(u * at, u * (at + spread) + sign * v * 0.846 * spread, r, [1.56, 2.07, 2.45])
            spine(u * 0.375, u * 0.264 + v * sign * 0.154, 0.036, [0.157, 0.589, 1.368])
        end = u * 0.902
        grid = np.array([end - u * 0.111, end + v * 0.055, end + u * 0.112, end - v * 0.055])
        ice.grid(np.array([grid, grid * 0.011 + end * 0.989 + n * 0.064]), [1.12, 1.68, 2.37], loop=True)
    ice.ellipse([0, 0, 0], [0.157, 0.142, 0.157], [2.41, 3.8, 5.91], n=12)
    return ice


def crystal(col, hands):
    hero = sixfold().build(col, "Sixfold ice", material("Ice facets", shine=0.11), smooth=False)
    points = np.array([to_world(snowfall(t, p)) for t, p in zip(TIMES, hands)])
    for i, line in enumerate(points.T):
        keys(hero, "location", line, FRAMES, "Flight", i)
    t = TIMES
    power = 0.41 + 0.94 * bell(t, 6.318, 0.295) + 0.31 * bell(t, 7.74, 0.51) + 0.91 * bell(t, 8.31, 0.19)
    distance = 0.0137 * (0.84 + 0.16 * smooth(4.42, 6.26, t) + 0.128 * bell(t, 6.29, 0.198))
    for i in range(3):
        keys(hero, "scale", distance, FRAMES, "Crystallise", i)
    spin = 1.94 * (t - 5.91) - 1.71 * np.maximum(0, t - 6.27) + 3.65 * np.maximum(0, t - 8.2)
    pitch = 0.424 * cos(t * 3.52) + 0.084 * bell(t, 5.333, 0.614)
    yaw = 0.48 * sin(t * 2.78) - 0.21 - 0.19 * bell(t, 6.43, 0.6)
    for i, line in enumerate([pitch, spin, yaw]):
        keys(hero, "rotation_euler", line, FRAMES, "Tumble", i)
    lamp = bpy.data.lights.new("Frost reflection", "POINT")
    lamp.color = (0.144, 0.522, 1.0)
    lamp.shadow_soft_size = 0.023
    lamp.use_shadow = False
    ob = bpy.data.objects.new(lamp.name, lamp)
    col.objects.link(ob)
    ob.parent = hero
    keys(lamp, "energy", power * 0.299, FRAMES, "Light")
    return points


def sparks(col, rng, trail):
    # Short-lived glints separate from the palm on contact and on the breath.
    shade = material("Glints")
    gem = SetPiece()
    for i in range(4):
        a = i * pi / 2
        u = np.array([cos(a), 0, sin(a)]) * (1 if i % 2 else 0.67)
        v = np.array([-sin(a), 0, cos(a)])
        ring = np.array([0.122 * v, [0, -0.15, 0], -0.122 * v, [0, 0.15, 0]])
        gem.grid(np.array([ring, ring * 0.038 + u]), [4.7, 5.4, 6.5], loop=True)
    source = gem.build(col, "Glimmer", shade)
    for k in range(32):
        obj = source if k == 0 else bpy.data.objects.new("Glimmer", source.data)
        if k:
            col.objects.link(obj)
            obj.visible_shadow = False
        released = k > 11
        t0 = (8.093 if released else 6.159) + rng.uniform(0.0, 0.395)
        length = rng.uniform(0.255, 0.817)
        a = rng.uniform(-pi, pi)
        f = np.clip((TIMES - t0) / length, 0, 1)
        scatter = np.array([cos(a), rng.uniform(-0.76, 0.68), sin(a)]) * 0.059
        drift = [0.021, -0.031, 0.082] if released else [0.006, -0.003, -0.031]
        shape = np.sqrt(f + 1e-5)[:, None] * scatter + f[:, None] ** 2 * drift
        points = trail[round(t0 * FPS)] + shape
        size = rng.uniform(0.0018, 0.0049) * sin(f * pi) ** 1.55
        indices = (TIMES > t0 - 0.1) & (TIMES < t0 + length + 0.1)
        for axis, line in enumerate(points.T):
            keys(obj, "location", line[indices], FRAMES[indices], "Fall", axis)
            keys(obj, "scale", size[indices], FRAMES[indices], "Twinkle", axis)
        obj.rotation_euler.z = rng.uniform(-0.37, 0.28)


def weather(hands):
    col = collection("First snow")
    rng = np.random.default_rng(66376)
    powder = material("Snow")
    floating(col, powder, "Distant snow", rng, 3650, [-4.6, 1.99, -0.4], [10.6, 7.68, 8.8], 0.538, 0.0074)
    floating(col, powder, "Flurries", rng, 549, [-1.29, 0.09, 0.56], [2.77, 2.23, 4.86], 0.249, 0.00316)
    floating(
        col, powder, "Near the lens", rng, 54, [-0.795, -0.787, 0.776], [1.35, 0.802, 3.16], 0.143, 0.00181
    )
    trail = crystal(col, hands)
    sparks(col, rng, trail)
