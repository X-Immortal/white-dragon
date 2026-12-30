"""A small armillary sphere turns over the palm and opens on the exhale."""

import bpy
import look
import numpy as np
import rigging
import studio
from binding import HAND
from numpy import cos, pi, sin
from performance import TIMES, transforms

from mesh import smooth

# Linear colours in the moonlit portrait.
LIGHT = [(2.7, 1.55, 0.69), (1.27, 0.66, 0.22), (0.86, 0.39, 0.077), (0.62, 0.43, 0.28), (1.58, 1.12, 0.69)]


def compass():
    # Cut eight uneven rays around two raised facets. The long axis points north.
    points = [(0, -9, 0), (0, 9, 0)]
    faces, colors = [], []
    for i, length in enumerate((22, 15, 30, 15, 22, 15, 30, 15)):
        angle = i * pi / 4
        for r, theta in ((length, angle), (8, angle + pi / 8)):
            points.append((r * cos(theta), 0, r * sin(theta)))
    for j in range(16):
        a, b = 2 + j, 2 + (j + 1) % 16
        faces.extend([(0, a, b), (1, b, a)])
        colors.extend([(0, 2, 0, 1)[j % 4], (1, 0)[j % 2]])
    return np.array(points), faces, colors


def orbit(radius, thickness, bead):
    # A pearl interrupts the fine thread of each orbit.
    a, b = np.mgrid[0 : 2 * pi : 112j, 0 : 2 * pi : 7j]
    width = thickness + bead * smooth(0.991, 1, cos(a))
    u = (radius + width * cos(b)) * cos(a)
    v = (radius + width * cos(b)) * sin(a)
    points = np.stack([u, v, width * sin(b)], -1)[:-1, :-1].reshape(-1, 3)
    ids = np.arange(len(points)).reshape(111, 6)
    ring = np.pad(ids, ((0, 1), (0, 1)), mode="wrap")
    faces = np.stack([ring[:-1, :-1], ring[1:, :-1], ring[1:, 1:], ring[:-1, 1:]], -1).reshape(-1, 4)
    colors = np.where((cos(a) > 0.991) | (sin(b) > 0.28), 4, 2)[:-1, :-1].ravel()
    return points, faces.tolist(), colors


def aura():
    import bmesh

    shell = bmesh.new()
    try:
        bmesh.ops.create_icosphere(shell, subdivisions=4, radius=86)
        shell.verts.index_update()
        points = np.array([v.co[:] for v in shell.verts])
        faces = [[v.index for v in f.verts] for f in shell.faces]
    finally:
        shell.free()
    return points, faces, None


def glow():
    sh = look.Nodes("Starlight · aureole")
    geometry = sh.node("NewGeometry").outputs
    facing = sh.vector("DOT_PRODUCT", geometry["Normal"], geometry["Incoming"])
    falloff = sh.math("POWER", sh.math("MAXIMUM", facing, 0), 11)
    core = sh.math("POWER", falloff, 5)
    strength = sh.math(
        "MULTIPLY",
        sh.math("ADD", sh.math("MULTIPLY", falloff, 0.26), core),
        sh.math("SUBTRACT", 1, geometry["Backfacing"]),
    )
    return sh.finish(sh.add(sh.node("BsdfTransparent").outputs[0], sh.emit((1, 0.64, 0.19), strength)))


def piece(group, name, shape, materials):
    points, faces, colors = shape
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata((0.001 * points).tolist(), [], faces, shade_flat=colors is not None)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    group.objects.link(obj)
    obj.visible_shadow = obj.visible_diffuse = obj.visible_glossy = False
    if colors is None:
        mesh.materials.append(glow())
        # The atmosphere is transparent in the render and has no opaque proxy.
        obj.hide_set(True)
    else:
        for mat in materials:
            mesh.materials.append(mat)
        mesh.polygons.foreach_set("material_index", np.array(colors, dtype="i"))
        look.attr(mesh, "Portrait", np.tile([1.0, 0.71, 0.27], (len(points), 1)))
    return obj


def animate(obj, positions, angles, scale):
    indices = np.arange(1, len(TIMES) + 1)
    for path, track in (
        ("location", positions),
        ("rotation_euler", np.radians(angles)),
        ("scale", np.tile(scale[:, None], (1, 3))),
    ):
        for axis, values in enumerate(track.T):
            rigging.keys(obj, path, values, indices, "Orbit", axis)


def birth(frames, joints):
    palm = []
    for f in frames:
        matrix = transforms(f, joints, ["Wrist.L"])["Wrist.L"]
        wrist = matrix @ [*joints["Wrist.L"].head, 1]
        fingers = rigging.TO_Z @ matrix[:3, :3] @ HAND
        palm.append(rigging.to_world(wrist[:3]) + 0.057 * fingers[:, 1] + 0.007 * fingers[:, 2])
    t = TIMES
    flight = smooth(7.86, 8.99, t)
    lift = 0.078 + 0.005 * sin((t - 4.86) * 4.6)
    center = np.array(palm) + lift[:, None] * [0, 0, 1]
    # After leaving the hand, keep the last steady heading as the wrist drops.
    release = smooth(7.88, 8.19, t)[:, None]
    center += release * (center[round(8.06 * 60)] - center)
    center += flight[:, None] * [0.135, -0.048, 0.116]
    return center


def light(frames, joints):
    group = studio.collection("Starlight")
    materials = []
    for i, color in enumerate(LIGHT):
        sh = look.Nodes(f"Starlight · facet {i + 1}")
        sh.mat.diffuse_color = (*color, 1)
        materials.append(sh.finish(sh.emit(color)))
    t = TIMES
    center = birth(frames, joints)
    bloom = smooth(4.63, 5.26, t)
    size = bloom * smooth(8.77, 8.12, t) * (1 + 0.045 * sin(5.4 * t))
    phase = t - 5.46
    still = 0 * t
    north = piece(group, "North star", compass(), materials)
    animate(
        north,
        center,
        np.column_stack((8 * sin(3 * phase), 10 * sin(2 * phase), 18 * sin(2.2 * phase))),
        size,
    )
    animate(piece(group, "Aureole", aura(), materials), center, np.zeros_like(center), size)
    for name, radius, tilt, speed, shift in (("Ecliptic", 43, 17, 84, 14), ("Meridian", 37, 67, -64, -29)):
        obj = piece(group, name, orbit(radius, 0.74, 2.24), materials)
        turn = phase * speed
        # Turn the orbit about its own inclined axis.
        obj.rotation_mode = "ZXY"
        angles = np.column_stack(
            (tilt + 12 * sin(phase * 2.8), shift + 8 * sin(phase * 1.7), turn + shift * 2)
        )
        angular = smooth(4.71, 5.42, t) * smooth(8.41, 7.91, t)
        animate(obj, center, angles, angular)
    for i in range(7):
        angle = 2 * pi * i / 7 + 1.35 * phase
        radius = 0.052 + 0.009 * sin(3.1 * phase + i)
        local = np.column_stack((radius * cos(angle), radius * sin(angle), 0.032 * sin(2 * angle + i)))
        delta = smooth(7.95, 8.89, t)
        trail = center + local * (0.31 + 0.69 * bloom + 1.3 * delta)[:, None]
        trail[:, 2] += 0.052 * delta * sin(i)
        flare = (
            (0.05 + 0.078 * (0.5 + 0.5 * cos(6 * t + 3 * i))) * bloom * smooth(8.98 - 0.042 * i, 8.34, t)
        )
        animate(
            piece(group, f"Spark {i + 1}", compass(), materials),
            trail,
            np.column_stack((still, angle * 55, still)),
            flare,
        )
