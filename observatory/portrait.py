"""Shoulder curls, raised wing silhouette and a coiled tail for a narrow portrait."""

import bpy
import look
import numpy as np
import rigging
import studio
from pose import PIN_SHIFT

import hair
import tail
from export import UNIT, linear
from mesh import Sculpture, smooth
from wings import ROOT as WING_ROOT

# Drawing coordinates shared by the scale generator and its five bind pivots.
COIL = [
    (0, 1955, -172, 64),
    (58, 2056, -434, 119),
    (243, 2116, -547, 158),
    (457, 2142, -559, 169),
    (650, 2235, -498, 163),
    (745, 2384, -411, 155),
    (718, 2564, -433, 152),
    (592, 2716, -547, 150),
    (411, 2835, -642, 141),
    (220, 2966, -723, 131),
    (14, 3128, -799, 116),
    (-159, 3308, -818, 103),
    (-248, 3501, -799, 93),
    (-171, 3703, -764, 74),
    (31, 3845, -777, 62),
    (246, 3868, -797, 48),
    (356, 3797, -790, 28),
    (365, 3721, -753, 14),
    (337, 3673, -733, 0.08),
]


def moonlight():
    # Overcast light in the observatory softens the fringe shadow and the
    # recessed ground visible between the six interwoven silver ribbons.
    head = bpy.data.objects["Head"].data
    # Keep the skin pigment in gamut when exporting it to an 8-bit palette.
    head.materials[0].node_tree.nodes["Snow light"].outputs[0].default_value = 0.79
    look.attr(head, "Fringe shade", look.read(head, "Fringe shade") * 0.66)
    # Curving half-tones keep the hair behind the neck readable in shadow.
    for ob in bpy.data.collections["Underlayer"].objects:
        if ob.data.materials[0].name != "Frost · Hair":
            continue
        x, y, _ = studio.vertices(ob).T
        nape = smooth(590, 730, y) * smooth(1100, 848, y)
        fold = np.cos(0.087 * abs(x) + 0.53 * np.sin((y - 647) / 52))
        shade = nape * (0.08 + 0.22 * smooth(0.2, 0.66, fold))
        for key in ("Portrait", "Pigment"):
            look.attr(ob.data, key, look.read(ob.data, key) * (1 - shade[:, None]))
    for group in ("Arms", "Hands"):
        for ob in bpy.data.collections[group].objects:
            for layer in ("Portrait", "Pigment"):
                base = look.read(ob.data, layer)
                tint = np.array([1, 0.86, 0.88])
                look.attr(ob.data, layer, base + 0.24 * (tint - base))
    for group in ("Sash", "Pearl knot", "Hem knots"):
        for ob in bpy.data.collections[group].objects:
            if not ob.name.startswith(("Knot ground", "Ivory weave")):
                continue
            ground = ob.name.startswith("Knot ground")
            for key in ("Portrait", "Pigment"):
                color = look.read(ob.data, key)
                violet = np.array([0.43, 0.32, 0.62]) if ground else np.array([0.80, 0.71, 0.94])
                look.attr(ob.data, key, color + (violet - color) * (0.69 if ground else 0.12))
            ob.data.materials[0] = bpy.data.materials["Frost · Silk"]
    for group in ("Fringe", "Hair", "Parting", "Back hair", "Horns"):
        for ob in bpy.data.collections[group].objects:
            if not ob.data.materials[0].name.startswith(("Frost · Hair", "Frost · Horn")):
                continue
            if group == "Fringe":
                # At the parting the overlapping roots read as one continuous surface.
                x, y, _ = studio.vertices(ob).T
                root = smooth(134, 22, abs(x)) * smooth(391, 272, y)
                edge = 0.42 + 0.58 * look.read(ob.data, "Edge")
                if ob.name.startswith("Temple loop"):
                    edge *= smooth(758, 622, y[:, None])
                look.attr(ob.data, "Edge", edge * (1 - root[:, None]))
                continue
            if group == "Parting":
                x, y, _ = studio.vertices(ob).T
                taper = smooth(90, 69, -x) * smooth(270, 227, y)
                look.attr(ob.data, "Edge", np.broadcast_to(taper[:, None], (len(taper), 3)))
                continue
            if ob.name.startswith(("Arc", "Wind curl")):
                x = studio.vertices(ob)[:, 0]
                taper = 0.32 + 0.68 * smooth(483, 427, abs(x))
                look.attr(ob.data, "Edge", look.read(ob.data, "Edge") * taper[:, None])
            for key in ("Portrait", "Pigment"):
                color = look.read(ob.data, key)
                look.attr(
                    ob.data,
                    key,
                    color + (np.array([1.0, 0.95, 1.0]) - color) * (0.16 if group == "Horns" else 0.06),
                )


def hairpin():
    # The pin follows the same displacement as the two pendant joints.
    for group in ("Pearl knot", "Tassel"):
        for ob in bpy.data.collections[group].objects:
            ob.location = np.asarray(ob.location) + rigging.TO_Z @ PIN_SHIFT * UNIT


def set_points(ob, points):
    ob.data.vertices.foreach_set("co", (studio.metric(points) - np.asarray(ob.location)).astype("f").ravel())
    ob.data.update()


def fit_wings(points):
    points = points.astype(float)
    x, y, z = points.T
    outer = abs(x)
    rise = smooth(145, 789, outer)
    inner = smooth(100, 750, outer)
    x += inner * np.where(
        x > 0, 9 - 0.25 * np.maximum(outer - 822, 0), 217 + 0.47 * np.maximum(outer - 889, 0)
    )
    y -= rise * (216 + 18 * smooth(620, 1322, outer))
    z += 79 * rise
    # The outstretched palm is silhouetted against the far wing.
    ax, _, az = WING_ROOT
    turn = np.deg2rad(13.4 + 2.6 * smooth(856, 1249, outer)) * smooth(ax, 364, x)
    dx, dz = x - ax, z - az
    x[:] = ax + dx * np.cos(turn) - dz * np.sin(turn)
    z[:] = az + dx * np.sin(turn) + dz * np.cos(turn)
    return points


def wing_pivots(joints):
    for key, bone in joints.items():
        if key.split(".")[0] in {"Wing", "Elbow", "Fan"}:
            drawing = np.stack([bone.head, bone.tip]) * [1, -1, 1] + [0, 600, 0]
            bone.head, bone.tip = fit_wings(drawing) * [1, -1, 1] + [0, 600, 0]


def surface(part):
    mesh = bpy.data.meshes.new(part.name)
    mesh.from_pydata(
        studio.metric(part.vertices).tolist(), [], part.quads[:, ::-1].tolist(), shade_flat=False
    )
    mesh.update()
    if part.group != "Sleeve knots":
        mesh.normals_split_custom_set_from_vertices(part.normals @ studio.BASIS)
    for key in ("Pigment", "Portrait"):
        look.attr(mesh, key, linear(part.colors))
    ob = bpy.data.objects.new(part.name, mesh)
    bpy.data.collections[part.group].objects.link(ob)
    return ob


def coil():
    # Rebuild the individual scales along the curve at their original spacing.
    c = bpy.data.collections["Tail"]
    material = c.objects[0].data.materials[0]
    for old in list(c.objects):
        bpy.data.objects.remove(old, do_unlink=True)
    model = Sculpture()
    tail.tail(model)
    for part in model.parts:
        surface(part).data.materials.append(material)


def curls(arm):
    model = Sculpture()
    model.group = "Fringe"
    trail = [
        (154, 652, -73, 9, 7, 37),
        (273, 797, -89, 32, 20, 40),
        (407, 994, -26, 43, 17, 41),
        (432, 1201, -78, 41, 19, 23),
        (389, 1353, -76, 31, 12, 31),
        (419, 1454, -90, 26, 11, 34),
        (545, 1562, -130, 23, 9, 26),
        (579, 1701, -115, 20, 8, 27),
        (524, 1786, -83, 11, 5, 38),
        (432, 1804, -54, 0.1, 0.1, 63),
    ]
    streamer = [
        (150, 653, -152, 16, 10, 22),
        (324, 785, -138, 39, 18, 38),
        (442, 922, -76, 42, 17, 15),
        (445, 1074, -75, 42, 20, 26),
        (406, 1195, -162, 44, 15, 43),
        (503, 1371, -176, 39, 14, 52),
        (530, 1515, -161, 32, 14, 45),
        (494, 1667, -116, 24, 10, 32),
        (373, 1794, -66, 14, 6, 37),
        (332, 1779, -39, 0.1, 0.1, 26),
    ]
    windward = [
        (123, 667, -137, 9, 6, 43),
        (288, 870, -159, 26, 11, 43),
        (391, 994, -186, 34, 14, 40),
        (381, 1192, -147, 44, 15, 25),
        (402, 1340, -137, 49, 24, 24),
        (551, 1535, -146, 30, 13, 36),
        (564, 1748, -154, 20, 8, 27),
        (480, 1841, -127, 6, 4, 12),
        (421, 1812, -144, 0.1, 0.1, 22),
    ]
    returning = [
        (126, 663, -119, 9, 7, 28),
        (265, 842, -110, 28, 14, 38),
        (387, 1100, -125, 40, 15, 13),
        (361, 1316, -89, 48, 22, 24),
        (437, 1441, -142, 36, 12, 21),
        (504, 1583, -146, 51, 14, 32),
        (552, 1824, -75, 35, 12, 56),
        (480, 1955, -46, 18, 7, 48),
        (401, 1919, -56, 5, 3, 38),
        (409, 1893, -65, 0.1, 0.1, 22),
    ]
    ripple = [
        (157, 669, -120, 9, 6, 37),
        (283, 821, -203, 26, 14, 39),
        (392, 990, -240, 37, 21, 35),
        (464, 1181, -248, 36, 20, 31),
        (553, 1384, -267, 42, 21, 29),
        (712, 1535, -272, 44, 23, 51),
        (771, 1699, -259, 40, 18, 45),
        (684, 1804, -271, 34, 18, 41),
        (682, 1920, -256, 27, 13, 31),
        (771, 2054, -262, 19, 8, 52),
        (724, 2172, -276, 13, 5, 57),
        (590, 2222, -257, 6, 3, 38),
        (561, 2170, -241, 0.1, 0.1, 23),
    ]
    drift = [
        (265, 886, -206, 6, 3, 44),
        (417, 1093, -265, 12, 7, 39),
        (488, 1317, -245, 11, 6, 49),
        (603, 1466, -200, 14, 6, 51),
        (808, 1587, -201, 15, 6, 34),
        (853, 1681, -199, 14, 5, 24),
        (816, 1772, -228, 9, 4, 52),
        (702, 1787, -232, 6, 3, 48),
        (691, 1717, -217, 0.1, 0.1, 22),
    ]
    for name, locks, sign, thin in (
        ("Ripple", ripple, 1, False),
        ("Drift", drift, 1, True),
        ("Windward curl", windward, 1, False),
        ("Return curl", returning, -1, False),
        ("Sash curl", streamer, -1, False),
        ("Outside lock", trail, -1, False),
    ):
        hair.lock(
            model, name, [(x * sign, y, z, w, d, roll * sign) for x, y, z, w, d, roll in locks], thin=thin
        )
    paint = {k: bpy.data.materials["Frost · " + k] for k in ("Hair", "Ink")}
    ink = {"Silver": bpy.data.materials["Frost · Silver lines"]}
    for part in model.parts:
        obj = surface(part)
        obj.data.materials.append(paint[part.finish.name.title()])
        p = part.vertices
        look.paint(obj, part.group, p, paint)
        side = "L" if p[:, 0].mean() > 0 else "R"
        t = smooth(658, 972, p[:, 1])
        lock = 0.32 * np.sin(np.pi * t) + 0.042 * t
        rigging.skin(obj, arm, {"Head": (1 - t) * (1 - lock), "Lock." + side: lock, "Chest": t * (1 - lock)})
        look.outline(obj, part.group, ink)
