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
    (592, 2716, -521, 150),
    (411, 2835, -599, 141),
    (220, 2966, -654, 131),
    (14, 3128, -709, 116),
    (-159, 3308, -721, 103),
    (-248, 3501, -705, 93),
    (-171, 3703, -684, 74),
    (31, 3845, -706, 62),
    (246, 3868, -723, 48),
    (356, 3797, -704, 28),
    (365, 3721, -657, 14),
    (337, 3673, -622, 0.08),
]


def moonlight():
    # Overcast light in the observatory softens the fringe shadow and the
    # recessed ground visible between the six interwoven silver ribbons.
    head = bpy.data.objects["Head"].data
    # Keep the skin pigment in gamut when exporting it to an 8-bit palette.
    head.materials[0].node_tree.nodes["Snow light"].outputs[0].default_value = 0.79
    look.attr(head, "Fringe shade", look.read(head, "Fringe shade") * 0.66)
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
            for key in ("Portrait", "Pigment"):
                color = look.read(ob.data, key)
                look.attr(
                    ob.data,
                    key,
                    color + (np.array([1.0, 0.95, 1.0]) - color) * (0.16 if group == "Horns" else 0.13),
                )


def crown():
    # The pin follows the same displacement as the two pendant joints.
    for group in ("Pearl knot", "Tassel"):
        for ob in bpy.data.collections[group].objects:
            ob.location = np.asarray(ob.location) + rigging.TO_Z @ PIN_SHIFT * UNIT
    for ob in bpy.data.collections["Parting"].objects:
        points = studio.vertices(ob)
        turn = smooth(260, 105, points[:, 1])
        points[:, 0] += (-34 + 20 * turn) * turn
        points[:, 2] += 38 * turn
        set_points(ob, points)
    for ob in bpy.data.collections["Horns"].objects:
        p = studio.vertices(ob)
        turn = smooth(315, 82, p[:, 1])
        p[:, 0] += np.sign(p[:, 0]) * (46 * turn**3 - 15 * turn)
        p[:, 1] += 16 * turn
        set_points(ob, p)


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
    swept = [
        (185, 578, 59, 6, 6, 51),
        (197, 683, 113, 28, 13, 46),
        (185, 777, 144, 31, 14, 20),
        (159, 864, 176, 26, 12, 26),
        (143, 940, 211, 24, 11, 28),
        (153, 1011, 271, 22, 10, 38),
        (202, 1077, 302, 19, 9, 49),
        (239, 1161, 279, 15, 8, 68),
        (247, 1248, 240, 12, 8, 62),
        (221, 1341, 225, 8, 4, 51),
        (178, 1380, 222, 0.1, 0.1, 28),
    ]
    loose = [
        (151, 526, 73, 6, 4, 35),
        (173, 639, 109, 14, 6, 39),
        (174, 748, 177, 16, 6, 26),
        (139, 861, 202, 15, 6, 7),
        (117, 968, 246, 13, 5, 27),
        (167, 1058, 322, 11, 4, 50),
        (219, 1132, 338, 9, 3, 33),
        (246, 1211, 312, 6, 4, 53),
        (241, 1270, 277, 0.1, 0.1, 68),
    ]
    far = [
        (196, 599, 89, 18, 8, 43),
        (186, 693, 115, 28, 13, 45),
        (163, 814, 168, 23, 11, 11),
        (135, 899, 213, 20, 8, 37),
        (151, 956, 239, 15, 7, 49),
        (215, 1010, 226, 12, 6, 63),
        (260, 1061, 227, 6, 4, 72),
        (263, 1114, 229, 0.1, 0.1, 22),
    ]
    breeze = [
        (187, 585, 105, 9, 6, 40),
        (188, 708, 130, 18, 8, 29),
        (133, 805, 176, 15, 7, 24),
        (76, 865, 197, 12, 6, 42),
        (-38, 919, 201, 10, 6, 48),
        (-165, 951, 223, 11, 5, 52),
        (-240, 993, 226, 6, 4, 49),
        (-277, 1047, 218, 0.1, 0.1, 36),
    ]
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
    cheek = [
        (162, 544, 103, 2, 1, 54),
        (173, 619, 135, 12, 6, 26),
        (158, 653, 161, 9, 5, 28),
        (125, 683, 188, 5, 3, 22),
        (108, 702, 193, 3, 2, 19),
        (113, 716, 194, 0.1, 0.1, 15),
    ]
    veil = [
        (155, 488, 93, 6, 4, 37),
        (186, 611, 78, 32, 13, 53),
        (208, 714, 104, 28, 13, 68),
        (223, 792, 139, 33, 16, 59),
        (171, 905, 182, 28, 13, 35),
        (189, 987, 223, 18, 11, 34),
        (250, 1033, 211, 17, 8, 51),
        (272, 1113, 166, 12, 6, 66),
        (256, 1164, 178, 6, 4, 48),
        (245, 1177, 186, 0.1, 0.1, 20),
    ]
    ribbon = [
        (172, 407, -101, 4, 2, 63),
        (252, 485, -154, 13, 8, 35),
        (370, 536, -161, 14, 8, 53),
        (391, 643, -124, 13, 8, 66),
        (345, 725, -137, 12, 7, 42),
        (312, 831, -107, 14, 6, 35),
        (423, 931, -73, 12, 5, 32),
        (471, 1024, -41, 5, 3, 27),
        (419, 1082, 22, 0.1, 0.1, 34),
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
    temple = [
        (193, 477, 56, 4, 3, 23),
        (242, 629, 59, 23, 10, 45),
        (209, 737, 116, 26, 9, 25),
        (207, 818, 138, 20, 6, 49),
        (227, 887, 129, 13, 5, 35),
        (280, 906, 85, 7, 4, 60),
        (286, 892, 72, 0.1, 0.1, 47),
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
        ("Turned wisp", cheek, -1, True),
        ("Outer veil", veil, -1, False),
        ("Temple loop", ribbon, -1, True),
        ("Sash curl", streamer, -1, False),
        ("Near temple", temple, 1, True),
        ("Shoulder sweep", swept, -1, False),
        ("Temple wisp", loose, -1, True),
        ("Collar wisp", far, 1, False),
        ("Breeze", breeze, -1, True),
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
