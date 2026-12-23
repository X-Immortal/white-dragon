"""Shoulder curls, raised wing silhouette and a coiled tail for a narrow portrait."""

import bpy
import look
import numpy as np
import rigging
import studio

import hair
import tail
from export import linear
from mesh import Sculpture, smooth

# Drawing coordinates shared by the scale generator and its five bind pivots.
COIL = [
    (0, 1955, -172, 64),
    (109, 2040, -351, 122),
    (305, 2105, -454, 158),
    (495, 2140, -456, 169),
    (665, 2235, -412, 163),
    (747, 2384, -364, 155),
    (725, 2564, -369, 152),
    (613, 2716, -404, 150),
    (448, 2835, -498, 141),
    (238, 2966, -625, 131),
    (21, 3128, -697, 116),
    (-150, 3308, -690, 103),
    (-219, 3501, -564, 93),
    (-145, 3703, -543, 74),
    (42, 3845, -574, 62),
    (254, 3868, -628, 48),
    (362, 3797, -613, 28),
    (390, 3721, -580, 14),
    (371, 3673, -568, 0.08),
]


def fit_wings(points):
    points = points.astype(float)
    x, y, z = points.T
    outer = abs(x)
    rise = smooth(145, 789, outer)
    inner = smooth(100, 750, outer)
    x += inner * np.where(
        x > 0, 54 - 0.26 * np.maximum(outer - 822, 0), 123 + 0.51 * np.maximum(outer - 889, 0)
    )
    y -= rise * (320 + 10 * smooth(620, 1322, outer))
    z += 79 * rise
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
        (175, 630, 92, 6, 4, 35),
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
    for name, locks, sign, thin in (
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
