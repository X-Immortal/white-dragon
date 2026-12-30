"""Shoulder curls, raised wing silhouette and a coiled tail for a narrow portrait."""

import binding
import bpy
import look
import numpy as np
import rigging
import silver
import studio
from pose import PIN_SHIFT, TWIST_STEPS

import hair
import tail
from export import UNIT, linear
from mesh import Sculpture, angles, mix, smooth, unit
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


INNER_LOCKS = ("Nape lock", "Falling curl", "Inner wave", "Turned end", "Side veil")


def rings(ob, points=None):
    # The first quad joins two consecutive rings of the same lock.
    width = sorted(ob.data.polygons[0].vertices)[2]
    return (studio.vertices(ob) if points is None else points).reshape(-1, width, 3)


def shade_back(ob):
    grid = rings(ob)
    y = grid[..., 1].ravel()
    # Keep the reflection at the crown. A transverse light band lower down
    # cuts across the interlocking waves as they turn away from the sky.
    shine = look.read(ob.data, "Lustre")
    look.attr(ob.data, "Lustre", shine * smooth(669, 492, y[:, None]))
    # The same curl can face the shoulder at its root and the sky at its tip.
    front = linear(silver.silk_planes(grid).reshape(-1, 3))
    facing = smooth(392, 754, y) * 0.64
    tint, amount, contour = silver.back_locks(grid)
    back = linear(tint.reshape(-1, 3))
    edge = 0.42 + 0.58 * look.read(ob.data, "Edge")
    look.attr(ob.data, "Edge", edge * silver.taper(grid) * contour.reshape(-1, 1))
    for key in ("Portrait", "Pigment"):
        base = mix(look.read(ob.data, key), front, facing)
        look.attr(ob.data, key, mix(base, back, amount.ravel()))


def shade_underlayer():
    # Curving half-tones keep the hair behind the neck readable in shadow.
    for ob in bpy.data.collections["Underlayer"].objects:
        if ob.data.materials[0].name != "Frost · Hair":
            continue
        if ob.name.startswith(INNER_LOCKS):
            edge = look.read(ob.data, "Edge")
            look.attr(ob.data, "Edge", 0.35 + 0.42 * edge)
            if ob.name.startswith("Side veil"):
                grid = rings(ob)
                y = grid[..., 1].ravel()
                tint, _, _ = silver.back_locks(grid)
                paint = linear(tint.reshape(-1, 3))
                light = smooth(363, 550, y) * smooth(1203, 886, y)
                for key in ("Portrait", "Pigment"):
                    look.attr(ob.data, key, mix(look.read(ob.data, key), paint, light))
            continue
        points = studio.vertices(ob)
        color = linear(silver.shade_nape(points))
        y = points[:, 1]
        strength = smooth(522, 695, y) * smooth(2140, 1680, y)
        for key in ("Portrait", "Pigment"):
            look.attr(ob.data, key, mix(look.read(ob.data, key), color, strength * 0.84))


def shade_fringe(ob):
    grid = rings(ob)
    x, y, _ = grid.reshape(-1, 3).T
    root = smooth(134, 22, abs(x)) * smooth(391, 272, y)
    edge = 0.26 + 0.74 * look.read(ob.data, "Edge")
    # Separate the reflected sky on the bangs from the soft
    # glints at the shoulders.
    shine = look.read(ob.data, "Lustre") * smooth(413, 565, y[:, None])
    glint = silver.glints(grid).reshape(-1, 1)
    look.attr(ob.data, "Lustre", np.maximum(shine, glint))
    if ob.name.startswith(("Brow", "Crossing", "Outer brow", "Temple filament", "Jaw wisp")):
        edge *= 0.42
    if ob.name.startswith("Temple loop"):
        edge *= smooth(758, 622, y[:, None])
    look.attr(ob.data, "Edge", edge * (1 - root[:, None]) * silver.taper(grid))


def moonlight():
    # Overcast light in the observatory softens the fringe shadow and the
    # recessed ground visible between the six interwoven silver ribbons.
    head = bpy.data.objects["Head"].data
    # Keep the skin pigment in gamut when exporting it to an 8-bit palette.
    head.materials[0].node_tree.nodes["Snow light"].outputs[0].default_value = 0.79
    look.attr(head, "Fringe shade", look.read(head, "Fringe shade") * 0.66)
    shade_underlayer()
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
            if group == "Back hair" and not ob.name.startswith(("Arc", "Loose loop", "Wind curl")):
                shade_back(ob)
                continue
            if group == "Fringe":
                # At the parting the overlapping roots read as one continuous surface.
                shade_fringe(ob)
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
    ob.data.vertices.foreach_set(
        "co", (studio.metric(points) - np.asarray(ob.location)).astype("f").ravel()
    )
    ob.data.update()


def curl_tip(grid, ringlet):
    # Wrap the free end around the final bend. The outer loop turns down
    # beside the wing, while the lower curl turns out over the sash.
    center = grid.mean(axis=1)
    tangent = unit(np.gradient(center, axis=0))
    guide = [-1, 0, 0] if ringlet else [0, np.sign(center[-1, 0]), 0]
    normal = unit(np.cross(guide, tangent))
    across = np.cross(tangent, normal)
    t = np.linspace(0, 1, len(center))
    a = angles(grid.shape[1]).T
    radius = (34 if ringlet else 67) * (1 - t) + 0.08
    section = across[:, None] * np.sin(a) + 0.62 * normal[:, None] * np.cos(a)
    bend = smooth(0.53, 0.72, t) if ringlet else smooth(0.794, 0.854, t)
    grid += bend[:, None, None] * (center[:, None] + radius[:, None, None] * section - grid)


def drape(ob):
    # Fit the side waves between the folded wings and the resting sleeves
    # after the head and the costume have reached their final proportions.
    points = studio.vertices(ob)
    x, y, z = points.T
    if y.max() < 850 or z.min() >= 0 or ob.name.startswith(INNER_LOCKS):
        return
    u = abs(x)
    gather = smooth(852, 1225, y) * smooth(2860, 2258, y)
    gather *= smooth(98, 236, u) * smooth(0, -42, z)
    outside = smooth(-144, 25, u + z)
    sleeve = 211 + 331 * smooth(1039, 1625, y) + 31 * smooth(1719, 2228, y)
    z -= 0.75 * gather * 53 * np.logaddexp(0, (sleeve + z) / 53)
    # Turn the wider section forward over the trailing edge of the wing.
    elbow = smooth(1335, 1503, y) * smooth(1724, 1526, y)
    z += 17 * gather * elbow * smooth(399, 539, u)
    x += np.sign(x) * gather * outside * smooth(1658, 1358, y) * 47 * np.logaddexp(0, (75 - z - u) / 47)
    # Flare across the shoulder blades, then draw the wisps back over the
    # train. Bend each lock and its embedded line work in the same space.
    back = smooth(-264, -392, z) * smooth(435, 226, u)
    mantle = back * smooth(595, 997, y) * smooth(1518, 1009, y)
    x += 0.286 * x * mantle
    z -= 0.349 * u * mantle
    fall = smooth(1287, 1602, y)
    wave = 37 * np.sin((y - 1356) / 136) * (0.45 + 0.55 * smooth(-429, -566, z))
    x += back * fall * wave
    if ob.users_collection[0].name == "Back hair":
        x -= np.sign(x) * 0.29 * np.maximum(0, u - 401) * fall
        family = ob.name.removesuffix(" 2")
        if family in {"Sash curl", "Outer ringlet"}:
            curl_tip(rings(ob, points), family == "Outer ringlet")
    set_points(ob, points)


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


def long_hair(group, x, y, z):
    # Keep the shoulder curls anchored to the chest while the exposed layer
    # follows the turn through the nape and continues past the heavy ends.
    outer = group == "Back hair"
    exposed = smooth(-133, -302, z) * smooth(409, 198, abs(x)) if outer else 0
    shoulder = smooth(766, 881, y)
    nape = smooth(585, 991, y)
    fall = smooth(1190, 1560, y)
    ends = smooth(1600, 2060, y)
    loose = smooth(1625, 2043, y) * smooth(-402, -567, z) if outer else 0
    weights = {
        "Head": (1 - shoulder) * (1 - exposed) + (1 - nape) * exposed,
        "Chest": (shoulder - fall) * (1 - exposed),
        "Nape": (nape - fall) * exposed,
        "Hair": fall - ends,
        "Ends": ends * (1 - loose),
        "Curl": ends * loose,
    }
    # Only the hair between the spars follows a folding wing. Release it
    # gradually below the shoulders so the curls retain their length.
    gather = smooth(752, 1020, y) * smooth(1780, 1210, y)
    gather *= smooth(30, 122, -z - abs(x))
    contact = gather * np.minimum(1, abs(x) / np.maximum(82, -0.70 * z))
    for joint in weights:
        weights[joint] *= 1 - contact
    support = "Mantle." if outer else "Wing."
    weights[support + "L"] = contact * (x > 0)
    weights[support + "R"] = contact * (x < 0)
    return weights


def skin_weights(group, points, hand_edges=None):
    x, y, z = points.T
    if group == "Back hair" and y.max() < 807 and abs(x.mean()) > 210:
        side = "L" if x.mean() > 0 else "R"
        free = smooth(239, 397, abs(x))
        return {"Head": 1 - free, "Wisp." + side: free}
    if group in {"Back hair", "Underlayer"}:
        return long_hair(group, x, y, z)
    weights = binding.weights(group, points, hand_edges)
    if group == "Arms":
        # Interpolate between neighbouring turns. Keep the elbow and wrist blends intact.
        side = "L" if x.mean() > 0 else "R"
        radius = weights["Radius." + side]
        shaft = weights["Forearm." + side] + radius
        turn = TWIST_STEPS * np.divide(radius, shaft, out=np.zeros_like(shaft), where=shaft > 0)
        joints = ["Forearm", *(f"Twist.{i}" for i in range(1, TWIST_STEPS)), "Radius"]
        for i, joint in enumerate(joints):
            weights[joint + "." + side] = shaft * np.maximum(0, 1 - abs(turn - i))
    if group == "Fringe":
        # Slide the tips over the collar while keeping the roots on the head.
        contact = 0.73 * smooth(759, 953, y) * smooth(50, 140, z)
        if contact.any():
            weights = {joint: w * (1 - contact) for joint, w in weights.items()}
            side = "L" if x.mean() > 0 else "R"
            weights["LockTip." + side] = contact
    return weights


def curls(arm):
    model = Sculpture()
    model.group = "Fringe"
    # The outer lock peels away from the shoulder and clears the silk
    # as the raised arm turns the palm over.
    trail = [
        (165, 626, -112, 6, 5, 39),
        (254, 731, -112, 24, 12, 42),
        (320, 815, -91, 34, 15, 32),
        (375, 903, -61, 42, 17, 22),
        (395, 990, -49, 43, 17, 20),
        (390, 1062, -62, 34, 13, 13),
        (368, 1125, -96, 20, 9, 21),
        (349, 1178, -122, 8, 4, 29),
        (354, 1211, -144, 0.06, 0.06, 32),
    ]
    streamer = [
        (150, 592, -184, 6, 5, 42),
        (259, 719, -163, 29, 14, 38),
        (371, 830, -135, 44, 16, 24),
        (442, 939, -98, 41, 18, 27),
        (489, 1051, -105, 37, 16, 35),
        (503, 1158, -131, 33, 15, 41),
        (490, 1277, -184, 32, 14, 42),
        (522, 1412, -242, 26, 11, 36),
        (602, 1542, -291, 14, 6, 21),
        (651, 1627, -293, 0.1, 0.1, 11),
    ]
    shoulder_loop = [
        (195, 626, -154, 1, 1, 43),
        (256, 711, -148, 8, 5, 36),
        (339, 779, -121, 11, 6, 33),
        (468, 860, -117, 12, 6, 32),
        (542, 949, -108, 12, 6, 43),
        (562, 1036, -112, 10, 5, 50),
        (548, 1102, -128, 7, 4, 66),
        (501, 1157, -162, 6, 3, 93),
        (445, 1172, -175, 0.08, 0.08, 110),
    ]
    wisp = [
        (223, 611, -123, 0.1, 0.1, 45),
        (263, 709, -108, 6, 4, 39),
        (320, 781, -74, 9, 5, 47),
        (411, 846, -59, 8, 4, 45),
        (486, 907, -50, 6, 4, 36),
        (513, 977, -45, 4, 3, 29),
        (507, 1026, -49, 0.1, 0.1, 24),
    ]
    breaking_wave = [
        (171, 564, -170, 1, 1, 45),
        (226, 656, -164, 19, 10, 50),
        (290, 759, -108, 29, 13, 40),
        (338, 829, -77, 23, 10, 45),
        (394, 864, -76, 15, 8, 54),
        (437, 875, -97, 9, 5, 65),
        (471, 869, -116, 4, 3, 72),
        (491, 854, -132, 0.05, 0.05, 83),
    ]
    loose_ribbon = [
        (173, 557, -125, 0.1, 0.1, 42),
        (257, 685, -159, 6, 3, 35),
        (323, 770, -160, 10, 5, 35),
        (413, 816, -165, 11, 5, 46),
        (486, 880, -179, 10, 4, 41),
        (541, 969, -200, 8, 4, 31),
        (547, 1043, -205, 7, 3, 32),
        (525, 1103, -192, 5, 3, 41),
        (463, 1144, -186, 0.08, 0.08, 51),
    ]
    windward = [
        (123, 667, -137, 9, 6, 43),
        (288, 870, -159, 26, 11, 43),
        (391, 994, -186, 34, 14, 40),
        (381, 1192, -147, 44, 15, 25),
        (402, 1340, -137, 49, 24, 24),
        (516, 1494, -176, 28, 13, 36),
        (535, 1639, -198, 22, 9, 28),
        (474, 1751, -204, 14, 7, 14),
        (452, 1822, -241, 6, 3, 23),
        (485, 1889, -278, 0.1, 0.1, 31),
    ]
    returning = [
        (149, 663, -155, 9, 6, 28),
        (277, 810, -129, 30, 16, 38),
        (392, 1023, -143, 44, 18, 29),
        (425, 1198, -197, 37, 16, 25),
        (520, 1319, -253, 36, 18, 41),
        (653, 1405, -291, 29, 14, 47),
        (708, 1477, -303, 23, 11, 40),
        (684, 1543, -311, 21, 10, 33),
        (633, 1602, -329, 24, 10, 29),
        (644, 1675, -331, 24, 11, 28),
        (736, 1762, -317, 21, 10, 35),
        (767, 1823, -319, 14, 7, 39),
        (743, 1875, -339, 6, 3, 46),
        (688, 1894, -360, 0.1, 0.1, 53),
    ]
    ripple = [
        (157, 669, -120, 9, 6, 37),
        (283, 821, -203, 26, 14, 39),
        (392, 990, -240, 37, 21, 35),
        (464, 1181, -248, 36, 20, 31),
        (556, 1323, -267, 37, 18, 36),
        (671, 1406, -272, 32, 15, 49),
        (701, 1467, -284, 27, 12, 45),
        (676, 1537, -301, 24, 11, 38),
        (624, 1609, -322, 26, 12, 31),
        (655, 1690, -326, 25, 12, 36),
        (735, 1763, -305, 22, 10, 38),
        (748, 1820, -304, 14, 7, 39),
        (712, 1868, -317, 7, 3, 43),
        (655, 1879, -351, 0.1, 0.1, 47),
    ]
    drift = [
        (265, 886, -206, 6, 3, 44),
        (417, 1093, -265, 12, 7, 39),
        (487, 1265, -245, 11, 6, 49),
        (598, 1363, -238, 12, 5, 41),
        (707, 1420, -236, 11, 4, 34),
        (741, 1482, -229, 10, 4, 26),
        (721, 1542, -246, 7, 3, 33),
        (646, 1601, -269, 5, 2, 45),
        (613, 1655, -294, 0.1, 0.1, 44),
    ]
    for name, locks, sign, thin in (
        ("Ripple", ripple, 1, False),
        ("Drift", drift, 1, True),
        ("Breaking wave", breaking_wave, 1, False),
        ("Loose ribbon", loose_ribbon, 1, True),
        ("Windward curl", windward, 1, False),
        ("Return curl", returning, -1, False),
        ("Sash curl", streamer, -1, False),
        ("Outside lock", trail, -1, False),
        ("Shoulder loop", shoulder_loop, -1, True),
        ("Shoulder wisp", wisp, -1, True),
    ):
        path = [(x * sign, y, z, w, d, roll * sign) for x, y, z, w, d, roll in locks]
        part, grid = hair.lock(model, name, path, thin=thin)
        pigment = silver.silk_planes(grid)
        # Reflected light from the sleeves reaches the underside of the curl.
        _, s, c = silver.lock_coordinates(grid)
        sky = smooth(918, 1432, grid[..., 1]) * smooth(0.16, -0.8, c)
        pigment = mix(pigment, "fcf9ff", sky * (0.65 - 0.32 * s * s))
        part.colors[:] = pigment.reshape(-1, 3)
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
        # Let the long outer waves flex below the wing roots.
        free = smooth(1240, 1690, p[:, 1])
        rigging.skin(
            obj,
            arm,
            {
                "Head": (1 - t) * (1 - lock),
                "Lock." + side: lock,
                "SideWave." + side: t * (1 - lock) * (1 - free),
                "WaveTip." + side: (1 - lock) * free,
            },
        )
        look.outline(obj, part.group, ink)
