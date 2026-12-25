"""Shape the observatory portrait in the drawing's coordinates before binding."""

import bpy
import look
import numpy as np
import portrait
import silver
import studio

import hair
import horns
from export import linear
from face import eye_height, skin_depth, upper
from mesh import Sculpture, bell, mix, smooth


def fringe(model):
    model.group = "Fringe"
    # The portrait camera mirrors the drawing. The long lock passes in front
    # of the shorter one and finishes just above the bridge of the nose.
    silver.lock(
        model,
        "Centre underlock",
        [
            (0, 232, 126, 1, 1, 0),
            (0, 287, 193, 46, 20, 0),
            (0, 374, 245, 56, 19, 0),
            (0, 454, 258, 52, 17, 0),
            (2, 520, 256, 42, 14, 1),
            (1, 557, 248, 23, 11, 1),
            (-7, 578, 241, 10, 5, 2),
            (-12, 588, 233, 0.1, 0.1, 4),
        ],
        tone=0.15,
    )
    silver.lock(
        model,
        "Sickle",
        [
            (3, 247, 146, 1, 1, 0),
            (21, 285, 216, 30, 16, 5),
            (37, 367, 265, 36, 15, 5),
            (43, 454, 285, 31, 14, 7),
            (32, 526, 286, 25, 11, 7),
            (10, 575, 274, 16, 8, 6),
            (-17, 602, 254, 8, 5, 4),
            (-41, 616, 238, 0.08, 0.08, 3),
        ],
        root_segments=2,
    )
    silver.lock(
        model,
        "Centre fringe",
        [
            (-3, 245, 144, 0.2, 0.2, 0),
            (-14, 290, 226, 25, 16, -4),
            (-21, 367, 272, 38, 16, -5),
            (-24, 454, 293, 37, 14, -7),
            (-19, 520, 280, 32, 12, -8),
            (-11, 566, 258, 19, 10, -9),
            (9, 598, 244, 7, 5, -11),
            (32, 615, 234, 0.06, 0.06, -12),
        ],
        root_segments=2,
    )
    silver.lock(
        model,
        "Crossing wisp",
        [
            (1, 269, 190, 0.1, 0.1, 0),
            (16, 337, 286, 6, 3, -1),
            (27, 422, 305, 9, 4, -2),
            (19, 485, 314, 8, 4, -5),
            (-4, 524, 305, 6, 3, -7),
            (-38, 543, 281, 0.1, 0.1, -8),
        ],
        thin=True,
    )
    for side in (1, -1):
        temples(model, side)


def temples(model, side):
    def lock(name, path, **options):
        silver.lock(
            model, name, [(x * side, y, z, w, d, roll * side) for x, y, z, w, d, roll in path], **options
        )

    # The two arches meet the crest at the crown. Leave a wedge of skin
    # between the brow strand and the central locks on either side.
    lock(
        "Temple sweep",
        [
            (5, 235, 105, 0.1, 0.1, 36),
            (61, 216, 115, 45, 14, 49),
            (131, 238, 93, 61, 20, 62),
            (183, 288, 74, 66, 21, 69),
            (216, 373, 31, 57, 26, 84),
            (232, 460, -6, 51, 19, 91),
            (237, 508, -26, 37, 14, 95),
            (237, 529, -53, 19, 10, 101),
            (226, 544, -107, 0.1, 0.1, 114),
        ],
        tone=0.025,
        steps=12,
    )
    lock(
        "Temple arch",
        [
            (6, 250, 142, 1, 1, 8),
            (40, 265, 194, 37, 19, 12),
            (75, 306, 226, 52, 23, 16),
            (100, 381, 232, 52, 21, 21),
            (116, 455, 204, 43, 19, 28),
            (128, 513, 175, 29, 12, 35),
            (143, 552, 140, 13, 7, 38),
            (155, 579 - 5 * side, 101, 0.05, 0.05, 42),
        ],
        root_segments=3,
    )
    lock(
        "Brow wisp",
        [
            (34, 276, 182, 0.1, 0.1, 12),
            (64, 345, 246, 13, 5, 16),
            (74, 427, 238, 10, 5, 19),
            (85, 512, 220, 6, 4, 18),
            (98, 567 - 4 * side, 183, 0.1, 0.1, 25),
        ],
        thin=True,
    )
    lock(
        "Outer brow wisp",
        [
            (98, 372, 206, 0.1, 0.1, 24),
            (103, 459, 223, 8, 4, 21),
            (112, 514, 194, 6, 3, 22),
            (133, 559 - 6 * side, 156, 0.1, 0.1, 26),
        ],
        thin=True,
    )
    lock(
        "Cheek frame",
        [
            (13, 247, 119, 0.1, 0.1, 10),
            (75, 245, 139, 33, 19, 13),
            (131, 287, 172, 48, 21, 26),
            (169, 375, 167, 47, 18, 32),
            (177, 466, 148, 50, 19, 41),
            (194, 552, 102, 42, 15, 51),
            (189, 610, 98, 36, 14, 48),
            (164, 654, 126, 22, 11, 41),
            (136, 678, 159, 9, 6, 34),
            (113, 684, 174, 3.4, 3, 30),
            (98, 681 + side * 3, 177, 0.06, 0.06, 28),
        ],
    )
    lock(
        "Temple filament",
        [
            (154, 353, 166, 0.1, 0.1, 24),
            (165, 465, 169, 9, 5, 36),
            (177, 566, 121, 10, 5, 34),
            (157, 631, 157, 6, 3, 32),
            (125, 660, 175, 0.1, 0.1, 27),
        ],
        thin=True,
    )
    lock(
        "Long side curl",
        [
            (42, 237, 87, 0.1, 0.1, 28),
            (119, 267, 130, 38, 20, 32),
            (180, 352, 109, 50, 25, 40),
            (222, 472, 76, 53, 21, 58),
            (216, 597, 82, 48, 23, 60),
            (194, 679, 99, 41, 19, 46),
            (171, 734, 120, 27, 12, 36),
            (135, 774, 138, 13, 7, 31),
            (99, 785, 149, 4, 3, 28),
            (79, 772 + side * 4, 145, 0.1, 0.1, 27),
        ],
        tone=0.12,
    )
    lock(
        "Shoulder curl",
        [
            (85, 244, 104, 0.1, 0.1, 36),
            (167, 326, 82, 41, 23, 48),
            (207, 437, 36, 48, 28, 54),
            (230, 578, 44, 46, 29, 64),
            (227, 654, 47, 46, 24, 64),
            (220, 712, 48, 43, 19, 55),
            (198, 779, 95, 34, 17, 40),
            (177, 871, 153, 28, 15, 32),
            (176 + side * 5, 937, 193, 19, 10, 28),
            (201 + side * 6, 986, 211, 11, 7, 22),
            (247 + side * 8, 1017, 220, 0.08, 0.08, 17),
        ],
        tone=0.14,
    )
    lock(
        "Shoulder fibre",
        [
            (224, 611, 72, 0.08, 0.08, 52),
            (211, 715, 94, 9, 6, 45),
            (167, 821, 154, 8, 5, 40),
            (142, 916, 196, 6, 3, 35),
            (141 + side * 4, 976, 216, 0.06, 0.06, 23),
        ],
        thin=True,
    )
    lock(
        "Loose side curl",
        [
            (227, 464, 97, 0.1, 0.1, 52),
            (245, 548, 91, 8, 5, 52),
            (239, 633, 110, 9, 5, 48),
            (187, 729, 142, 6, 4, 42),
            (153, 803, 174, 8, 4, 35),
            (154, 871, 195, 5, 3, 30),
            (163, 914, 204, 0.08, 0.08, 28),
        ],
        thin=True,
    )
    if side > 0:
        # A broad lock slips in front of the free ear and fans out below it.
        lock(
            "Temple fall",
            [
                (154, 327, 94, 0.1, 0.1, 48),
                (212, 419, 83, 24, 13, 54),
                (248, 493, 72, 36, 16, 57),
                (275, 570, 60, 37, 18, 55),
                (286, 645, 52, 34, 17, 49),
                (282, 719, 40, 31, 16, 34),
                (290, 788, 17, 21, 10, 27),
                (321, 837, -8, 10, 5, 19),
                (344, 849, -28, 0.1, 0.1, 10),
            ],
            tone=0.16,
        )
        lock(
            "Temple loop",
            [
                (180, 376, 113, 0.1, 0.1, 42),
                (245, 460, 89, 6, 4, 55),
                (282, 575, 104, 7, 4, 51),
                (295, 654, 84, 5, 3, 38),
                (283, 711, 61, 3, 2, 33),
                (286, 743, 22, 0.08, 0.08, 32),
            ],
            thin=True,
        )


def side_waves(model):
    # Replace the loose arcs above the shoulders, including the two strokes
    # on each wave. Leave the long locks attached to the back of the head.
    for group in ("Back hair", "Underlayer"):
        for obj in list(bpy.data.collections[group].objects):
            p = studio.vertices(obj)
            x, y, z = p.T
            if group == "Back hair":
                if y.max() < 850 and abs(x.mean()) > 210:
                    bpy.data.objects.remove(obj, do_unlink=True)
                    continue
                outer = smooth(201, 356, abs(x)) * smooth(991, 836, y)
                y += outer * ((30 - 13 * np.sign(x)) * bell(y, 581, 112) - 23 * bell(y, 791, 90))
                x -= np.sign(x) * outer * (38 - 20 * bell(y, 606, 72))
                z += 34 * outer
            # Part the hair around the ears, behind the two shoulder locks.
            ear = smooth(439, 566, y) * smooth(777, 676, y)
            z -= 63 * ear * smooth(85, 153, abs(x)) * smooth(-265, -116, z)
            portrait.set_points(obj, p)
    model.group = "Back hair"
    for side in (1, -1):
        silver.ear_locks(model, side)
        hair.lock(
            model,
            "Ear curtain",
            [
                (157 * side, 344, -85, 1, 1, 69 * side),
                (215 * side, 490, -90, 42, 30, 59 * side),
                (239 * side, 615, -135, 51, 35, 45 * side),
                (262 * side, 692, -133, 45, 24, 40 * side),
                (291 * side, 763, -118, 39, 20, 34 * side),
                (333 * side, 836, -135, 30, 15, 39 * side),
                (362 * side, 912, -166, 12, 7, 45 * side),
                (349 * side, 991, -194, 0.1, 0.1, 54 * side),
            ],
            tone=0.15,
        )


def crown(model):
    model.group = "Parting"
    silver.lock(
        model,
        "Crest curl",
        [
            (-1, 293, 178, 0.15, 0.15, 0),
            (15, 255, 174, 8, 5, 9),
            (30, 216, 168, 15, 8, 19),
            (33, 181, 163, 15, 9, 26),
            (15, 149, 153, 12, 8, 31),
            (-13, 128, 139, 11, 7, 34),
            (-47, 123, 118, 9, 5, 33),
            (-70, 133, 109, 5, 3, 29),
            (-82, 157, 107, 0.05, 0.05, 23),
        ],
        steps=11,
    )
    model.group = "Horns"
    # Radius tapers more rapidly above the bend. Stagger the two tips in
    # depth so both remain visible when the dragon turns into profile.
    rings = np.array(
        [
            (266, 65, -183, 93, -65, 0.09),
            (243, 84, -154, 111, -68, 11),
            (223, 109, -127, 134, -71, 18),
            (212, 142, -106, 162, -67, 24),
            (211, 178, -92, 195, -61, 31),
            (222, 215, -86, 229, -55, 37),
            (240, 252, -85, 261, -51, 43),
            (256, 290, -82, 295, -50, 53),
            (269, 332, -85, 335, -55, 62),
            (250, 375, -91, 375, -58, 64),
            (205, 410, -89, 410, -53, 57),
            (152, 438, -78, 438, -37, 40),
        ]
    )
    horns.horn(model, rings[:, [0, 1, 2, 5]], 1, "L")
    horns.horn(model, rings[:, [0, 3, 4, 5]], -1, "R")


def comb():
    model = Sculpture()
    fringe(model)
    crown(model)
    side_waves(model)
    for group in ("Fringe", "Parting", "Horns"):
        for obj in list(bpy.data.collections[group].objects):
            bpy.data.objects.remove(obj, do_unlink=True)
    for part in model.parts:
        obj = portrait.surface(part)
        obj.data.materials.append(bpy.data.materials["Dragon · " + part.finish.name.title()])
    # Lift the rim with its piping while keeping the lower seam on the bodice.
    for name in ("Stand collar", "Rim", "Fold"):
        obj = bpy.data.objects[name]
        p = studio.vertices(obj)
        p[:, 1] -= (32 + 12 * bell(p[:, 0], 0, 31)) * smooth(860, 828, p[:, 1])
        portrait.set_points(obj, p)


def iris():
    for obj in bpy.data.collections["Eyes"].objects:
        x, y, _ = studio.vertices(obj).T
        side = np.sign(x.mean())
        u = abs(x)
        center = 92.5 + 0.4 * side
        dx, dy = u - center, y - eye_height(center, 601.3, side)
        lid = y - eye_height(u, upper(u), side)
        white = mix("fffcff", "c2acc1", 0.66 * smooth(19, 14, lid) + 0.31 * smooth(13, 0, lid))
        white = mix(white, "c87985", 0.53 * smooth(61, 49, u) + 0.37 * smooth(138, 156, u))

        # A single pool of reflected light, bounded by the curved lower rim.
        r = np.hypot(dx / 30.6, (dy + 3.6) / 31.5)
        violet = mix("786196", "a89ad0", smooth(-18, 4, dy))
        violet = mix(violet, "33233e", 0.53 * smooth(9, 0, lid))
        arc = dy - 0.014 * (dx + 1.4) ** 2
        pool = mix("d0c4e9", "efe5fa", smooth(-1, 26, dy))
        violet = mix(violet, pool, smooth(-1.3, 1, arc))
        rim = mix("29172d", "634d63", smooth(6, 29, dy))
        rim = mix(rim, "e4d5ee", 0.79 * bell(dy, 13, 3.5))
        violet = mix(violet, rim, smooth(0.902, 0.961, r))
        pigment = mix(white, violet, smooth(1.023, 0.98, r))
        pigment = mix(pigment, "392037", 0.58 * smooth(3.8, 0, lid))

        # Keep the small vertical pupil legible. The upper lid clips the reflection.
        pupil = np.hypot(dx / 3.55, dy / 6.1)
        pigment = mix(pigment, "231529", smooth(1.19, 0.84, pupil))
        pigment = mix(pigment, "a68ab4", 0.73 * bell(dx, -0.6, 1.4) * bell(dy, 1.8, 3.3))
        light = np.hypot((dx + side * 14) / 4.6, (dy + 16 - 0.19 * (dx * side + 14)) / 2.3)
        pigment = mix(pigment, "fffaff", 0.87 * smooth(1.33, 0.69, light))
        look.attr(obj.data, "Pigment", linear(pigment))


def face_contour(points):
    x, y, _ = points.T
    # Narrow the eye sockets with the irises and lashes and ease the cheek
    # into the chin below the mouth.
    eye = smooth(375, 523, y) * smooth(675, 637, y)
    cheek = smooth(628, 665, y) * smooth(744, 695, y)
    # Round the arch over the iris and let the outer corner drop with the
    # wing of the eyelash. The same adjustment keeps the lid seam closed.
    corner = smooth(109, 154, abs(x)) * bell(y, 584, 66)
    x *= 1 - 0.032 * eye - 0.045 * cheek - 0.065 * bell(y, 754, 18)
    y -= (3.8 + 0.055 * (y - 598) - 6.8 * corner) * eye
    y -= 0.128 * np.maximum(y - 654, 0)


def fit_face():
    # Apply the same warp to the rest mesh and every expression, including
    # the corrective keys that keep the lids on the skin during a blink.
    for group in ("Face", "Eyes", "Eyelids"):
        for obj in bpy.data.collections[group].objects:
            if group == "Eyes":
                pigment = look.read(obj.data, "Pigment")
                look.attr(obj.data, "Portrait", pigment * (0.91, 0.9, 0.79))
                look.attr(obj.data, "Fire", np.zeros_like(pigment))
            elif (group == "Eyelids" and not obj.name.startswith("Blush")) or obj.name == "Smile":
                look.attr(obj.data, "Portrait", look.read(obj.data) * (0.59, 0.48, 0.57))
            keys = obj.data.shape_keys
            layers = [obj.data.vertices]
            if keys:
                layers.extend(key.data for key in keys.key_blocks)
            origin = np.asarray(obj.location)
            for layer in layers:
                coords = np.empty((len(layer), 3), "f")
                layer.foreach_get("co", coords.ravel())
                p = (coords + origin - studio.ORIGIN) @ studio.BASIS.T / studio.UNIT
                x, y, z = p.T
                if obj.name == "Smile":
                    width = np.max(abs(x))
                    u = x * (0.52 + 0.44 * smooth(22, 40, width))
                    v = y - 5.4 + 3.3 * (x / width) ** 2 * smooth(28, 21, width)
                    z += skin_depth(u, v) - skin_depth(x, y)
                    x[:] = u
                    y[:] = v
                elif obj.name.startswith(("Upper lash", "Wing", "Outer lash")):
                    wing = smooth(138, 175, abs(x))
                    x += np.sign(x) * 14 * wing
                    y -= 3.4 * wing
                    z += 38 * wing
                face_contour(p)
                layer.foreach_set("co", (studio.metric(p) - origin).astype("f").ravel())
            obj.data.update()
