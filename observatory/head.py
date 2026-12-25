"""Shape the observatory portrait in the drawing's coordinates before binding."""

import bpy
import look
import numpy as np
import portrait
import studio

import hair
import horns
from export import linear
from face import eye_color, eye_height, skin_depth
from mesh import Sculpture, bell, smooth


def fringe(model):
    model.group = "Fringe"
    # The portrait camera mirrors the drawing. The long lock passes in front
    # of the shorter one and finishes just above the bridge of the nose.
    hair.lock(
        model,
        "Centre underlock",
        [
            (0, 232, 126, 1, 1, 0),
            (0, 287, 193, 46, 20, 0),
            (0, 374, 245, 56, 19, 0),
            (0, 454, 258, 52, 17, 0),
            (2, 520, 256, 42, 14, 1),
            (1, 574, 248, 26, 12, 1),
            (-7, 603, 239, 11, 6, 2),
            (-18, 617, 233, 0.1, 0.1, 4),
        ],
        tone=0.15,
    )
    hair.lock(
        model,
        "Sickle",
        [
            (-3, 248, 146, 1, 1, 0),
            (-22, 285, 215, 30, 16, -5),
            (-31, 367, 252, 40, 16, -5),
            (-34, 459, 274, 34, 15, -7),
            (-30, 532, 271, 26, 14, -7),
            (-21, 579, 258, 17, 9, -6),
            (6, 606, 249, 8, 6, -4),
            (34, 620, 239, 0.08, 0.08, -3),
        ],
        root_segments=2,
    )
    hair.lock(
        model,
        "Centre fringe",
        [
            (3, 245, 144, 0.2, 0.2, 0),
            (17, 290, 226, 25, 16, 4),
            (29, 367, 263, 40, 16, 6),
            (32, 454, 287, 39, 14, 7),
            (28, 520, 284, 31, 12, 8),
            (12, 566, 270, 20, 10, 9),
            (-7, 603, 253, 10, 7, 11),
            (-32, 621, 236, 0.06, 0.06, 12),
        ],
        root_segments=2,
    )
    hair.lock(
        model,
        "Crossing wisp",
        [
            (3, 321, 218, 0.1, 0.1, 0),
            (11, 398, 291, 5, 3, 1),
            (12, 468, 303, 6, 3, 3),
            (4, 537, 303, 5, 3, 5),
            (-14, 578, 279, 3, 2, 7),
            (-36, 596, 255, 0.1, 0.1, 8),
        ],
        thin=True,
    )
    for side in (1, -1):
        temples(model, side)


def temples(model, side):
    def lock(name, path, **options):
        hair.lock(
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
            (232, 465, -6, 51, 19, 91),
            (238, 518, -26, 38, 14, 95),
            (240, 543, -53, 22, 11, 101),
            (231, 559, -109, 0.1, 0.1, 114),
        ],
        tone=0.025,
    )
    lock(
        "Temple arch",
        [
            (6, 250, 142, 1, 1, 8),
            (40, 265, 194, 37, 19, 12),
            (75, 306, 226, 52, 23, 16),
            (100, 381, 232, 52, 21, 21),
            (112, 455, 204, 43, 19, 28),
            (129, 512, 164, 31, 12, 35),
            (148, 548, 131, 13, 7, 38),
            (170, 566 - 6 * side, 91, 0.05, 0.05, 42),
        ],
        root_segments=3,
    )
    lock(
        "Brow wisp",
        [
            (34, 276, 182, 0.1, 0.1, 12),
            (62, 345, 246, 12, 5, 16),
            (71, 427, 238, 9, 5, 19),
            (77, 505, 220, 5, 4, 18),
            (88, 564 - 5 * side, 187, 0.1, 0.1, 25),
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
            (191, 610, 96, 39, 14, 48),
            (169, 646, 126, 26, 12, 43),
            (150, 670, 154, 11, 7, 36),
            (118, 693 + side * 4, 174, 0.06, 0.06, 28),
        ],
    )
    lock(
        "Temple filament",
        [
            (154, 353, 166, 0.1, 0.1, 24),
            (165, 465, 169, 9, 5, 36),
            (173, 575, 134, 9, 5, 34),
            (158, 625, 146, 6, 3, 32),
            (129, 660, 164, 0.1, 0.1, 27),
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
            (168, 740, 122, 29, 13, 36),
            (132, 786, 153, 14, 8, 31),
            (95, 801 + side * 3, 172, 0.1, 0.1, 27),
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


def side_waves(model):
    # Pull the loops behind the ears closer to the nape. The fine strokes
    # follow the same bend as the strands they sit on.
    for group in ("Back hair", "Underlayer"):
        for obj in bpy.data.collections[group].objects:
            p = studio.vertices(obj)
            x, y, z = p.T
            if group == "Back hair":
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
    hair.lock(
        model,
        "Crest curl",
        [
            (-6, 304, 147, 1, 1, 0),
            (-14, 269, 166, 6, 4, -9),
            (-38, 228, 168, 12, 8, -19),
            (-57, 186, 171, 14, 9, -26),
            (-52, 154, 158, 13, 8, -31),
            (-30, 131, 140, 11, 7, -34),
            (-2, 127, 117, 8, 5, -33),
            (28, 137, 96, 4, 3, -30),
            (45, 157, 82, 0.05, 0.05, -27),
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
    # Resample the painted iris inside the existing lid seam. Keep the whites
    # and tear ducts fixed while rounding the pupil and opening the lower arc.
    for obj in bpy.data.collections["Eyes"].objects:
        x, y, _ = studio.vertices(obj).T
        side = np.sign(x.mean())
        u = abs(x)
        center = 94.6 + 0.4 * side
        dx, dy = u - center, y - eye_height(center, 599.4, side)
        iris = smooth(47, 35, np.hypot(dx, dy))
        u += (0.08 * dx + 1.2) * iris
        y += dy * iris * (0.075 + 0.52 * bell(dy, 0, 10) * bell(dx, 0, 10))
        pigment = eye_color(u, y - eye_height(u, 0, side), side)
        look.attr(obj.data, "Pigment", linear(pigment))


def face_contour(points):
    x, y, _ = points.T
    # Narrow the eye sockets with the irises and lashes and ease the cheek
    # into the chin below the mouth.
    eye = smooth(375, 523, y) * smooth(675, 637, y)
    cheek = smooth(628, 665, y) * smooth(744, 695, y)
    x *= 1 - 0.055 * eye - 0.045 * cheek - 0.065 * bell(y, 754, 18)
    y -= (3.8 + 0.055 * (y - 598)) * eye
    y -= 0.128 * np.maximum(y - 654, 0)


def fit_face():
    # Apply the same warp to the rest mesh and every expression, including
    # the corrective keys that keep the lids on the skin during a blink.
    for group in ("Face", "Eyes", "Eyelids"):
        for obj in bpy.data.collections[group].objects:
            keys = obj.data.shape_keys
            layers = [obj.data.vertices]
            if keys:
                layers.extend(key.data for key in keys.key_blocks)
            origin = np.asarray(obj.location)
            for layer in layers:
                coords = np.empty((len(layer), 3), "f")
                layer.foreach_get("co", coords.ravel())
                p = (coords + origin - studio.ORIGIN) @ studio.BASIS.T / studio.UNIT
                if obj.name == "Smile":
                    x, y, z = p.T
                    width = np.max(abs(x))
                    u = x * (0.61 + 0.35 * smooth(22, 40, width))
                    z += skin_depth(u, y) - skin_depth(x, y)
                    x[:] = u
                face_contour(p)
                layer.foreach_set("co", (studio.metric(p) - origin).astype("f").ravel())
            obj.data.update()
