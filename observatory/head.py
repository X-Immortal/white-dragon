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
            (40, 367, 266, 40, 16, 5),
            (46, 449, 288, 33, 15, 7),
            (35, 522, 289, 29, 12, 7),
            (9, 569, 274, 20, 9, 6),
            (-15, 596, 260, 10, 6, 4),
            (-33, 607, 244, 5, 3, 3),
            (-47, 607, 226, 0.08, 0.08, 2),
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
            (-26, 454, 293, 39, 16, -7),
            (-19, 520, 280, 32, 12, -8),
            (-15, 565, 258, 21, 11, -9),
            (4, 598, 245, 8, 5, -11),
            (34, 619, 233, 0.06, 0.06, -12),
        ],
        root_segments=2,
    )
    silver.lock(
        model,
        "Crossing wisp",
        [
            (1, 269, 190, 0.1, 0.1, 0),
            (16, 337, 286, 6, 3, -1),
            (24, 426, 311, 8, 4, -2),
            (14, 489, 316, 7, 4, -5),
            (-13, 526, 302, 5, 3, -7),
            (-52, 546, 271, 0.1, 0.1, -8),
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
            (99 - 6 * side, 381, 232, 54, 20, 21),
            (112 - 10 * side, 455, 211, 49, 22, 28),
            (125 - 9 * side, 513, 184, 34, 14, 35),
            (141 - 6 * side, 552, 148, 18, 8, 38),
            (157 - 3 * side, 577 + 7 * side, 122, 0.05, 0.05, 42),
        ],
        root_segments=3,
    )
    lock(
        "Brow wisp",
        [
            (34, 276, 182, 0.1, 0.1, 12),
            (64, 345, 246, 13, 5, 16),
            (76 - 5 * side, 427, 240, 10, 5, 19),
            (83 - 7 * side, 510, 225, 7, 4, 18),
            (89 - 6 * side, 556 + 6 * side, 189, 0.1, 0.1, 25),
        ],
        thin=True,
    )
    lock(
        "Outer brow wisp",
        [
            (98, 372, 206, 0.1, 0.1, 24),
            (108 - 10 * side, 459, 224, 8, 4, 21),
            (121 - 11 * side, 514, 204, 6, 3, 22),
            (139 - 12 * side, 561 + 6 * side, 166, 0.1, 0.1, 26),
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
            (190, 552, 108, 45, 17, 51),
            (184, 610, 105, 34, 14, 48),
            (164, 654 - 7 * side, 128, 19, 9, 41),
            (139, 681 - 9 * side, 153, 9, 5, 34),
            (113, 695 - 11 * side, 173, 4, 3, 30),
            (90 + 6 * side, 696 - 13 * side, 180, 0.06, 0.06, 28),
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
    # The free side curls back towards the jaw. The other side falls past
    # the clasp in a narrower, nearly vertical lock.
    pinned = side < 0
    lock(
        "Long side curl",
        [
            (42, 237, 87, 0.1, 0.1, 28),
            (119, 267, 130, 38, 20, 32),
            (180, 352, 109, 50, 25, 40),
            (222, 472, 76, 53, 21, 58),
            (216, 597, 82, 48, 23, 60),
            (201, 675, 103, 40, 17, 46),
            (189 if pinned else 173, 731, 127, 26, 11, 36),
            (164 if pinned else 132, 774, 141, 14, 6, 31),
            (139 if pinned else 91, 788, 157, 5, 3, 28),
            (111 if pinned else 69, 790 if pinned else 765, 161, 0.1, 0.1, 20),
        ],
        tone=0.12,
    )
    loose = [
        (226, 648, 66, 43, 21, 54),
        (212, 719, 91, 40, 18, 47),
        (180, 789, 130, 35, 15, 34),
        (175, 849, 153, 29, 12, 22),
        (188, 902, 165, 21, 9, 20),
        (205, 939, 179, 13, 6, 13),
        (229, 963, 179, 5, 3, 9),
        (254, 969, 177, 0.1, 0.1, 8),
    ]
    tucked = [
        (221, 651, 79, 36, 17, 58),
        (189, 725, 118, 35, 15, 45),
        (159, 805, 144, 29, 13, 34),
        (139, 879, 164, 22, 10, 21),
        (140, 937, 198, 16, 8, 16),
        (156, 979, 220, 10, 5, 16),
        (176, 1004, 227, 4, 2, 19),
        (201, 1022, 218, 0.08, 0.08, 22),
    ]
    lock(
        "Shoulder curl",
        [
            (85, 244, 104, 0.1, 0.1, 36),
            (167, 326, 82, 41, 23, 48),
            (207, 437, 36, 48, 28, 54),
            (230, 578, 44, 46, 29, 64),
            *(tucked if pinned else loose),
        ],
        steps=10,
    )
    lock(
        "Shoulder fibre",
        [
            (211, 588, 80, 0.1, 0.1, 54),
            (216, 671, 95, 10, 5, 46),
            (193, 744, 119, 9, 4, 35),
            (150, 814, 149, 7, 3, 29),
            (117 if pinned else 144, 878, 163, 5, 3, 22),
            (103 if pinned else 148, 918, 193 if pinned else 179, 3, 2, 18),
            (102 if pinned else 191, 956 if pinned else 971, 208 if pinned else 171, 0.06, 0.06, 12),
        ],
        thin=True,
        steps=10,
    )
    lock(
        "Loose side curl",
        [
            (210, 459, 98, 0.1, 0.1, 52),
            (231, 550, 96, 8, 5, 52),
            (233 if pinned else 245, 643, 103, 11, 5, 48),
            (218 if pinned else 238, 721, 132, 9, 4, 39),
            (207, 796, 145, 8, 4, 34),
            (178 if pinned else 201, 854, 155, 6, 4, 27),
            (174 if pinned else 218, 901, 164, 4, 3, 28),
            (188 if pinned else 242, 933 if pinned else 915, 162 if pinned else 145, 0.08, 0.08, 24),
        ],
        thin=True,
        steps=10,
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


def part_at_spars(x, y, z):
    # Sweep the whole lock to one side of the wing. The curled ends can
    # cross the same diagonal again below the spars.
    if y.max() < 805 or y.min() > 1660:
        return
    u = abs(x)
    across = u + z
    shoulder = abs(y - 1120)
    gather = smooth(762, 1007, y) * smooth(1640, 1278, y)
    if np.mean(across[shoulder < shoulder.min() + 78]) > 0:
        # Let the outer arcs hang in the space behind the upper arm.
        front = -156 - 41 * smooth(295, 461, u)
        z += gather * 31 * np.logaddexp(0, (front - z) / 31)
    else:
        # The wing on the clasp side folds closer to the spine.
        space = 167 + 97 * smooth(35, -152, x)
        tuck = gather * 47 * np.logaddexp(0, (across + space) / 47)
        shift = 0.28 * tuck * np.tanh(x / 130)
        x -= shift
        z -= tuck - abs(shift)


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
            if obj.name == "Nape":
                # End the solid undercoat at the shoulder blades. Separate
                # curls carry the silhouette down to the hem of the hair.
                x *= 1 - 0.53 * smooth(533, 1026, y)
                z -= 67 * smooth(718, 1356, y)
                z += 0.86 * (-291 - z) * smooth(1188, 1942, y)
                y -= 618 * smooth(890, 2150, y)
            # Part the hair around the ears, behind the two shoulder locks.
            ear = smooth(439, 566, y) * smooth(777, 676, y)
            z -= 63 * ear * smooth(85, 153, abs(x)) * smooth(-265, -116, z)
            # Clear the collar and the moving shoulder. Apply the same
            # displacement to the ink running down each underlying lock.
            nape = smooth(676, 835, y) * smooth(1110, 901, y)
            z -= 161 * nape * smooth(332, 211, abs(x)) * smooth(-227, -26, z)
            part_at_spars(x, y, z)
            portrait.set_points(obj, p)
    model.group = "Underlayer"
    for side in (1, -1):
        silver.nape_locks(model, side)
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
