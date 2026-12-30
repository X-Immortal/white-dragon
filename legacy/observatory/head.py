"""Shape the observatory portrait in the drawing's coordinates before binding."""

import acting
import bpy
import look
import numpy as np
import portrait
import rigging
import silver
import studio

import hair
import horns
from export import linear
from face import SECTIONS, eye_height, upper
from mesh import Finish, Sculpture, bell, mix, profile, rgb, smooth, xyz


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
            (37, 367, 268, 41, 15, 5),
            (42, 449, 288, 35, 13, 7),
            (33, 522, 287, 27, 11, 7),
            (12, 568, 270, 16, 8, 6),
            (-5, 594, 255, 8, 5, 4),
            (-20, 612, 242, 3.8, 2.6, 3),
            (-37, 622, 227, 0.08, 0.08, 2),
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
            (-24, 454, 293, 37, 15, -7),
            (-20, 520, 278, 31, 11, -8),
            (-12, 565, 257, 17, 9, -9),
            (8, 600, 243, 7, 5, -11),
            (33, 615, 235, 0.06, 0.06, -12),
        ],
        root_segments=2,
    )
    silver.lock(
        model,
        "Crossing wisp",
        [
            (1, 269, 190, 0.1, 0.1, 0),
            (12, 337, 283, 4.3, 3, -1),
            (13, 426, 310, 5.5, 3, -2),
            (7, 490, 309, 4.7, 3, -5),
            (-9, 531, 294, 3, 2, -7),
            (-33, 560, 268, 0.08, 0.08, -8),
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
            (111 - 6 * side, 455, 215, 46, 19, 28),
            (122 - 5 * side, 511, 191, 30, 13, 35),
            (136 - 4 * side, 551, 163, 13, 6, 38),
            (150 - 4 * side, 575 + 5 * side, 147, 0.05, 0.05, 42),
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
        "Brow filament",
        [
            (64, 304, 204, 0.1, 0.1, 16),
            (65, 392, 251, 5, 2.6, 17),
            (67, 468, 250, 6, 3, 16),
            (72 - 3 * side, 521, 227, 3.7, 2.2, 22),
            (84 - 4 * side, 564, 196, 0.09, 0.09, 29),
        ],
        thin=True,
        steps=11,
    )
    lock(
        "Outer brow wisp",
        [
            (98, 372, 206, 0.1, 0.1, 24),
            (106 - 7 * side, 459, 235, 6.5, 4, 21),
            (115 - 9 * side, 514, 214, 5, 3, 22),
            (132 - 10 * side, 568 + 4 * side, 184, 0.1, 0.1, 26),
        ],
        thin=True,
    )
    # Keep the cheek locks clear of the raised outer lashes on both sides.
    recess = 20 if side > 0 else 12
    lock(
        "Cheek frame",
        [
            (13, 247, 119, 0.1, 0.1, 10),
            (75, 245, 139, 33, 19, 13),
            (131, 287, 172, 48, 21, 26),
            (169, 375, 167, 47, 18, 32),
            (177, 466, 148 - 0.2 * recess, 50, 19, 41),
            (195, 552, 94 - recess, 43, 17, 51),
            (189, 610, 87 - 0.8 * recess, 33, 14, 48),
            (168, 649 - 7 * side, 109, 17, 8, 41),
            (147, 672 - 9 * side, 145, 10, 5.6, 34),
            (123, 685 - 11 * side, 169, 4.6, 2.5, 30),
            (97 + 6 * side, 688 - 13 * side, 186, 0.06, 0.06, 28),
        ],
    )
    lock(
        "Temple filament",
        [
            (154, 353, 166, 0.1, 0.1, 24),
            (178, 465, 155, 7.6, 4, 36),
            (195, 566, 97, 7.4, 4, 34),
            (178, 625, 118, 6, 3.6, 32),
            (147, 648, 148, 3.8, 2.1, 30),
            (120, 659, 171, 0.1, 0.1, 27),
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
            (222, 472, 69, 53, 21, 58),
            (216, 597, 64, 48, 23, 60),
            (201, 675, 85, 40, 17, 46),
            (184 if pinned else 175, 731, 106, 26, 11, 45),
            (151 if pinned else 140, 768, 113, 13, 6, 43),
            (118 if pinned else 107, 786, 118, 4.8, 3, 48),
            (89 if pinned else 80, 791 if pinned else 780, 122, 0.1, 0.1, 55),
        ],
        tone=0.12,
    )
    lock(
        "Jaw wisp",
        [
            (205, 524, 106, 0.1, 0.1, 55),
            (213, 609, 93, 9, 5, 46),
            (201, 675, 115, 10, 4, 36),
            (175, 732, 134, 6, 3, 26),
            (145, 761, 132, 2.7, 2, 19),
            (117 if pinned else 123, 774 if pinned else 767, 127, 0.1, 0.1, 13),
        ],
        thin=True,
        steps=10,
    )
    loose = [
        (226, 648, 66, 43, 21, 54),
        (211, 715, 87, 39, 18, 47),
        (178, 782, 109, 31, 14, 35),
        (169, 842, 138, 24, 11, 27),
        (183, 894, 166, 16, 8, 25),
        (207, 930, 183, 10, 5, 18),
        (232, 947, 189, 4.5, 2.6, 13),
        (258, 948, 187, 0.1, 0.1, 12),
    ]
    tucked = [
        (221, 651, 79, 36, 17, 58),
        (192, 724, 92, 36, 17, 45),
        (157, 798, 111, 29, 13, 34),
        (140, 857, 143, 23, 11, 23),
        (138, 913, 191, 14, 7, 18),
        (149, 955, 219, 9, 4.5, 19),
        (166, 983, 227, 4, 2, 23),
        (188, 1001, 230, 0.08, 0.08, 28),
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
    # Slip behind the cheek frame and cover the join at the root of the ear.
    lock(
        "Temple underlock",
        [
            (177, 422, 33, 1, 1, 61),
            (231 if pinned else 222, 509, 31, 28, 10, 66),
            (251 if pinned else 235, 572, 29 if pinned else 19, 32, 14, 72),
            (241 if pinned else 237, 623, 39 if pinned else 17, 30, 12, 71),
            (232 if pinned else 229, 678, 28 if pinned else 10, 31, 13, 74),
            (213, 731, 24 if pinned else 8, 24, 10, 70),
            (195, 772, 39 if pinned else 31, 12, 6, 64),
            (185, 796, 58, 0.1, 0.1, 60),
        ],
        tone=0.3,
    )
    lock(
        "Shoulder fibre",
        [
            (211, 588, 80, 0.1, 0.1, 54),
            (216, 671, 90, 10, 5, 46),
            (189, 741, 112, 13, 6, 38),
            (152, 807, 127, 11, 5, 30),
            (119 if pinned else 146, 878, 165, 8, 4, 25),
            (107 if pinned else 158, 923, 217 if pinned else 202, 5, 2, 18),
            (120 if pinned else 195, 973 if pinned else 960, 235 if pinned else 191, 0.06, 0.06, 12),
        ],
        thin=True,
        steps=10,
    )
    lock(
        "Loose side curl",
        [
            (210, 459, 98, 0.1, 0.1, 52),
            (231, 550, 96, 8, 5, 52),
            (233 if pinned else 245, 643, 97, 11, 5, 48),
            (218 if pinned else 238, 721, 107, 9, 4, 39),
            (207, 796, 121, 8, 4, 34),
            (178 if pinned else 201, 854, 139, 6, 4, 27),
            (174 if pinned else 218, 901, 160, 4, 3, 28),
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
                (258, 570, 60, 31, 16, 55),
                (259, 645, 52, 29, 16, 49),
                (258, 719, 40, 24, 13, 34),
                (276, 780, 17, 16, 8, 27),
                (297, 822, -8, 7, 4, 19),
                (335, 841, -28, 0.1, 0.1, 10),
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
    hem = {
        "Waist wave": (62, 51),
        "Hip curl": (108, 66),
        "Trailing wave": (135, -20),
        "Curl over sash": (77, 20),
    }
    for group in ("Back hair", "Underlayer"):
        family = ""
        for obj in list(bpy.data.collections[group].objects):
            p = studio.vertices(obj)
            x, y, z = p.T
            if group == "Back hair":
                if y.max() < 850 and abs(x.mean()) > 210:
                    bpy.data.objects.remove(obj, do_unlink=True)
                    continue
                # The model stores the ink and highlight just after their lock.
                if not obj.name.startswith(("Fine strand", "Glaze")):
                    family = obj.name.removesuffix(" 2")
                if family == "Parted tip":
                    # Carry the fork up along the diagonal wave so it does not
                    # emerge abruptly across the full width of the ribbon.
                    root = smooth(1460, 1026, y)
                    x -= 198 * root
                    z -= 63 * root
                # The inner waves turn back into the silhouette at different
                # heights. Sweep both their strokes and their tips up together.
                if family in hem:
                    lift, reach = hem[family]
                    turn = smooth(1690, 2100, y)
                    direction = np.sign(x.mean())
                    x += direction * reach * turn**2
                    y -= (lift - 24 * direction) * turn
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
    silver.mantle(model)
    for side in (1, -1):
        silver.ear_locks(model, side)
        hair.lock(
            model,
            "Ear curtain",
            [
                (157 * side, 344, -85, 1, 1, 69 * side),
                (214 * side, 483, -46, 57, 19, 81 * side),
                (219 * side, 536, -57, 68, 23, 72 * side),
                (219 * side, 591, -91, 61, 21, 52 * side),
                (221 * side, 644, -93, 58, 25, 47 * side),
                (220 * side, 677, -89, 55, 23, 48 * side),
                (207 * side, 726, -55, 61, 17, 71 * side),
                (211 * side, 777, -101, 47, 16, 52 * side),
                (292 * side, 855, -152, 30, 15, 39 * side),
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
            (32, 225, 169, 14, 8, 19),
            (39, 190, 164, 17, 9, 26),
            (24, 159, 153, 14, 8, 31),
            (-6, 138, 139, 11, 7, 34),
            (-42, 133, 122, 8, 5, 33),
            (-70, 145, 110, 4, 3, 29),
            (-86, 166, 107, 0.05, 0.05, 23),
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


def ears(model):
    # Half breadth, upper and lower edges, sweep towards the back of the head.
    sections = [
        (134, 614, 652, 20),
        (157, 606, 670, 12),
        (180, 599, 676, 0),
        (205, 593, 672, -14),
        (228, 588, 662, -31),
        (261, 583, 646, -58),
        (294, 585, 631, -86),
        (329, 596, 617, -119),
        (349, 603, 609, -137),
        (353, 605, 607, -140),
        (354, 605.74, 605.86, -141),
    ]
    u = np.unique(np.r_[np.linspace(134, 354, 45), [r[0] for r in sections], 270, 272, 298, 300])[:, None]
    # Set the cross sections on the slant of the fold inside the ear.
    rim = np.array(
        [
            (0, -2),
            (0.016, 2.5),
            (0.055, 5.2),
            (0.126, 6),
            (0.162, 3),
            (0.19, 0),
            (0.216, -2),
            (0.263, -6),
            (0.347, -9),
            (0.46, -10),
            (0.58, -9),
            (0.668, -5.5),
            (0.718, -1.8),
            (0.74, 0),
            (0.781, 2),
            (0.85, 3.5),
            (0.94, 3),
            (0.98, 0.4),
            (1, -3),
            (0.953, -8.5),
            (0.81, -13),
            (0.56, -17),
            (0.28, -15),
            (0.08, -9),
        ]
    )
    t, relief = rim.T
    slant = (0.46 - t) * 48 * smooth(196, 259, u) * smooth(352, 294, u)
    x = u + slant
    top, bottom, sweep = np.moveaxis(profile(sections, x), -1, 0)
    height = bottom - top

    # Raise the helix above the bowl. Both edges converge just before the tip.
    inside = np.arange(len(t)) < t.argmax()
    hollow = inside & (t >= 0.19) & (t <= 0.74)
    bowl = inside * smooth(0.162, 0.25, t) * smooth(0.781, 0.65, t)
    closing = smooth(257, 345, x)
    edge = 0.19 + 0.105 * bell(x, 214, 36) + 0.196 * closing
    seam = 0.74 - 0.29 * closing
    opening = edge + (t - 0.19) * (seam - edge) / 0.55
    outside = np.where(t < 0.19, t * edge / 0.19, 1 - (1 - t) * (1 - seam) / 0.26)
    v = np.where(hollow, opening, np.where(inside, outside, t))
    y = top + height * v
    depth = sweep + (relief + 4.3 * bowl * smooth(267, 281, u)) * height / 76

    # The inset has two small triangular planes inside a pale, continuous lip.
    lip = mix("fff8f7", "ffe7e3", smooth(0.31, 0.93, v))
    inner = mix("ecaebb", "d597a1", 0.44 * bell(u, 209, 43) + 0.52 * bell(t, 0.23, 0.21))
    inner = mix(inner, "b76980", 0.87 * bell(u, 270, 2.2))
    inner = mix(inner, "ffd9d7", smooth(270, 272, u))
    inner = mix(inner, "df9fa7", 0.64 * smooth(299, 303, u))
    inner = mix(inner, "8c4559", 0.97 * bell(t, 0.19, 0.025))
    inner = mix(inner, "a05a6e", 0.79 * bell(t, 0.74, 0.023) * smooth(299, 236, u))
    pigment = mix(lip, inner, hollow * smooth(333, 317, x))
    pigment = mix(pigment, "ebb9bf", ~inside * 0.62)

    model.group = "Ears"
    for side, name in [(1, "L"), (-1, "R")]:
        model.surface(
            f"Auricle · {name}", xyz(side * x, y, depth), pigment, Finish.SKIN, loop=True, reverse=side > 0
        )


def comb():
    model = Sculpture()
    fringe(model)
    crown(model)
    side_waves(model)
    ears(model)
    for group in ("Fringe", "Parting", "Horns", "Ears"):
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
        center = 93.8 + 0.22 * side
        dx = x - side * center
        dy = y - eye_height(center, 600.35, side)
        lid = y - eye_height(u, upper(u), side)
        white = mix("fffafb", "c2acc1", 0.44 * smooth(20, 13, lid) + 0.42 * smooth(15, 0, lid))
        white = mix(white, "ca7c85", 0.56 * smooth(62, 49, u) + 0.34 * smooth(138, 156, u))

        # The iris stays cool under the upper lid and fades to lilac at the lower rim.
        r = np.hypot(dx / 29.65, (dy + 1.9) / 30.6)
        iris = mix("533b67", "a999d5", smooth(-17, 5, dy))
        iris = mix(iris, "392741", 0.38 * smooth(9, 0, lid))
        arc = dy + 1.4 - 0.0101 * (dx + 4.1) ** 2
        pool = mix("d3c5f2", "eee5fc", smooth(-1, 26, dy))
        iris = mix(iris, pool, smooth(-1.3, 1.53, arc))
        iris = mix(iris, "735790", 0.17 * bell(r, 0.864, 0.097))
        iris = mix(iris, "f1edff", 0.32 * bell(r, 0.745, 0.048) * bell(dy, 14, 9))
        iris = mix(iris, "f8ecff", 0.56 * bell(dx, -3, 12.6) * bell(dy, 21.2, 4.6))
        # Interrupt the crescent with short, irregular reflections.
        angle = np.arctan2(dx, dy)
        glints = np.cos(22 * angle + 1.35 * np.sin(7 * angle))
        facets = smooth(-0.24, 0.9, glints) * bell(r, 0.69, 0.109) * smooth(0, 17, dy)
        iris = mix(iris, "fff6ff", 0.16 * facets)
        rim = mix("301e3c", "84667f", smooth(13, 29, dy))
        iris = mix(iris, rim, smooth(0.9, 0.955, r))
        pigment = mix(white, iris, smooth(1.03, 0.977, r))
        pigment = mix(pigment, "392037", 0.48 * smooth(4, 0, lid))

        # A vertical pupil with a lilac reflection at the bottom.
        pupil = np.hypot((dx - 0.152 * dy) / 3.09, (dy - 0.4) / 5.73)
        pigment = mix(pigment, "655194", 0.29 * bell(pupil, 0, 1.64))
        core = mix("261632", "4c377c", smooth(-3, 7, dy))
        pigment = mix(pigment, core, smooth(1.11, 0.88, pupil))
        pigment = mix(pigment, "d5b9ed", 0.46 * bell(dx, 0.4, 1.35) * bell(dy, 2.6, 2.16))

        # Place the catchlights below the lash and on the same side in both eyes.
        for cx, cy, rx, ry, slope, strength in (
            (-11.2, -14.9, 5.1, 2.68, 0.37, 0.9),
            (-16.5, -10.1, 1.17, 1.14, -0.18, 0.64),
            (27, 8.2, 3.75, 1.48, -0.5, 0.97),
        ):
            light = np.hypot((dx - cx) / rx, (dy - cy - slope * (dx - cx)) / ry)
            pigment = mix(pigment, "fffaff", strength * smooth(1.27, 0.61, light))
        look.attr(obj.data, "Pigment", linear(pigment))


def complexion(obj):
    x, y, z = studio.vertices(obj).T
    blush = bell(abs(x), 105, 55) * bell(y, 641, 37) * smooth(25, 84, z)
    base = mix(look.read(obj.data), linear(rgb("ffebe5")), 0.62 * blush)
    bridge = smooth(26, 11, abs(x)) * smooth(631, 642, y) * smooth(687, 674, y) * (z > 0)
    skin = mix("fff2ef", "f8c0bf", 0.17 * bell(x, 0, 22) * bell(y, 660, 14))
    tip = np.hypot((x - 0.8 + 0.19 * (y - 654)) / 4.1, (y - 654) / 4.6)
    color = linear(skin) + smooth(1.45, 0.57, tip)[:, None] * (0.26, 0.35, 0.37)
    mark = bell(x, -0.4 + 0.15 * (y - 665), 2.14) * bell(y, 665, 2.6)
    paint = mix(base, mix(color, (0.54, 0.16, 0.21), 0.55 * mark), bridge)
    # Place the glint just below the relaxed lip.
    lip = bell(x, 0, 8.4) * bell(y, 723, 2.2) * (z > 0)
    look.attr(obj.data, "Portrait", mix(paint, (1.11, 0.99, 0.99), 0.71 * lip))


def face_contour(points):
    x, y, z = points.T
    eye = smooth(375, 523, y) * smooth(679, 628, y)
    x *= 1 - 0.032 * eye - 0.014 * smooth(626, 683, y)
    front = smooth(70, 154, z)
    socket = bell(abs(x), 93, 51) * bell(y, 607, 56)
    z += front * (4.2 * socket - 3.2 * bell(x, 0, 33) * bell(y, 666, 18))
    y -= 5.5 * bell(x, 0, 34) * bell(y, 657, 28) * smooth(135, 188, z)
    u = abs(x)
    # Level the two sockets in head space. The pose supplies the roll.
    orbit = smooth(19, 56, u) * smooth(188, 156, u) * eye * smooth(18, 80, z)
    x -= 4.8 * np.sign(x) * bell(u, 49, 19) * orbit
    y += 0.96 * (1.8 - eye_height(u, 0, np.sign(x))) * orbit
    z += 4.6 * smooth(102, 147, u) * bell(y, 592, 44) * orbit
    corner = smooth(111, 154, u) * bell(y, 584, 66)
    y -= (2.7 + 0.074 * (y - 598) - 2.55 * corner) * eye
    y -= 0.174 * np.maximum(y - 654, 0)
    # Lift the upper arch without stretching the iris or the lower lid.
    y -= 3.6 * bell(y, 574, 18) * smooth(38, 78, u) * smooth(196, 138, u) * smooth(36, 97, z)


# Height, half breadth and forward extent of the cheek and midline.
JAW = [
    (634, 155, 200, 208),
    (646, 149.7, 213, 226),
    (655, 145.7, 217.3, 239.4),
    (659, 144, 218, 243),
    (665, 141.5, 218, 239.4),
    (677, 136.5, 216.5, 230.6),
    (687, 130.5, 215.3, 225.7),
    (694, 125, 214.2, 220.1),
    (698, 121.3, 213.3, 215.9),
    (701.5, 117.6, 212.2, 214.5),
    (706.5, 111.8, 208.7, 209.2),
    (711, 106, 206, 206),
    (721, 91, 198.1, 198.1),
    (734, 67.4, 189.2, 189.2),
    (749, 37.1, 181.8, 181.8),
    (757, 18.7, 178.8, 178.8),
    (761, 8.7, 176.3, 176.3),
    (762.54, 3.3, 174.1, 174.1),
    (763.04, 0.025, 171.9, 171.9),
]
LIP_CURVE = 0.00504


def jawline(rest):
    # Sample the original latitudes once so opening the mouth cannot narrow the chin.
    rows = rest[:, 1] > 629
    x, y, z = rest[rows].T
    width, front, back = profile(SECTIONS, y).T
    s = np.clip(x / width, -1, 1)
    c = np.copysign(np.sqrt(1 - s * s), z - (front + back) * 0.5)
    base = rest[rows]
    face_contour(base)
    height = base[:, 1]
    radius, plane, tip = profile(JAW, height).T

    # Meet the back of the jaw with the same position and tangent at c = 0.
    breadth = 0.609 * radius
    turn = 0.431 * radius
    side = plane - breadth - turn
    face = plane - breadth * s**2 - turn * (1 - c) ** 3
    face += (tip - plane) * bell(x, 0, 27 + 13 * smooth(665, 694, height))
    back = np.minimum(back + 10.9 * smooth(735, 786, y), side - 1.6 * turn)
    nape = side + 3 * turn * c + (back - side + 3 * turn) * c**2
    depth = np.where(c > 0, face, nape)
    # Sweep the mandibular angle up towards the ear, clear of the throat.
    rise = smooth(154, 47, depth) * smooth(632, 723, height)
    target = xyz(radius * s, height - 18 * rise, depth)
    offset = np.zeros_like(rest)
    offset[rows] = smooth(629, 660, y)[:, None] * (target - base)
    return offset


def lip_depth(x, y):
    return profile(JAW, y)[..., 2] - LIP_CURVE * x**2


def profile_keys(arm, obj, rest, shapes):
    # Slide the line over the near cheek when foreshortening would bury it in the outline.
    # For z = z0 - k*x² the depth change is -2*k*x*shift - k*shift².
    reach = 45
    base = rest.reshape(-1, 3)
    keys = obj.data.shape_keys

    def key(name, dx, dz):
        block = obj.shape_key_add(name=name, from_mix=False)
        block.slider_min = -1
        points = base + xyz(dx, 0, dz)
        block.data.foreach_set("co", studio.metric(points).astype("f").ravel())
        return block.driver_add("value").driver

    def source(driver, name, owner, path):
        variable = driver.variables.new()
        variable.name = name
        target = variable.targets[0]
        target.id_type = owner.id_type
        target.id = owner
        target.data_path = path

    # Camera Z dotted with the posed head's lateral axis. Both are unit vectors.
    turn = key("Profile", reach, -2 * LIP_CURVE * reach * base[:, 0])
    for i, axis in enumerate("xyz"):
        source(turn, "c" + axis, bpy.context.scene, f"camera.matrix_world[2][{i}]")
        source(turn, "h" + axis, arm, f'pose.bones["Head"].matrix[0][{i}]')
    dot = "(cx*hx+cy*hy+cz*hz)"
    turn.expression = f"pow(max(0, ({dot}-0.36)/0.64),2)-pow(max(0, (-{dot}-0.36)/0.64),2)"

    depth = key("ProfileDepth", 0, -LIP_CURVE * reach**2)
    source(depth, "turn", keys, 'key_blocks["Profile"].value')
    depth.expression = "turn*turn"
    for name, delta in shapes.items():
        driver = key("Profile" + name, 0, -2 * LIP_CURVE * reach * delta[:, 0])
        source(driver, "turn", keys, 'key_blocks["Profile"].value')
        source(driver, "weight", keys, f'key_blocks["{name}"].value')
        driver.expression = "turn*weight"


def mouth(arm, face):
    # The same rows form the lip seam, teeth, warm interior and tongue in every pose.
    u = np.linspace(-1, 1, 65)[None, :]
    t = abs(u)
    center = 1.0001 - u * u
    # The upper teeth catch a narrow strip of light, with two short tips near the corners.
    teeth = 0.076 * smooth(0.96, 0.51, t) + 0.157 * smooth(0.151, 0.032, abs(t - 0.716))
    tongue = 0.385 + 0.39 * (u + 0.07) ** 2
    rows = np.stack(
        np.broadcast_arrays(
            0, 0.02, 0.04, 0.04 + teeth, 0.066 + teeth, 0.31, tongue - 0.021, tongue, 0.85, 0.96, 1
        )
    )[:, 0]
    colors = [
        "623343",
        "53263b",
        "ffe6dc",
        "fff1e2",
        "542f3e",
        "64323d",
        "80414b",
        "e48981",
        "f2a596",
        "ea978e",
        "99535a",
    ]
    pigment = np.array([rgb(c) for c in colors])[:, None, :]
    shade = mix(pigment, "713642", smooth(0.55, 0.96, t))
    paint = linear(np.vstack([mix("784354", "662943", t), shade, mix("af6261", "813849", t)]))

    def seam(width, lift, gap, slope, *, split=0):
        x = width * u
        edge = center**0.62
        # One corner catches first. Taper each end and leave a break in the closed line.
        middle = 703.65 - lift * (u * u + 0.046 * np.sin(4.3 * u)) + slope * u
        ink = (1.53 + 0.71 * t) * edge
        if split:
            ink *= 0.012 + 0.988 * smooth(split * 0.35, split, abs(u + 0.09))
        opening = gap * center**0.94
        top = middle - 0.34 * opening - 0.33 * ink
        y = np.vstack([top - 0.57 * ink, top + rows * (opening + ink * 0.08), top + opening + 0.44 * ink])
        return xyz(x, y, lip_depth(x, y) + 2.04)

    rest = seam(12.4, -1.17, 0, -0.45, split=0.38)
    targets = {
        "Part": seam(19, -0.7, 16.8, -0.22),
        "Smile": seam(35, 7.3, 0, -1.11, split=0.31),
        "Laugh": seam(33.7, 8.88, 29.8, -1.18),
        "Breathe": seam(13, -0.34, 13, 0.12),
        "Purse": seam(7.6, 0.22, 8.6, 0.14),
    }
    shapes = {name: (surface - rest).reshape(-1, 3) for name, surface in targets.items()}
    obj = acting.bind_mouth(arm, face, rest, paint, shapes)
    profile_keys(arm, obj, rest, shapes)


def lashes(points, rest, name, *, blink):
    x, y, z = points.T
    u = abs(x)
    if name.startswith("Upper lash"):
        z += 4.05 * bell(u, 131, 26)
        y += 0.79 * bell(y, 562, 11) + 0.24 * bell(u, 75, 23) * bell(y, 585, 14)
    elif name.startswith("Wing"):
        z += 1.05 * bell(u, 151, 10)
        rx, ry, _ = rest.T
        depth = ry - eye_height(abs(rx), upper(abs(rx)), np.sign(rx))
        if blink:
            # Fold the wedge into a narrow stroke under the closed lash.
            y += 0.112 * (depth - 13)
            z += 0.48
        else:
            inset = 5.8 * smooth(165, 150, abs(rx)) * smooth(28, 1, depth)
            x -= np.sign(x) * inset
            z += 1.56 * inset
    elif name.startswith(("Lash tip", "Outer lash")):
        end = smooth(u.min(), u.max(), u)
        z += 3.4 * end
        y -= 1.34 * end
    # Taper the wing around the temple without doubling back in profile.
    wing = smooth(148, 178, u)
    x -= np.sign(x) * 8.9 * wing
    y -= 1.9 * wing
    z += 16.2 * wing


def paint_face(obj, group):
    if group == "Eyes":
        pigment = look.read(obj.data, "Pigment")
        look.attr(obj.data, "Portrait", pigment * (0.91, 0.9, 0.79))
        look.attr(obj.data, "Fire", np.zeros_like(pigment))
    elif obj.name == "Head":
        complexion(obj)
    elif group == "Eyelids" and not obj.name.startswith("Blush"):
        line = look.read(obj.data) * (0.58, 0.58, 0.81)
        if obj.name.startswith("Upper lash"):
            x, y, _ = studio.vertices(obj).T
            arch = eye_height(abs(x), upper(abs(x)), np.sign(x)) - y
            gloss = bell(arch, 7.8, 1.55) * bell(abs(x), 104, 23)
            line = mix(line, linear(rgb("b78ea8")), 0.19 * gloss)
        elif obj.name.startswith("Wing"):
            x, y, _ = studio.vertices(obj).T
            depth = y - eye_height(abs(x), upper(abs(x)), np.sign(x))
            line = mix(line, (0.36, 0.17, 0.22), 0.59 * smooth(-4, 24, depth))
        elif obj.name.startswith("Lower lid"):
            line = mix(line, (0.26, 0.1, 0.15), 0.09)
        look.attr(obj.data, "Portrait", line)


def cheek_lift(obj, smiles):
    # Ease the outer canthus down as the cheek rises. The skin, lash line,
    # iris and blush share a displacement field, even while the eye blinks.
    base = studio.vertices(obj)
    x, y, z = base.T
    u = abs(x)
    area = smooth(17, 54, u) * smooth(190, 160, u) * smooth(45, 85, z)
    turn = (6.6 * smooth(61, 146, u) - 3.4) * smooth(510, 556, y) * smooth(655, 619, y)
    cheek = bell(u, 106, 51) * smooth(690, 651, y)
    rise = 4.6 * cheek * smooth(607, 637, y)
    fullness = 2.7 * cheek * smooth(632, 655, y)
    delta = xyz(0, area * (turn - rise), area * fullness)
    if not np.any(delta):
        return
    if obj.data.shape_keys is None:
        obj.shape_key_add(name="Basis", from_mix=False)
    key = obj.shape_key_add(name="Cheek", from_mix=False)
    points = studio.metric(base + delta) - np.asarray(obj.location)
    key.data.foreach_set("co", points.astype("f").ravel())
    rigging.keys(
        obj.data.shape_keys, key.path_from_id("value"), smiles, np.arange(1, len(smiles) + 1), "Eyes"
    )


def fit_face(smiles):
    # Apply the same warp to the rest mesh and every expression, including
    # the corrective keys that keep the lids on the skin during a blink.
    for group in ("Face", "Eyes", "Eyelids"):
        for obj in bpy.data.collections[group].objects:
            paint_face(obj, group)
            keys = obj.data.shape_keys
            layers = [("Basis", obj.data.vertices)]
            if keys:
                layers.extend((key.name, key.data) for key in keys.key_blocks)
            origin = np.asarray(obj.location)
            rest = studio.vertices(obj)
            jaw = jawline(rest) if obj.name == "Head" else None
            for name, layer in layers:
                coords = np.empty((len(layer), 3), "f")
                layer.foreach_get("co", coords.ravel())
                p = (coords + origin - studio.ORIGIN) @ studio.BASIS.T / studio.UNIT
                if name.startswith(("SmileBlink", "SmileLid")):
                    # Carry the same deeper arc through the in-between lid corrections.
                    p = rest + 1.22 * (p - rest)
                if obj.name.startswith(("Upper lash", "Wing", "Outer lash", "Lash tip")):
                    lashes(p, rest, obj.name, blink=name == "Blink")
                face_contour(p)
                if jaw is not None:
                    p += jaw
                layer.foreach_set("co", (studio.metric(p) - origin).astype("f").ravel())
            obj.data.update()
            cheek_lift(obj, smiles)
