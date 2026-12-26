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
            (151 - 4 * side, 577 + 5 * side, 144, 0.05, 0.05, 42),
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
    # Follow the temple behind the raised outer lashes on the free side.
    recess = 27 if side > 0 else 0
    lock(
        "Cheek frame",
        [
            (13, 247, 119, 0.1, 0.1, 10),
            (75, 245, 139, 33, 19, 13),
            (131, 287, 172, 48, 21, 26),
            (169, 375, 167, 47, 18, 32),
            (177, 466, 148 - 0.2 * recess, 50, 19, 41),
            (190, 552, 108 - recess, 45, 17, 51),
            (184, 610, 105 - 0.7 * recess, 33, 14, 48),
            (168, 653 - 7 * side, 129, 16, 8, 41),
            (151, 677 - 9 * side, 151, 8, 4.6, 34),
            (132, 691 - 11 * side, 168, 3.5, 2.5, 30),
            (111 + 6 * side, 698 - 13 * side, 180, 0.06, 0.06, 28),
        ],
    )
    lock(
        "Temple filament",
        [
            (154, 353, 166, 0.1, 0.1, 24),
            (168, 465, 176, 8, 4, 36),
            (190, 566, 156, 8, 4, 34),
            (169, 631, 188, 5, 3, 32),
            (132, 665, 186, 0.1, 0.1, 27),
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
            (184 if pinned else 175, 731, 130, 26, 11, 45),
            (151 if pinned else 140, 768, 148, 13, 6, 43),
            (118 if pinned else 107, 786, 158, 4.8, 3, 48),
            (89 if pinned else 80, 791 if pinned else 780, 163, 0.1, 0.1, 55),
        ],
        tone=0.12,
    )
    lock(
        "Jaw wisp",
        [
            (205, 524, 119, 0.1, 0.1, 55),
            (208, 609, 134, 9, 5, 46),
            (197, 675, 153, 10, 4, 36),
            (172, 732, 176, 6, 3, 26),
            (145, 761, 182, 2.7, 2, 19),
            (117 if pinned else 123, 774 if pinned else 767, 180, 0.1, 0.1, 13),
        ],
        thin=True,
        steps=10,
    )
    loose = [
        (226, 648, 66, 43, 21, 54),
        (211, 715, 102, 39, 18, 47),
        (178, 782, 141, 31, 14, 35),
        (169, 842, 161, 24, 11, 27),
        (183, 894, 172, 16, 8, 25),
        (207, 930, 183, 10, 5, 18),
        (232, 947, 189, 4.5, 2.6, 13),
        (258, 948, 187, 0.1, 0.1, 12),
    ]
    tucked = [
        (221, 651, 79, 36, 17, 58),
        (192, 724, 121, 36, 17, 45),
        (157, 798, 149, 29, 13, 34),
        (140, 857, 175, 23, 11, 23),
        (138, 913, 202, 14, 7, 18),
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
    lock(
        "Shoulder fibre",
        [
            (211, 588, 80, 0.1, 0.1, 54),
            (216, 671, 95, 10, 5, 46),
            (189, 741, 143, 13, 6, 38),
            (152, 807, 176, 11, 5, 30),
            (119 if pinned else 146, 878, 197, 8, 4, 25),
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
                (273, 719, 40, 26, 13, 34),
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
        center = 92.45 + 0.4 * side
        dx = x - side * center
        dy = y - eye_height(center, 598.9, side)
        lid = y - eye_height(u, upper(u), side)
        white = mix("fffafb", "c2acc1", 0.44 * smooth(20, 13, lid) + 0.42 * smooth(15, 0, lid))
        white = mix(white, "ca7c85", 0.56 * smooth(62, 49, u) + 0.34 * smooth(138, 156, u))

        # The iris stays cool under the upper lid and fades to lilac at the lower rim.
        r = np.hypot(dx / 31.35, (dy + 1.8) / 31.65)
        iris = mix("493964", "afa6e9", smooth(-16, 7, dy))
        iris = mix(iris, "392741", 0.43 * smooth(11, 0, lid))
        arc = dy - 0.014 * (dx + 3.5) ** 2
        pool = mix("bdb3ee", "f1e6fc", smooth(-1, 24, dy))
        iris = mix(iris, pool, smooth(-2, 2.2, arc))
        iris = mix(iris, "77659f", 0.36 * bell(r, 0.864, 0.097))
        iris = mix(iris, "dedcfe", 0.7 * bell(r, 0.77, 0.042) * bell(dy, 14, 8))
        iris = mix(iris, "f8ecff", 0.56 * bell(dx, -3, 12.6) * bell(dy, 21.2, 4.6))
        # Interrupt the crescent with short, irregular reflections.
        angle = np.arctan2(dx, dy)
        glints = np.cos(22 * angle + 1.35 * np.sin(7 * angle))
        facets = smooth(-0.24, 0.9, glints) * bell(r, 0.69, 0.109) * smooth(0, 17, dy)
        iris = mix(iris, "f7f2ff", 0.32 * facets)
        rim = mix("3c2c4b", "ad88ab", smooth(1, 26, dy))
        iris = mix(iris, rim, smooth(0.902, 0.981, r))
        pigment = mix(white, iris, smooth(1.03, 0.977, r))
        pigment = mix(pigment, "392037", 0.48 * smooth(4, 0, lid))

        # A vertical pupil with a lilac reflection at the bottom.
        pupil = np.hypot(dx / 4.73, dy / 6.76)
        pigment = mix(pigment, "655194", 0.44 * bell(pupil, 0, 1.55))
        core = mix("22142f", "624581", smooth(-5, 6, dy))
        pigment = mix(pigment, core, smooth(1.11, 0.88, pupil))
        pigment = mix(pigment, "d5b9ed", 0.68 * bell(dx, 0.56, 2.34) * bell(dy, 3.2, 2.47))

        # Place the catchlights below the lash and on the same side in both eyes.
        for cx, cy, rx, ry, slope, strength in (
            (-7.85, -5.85, 3.72, 2.85, 0.33, 0.97),
            (-13.4, -3.4, 1.22, 1.3, 0, 0.81),
            (25.3, 9.6, 3.29, 1.39, -0.52, 0.85),
            (20.2, 14.9, 1.21, 0.99, 0, 0.84),
        ):
            light = np.hypot((dx - cx) / rx, (dy - cy - slope * (dx - cx)) / ry)
            pigment = mix(pigment, "fffaff", strength * smooth(1.27, 0.61, light))
        look.attr(obj.data, "Pigment", linear(pigment))


def complexion(obj):
    x, y, z = studio.vertices(obj).T
    base = look.read(obj.data)
    bridge = smooth(26, 11, abs(x)) * smooth(631, 642, y) * smooth(687, 674, y) * (z > 0)
    skin = mix("fff2ef", "f8c0bf", 0.17 * bell(x, 0, 22) * bell(y, 660, 14))
    tip = np.hypot((x - 1 + 0.15 * (y - 654)) / 5.1, (y - 654) / 5.9)
    color = linear(skin) + smooth(1.45, 0.57, tip)[:, None] * (0.32, 0.41, 0.44)
    mark = bell(x, -0.4 + 0.15 * (y - 665), 2.14) * bell(y, 665, 2.6)
    paint = mix(base, mix(color, (0.54, 0.16, 0.21), 0.55 * mark), bridge)
    # Place the glint just below the relaxed lip.
    lip = bell(x, 0, 8.4) * bell(y, 723, 2.2) * (z > 0)
    look.attr(obj.data, "Portrait", mix(paint, (1.11, 0.99, 0.99), 0.71 * lip))


def face_contour(points):
    x, y, z = points.T
    eye = smooth(375, 523, y) * smooth(679, 628, y)
    cheek = smooth(628, 665, y)
    jaw = smooth(675, 734, y) - 0.34 * smooth(741, 784, y)
    x *= 1 - 0.032 * eye - 0.04 * cheek - 0.05 * jaw

    # Both the lip seam and the skin follow the same profile.
    z -= (4.5 * bell(y, 665, 17) + 2.2 * bell(y, 717, 11)) * bell(x, 0, 26) * smooth(128, 172, z)
    y -= 5.5 * bell(x, 0, 34) * bell(y, 657, 28) * smooth(135, 188, z)
    corner = smooth(109, 154, abs(x)) * bell(y, 584, 66)
    y -= (2.7 + 0.072 * (y - 598) - 6.9 * corner) * eye
    y -= 0.174 * np.maximum(y - 654, 0)


def lips(points, shape):
    x, y, z = points.T
    width = np.max(abs(x))
    u = x * (0.65 + 0.12 * smooth(22, 40, width))
    v = y - 4
    t = abs(x) / width
    if shape == "Basis":
        # Break the ink at the centre only where the lips meet.
        seam = 714.3 + 0.88 * t**2 - 0.43 * bell(t, 0.52, 0.28)
        v = seam + (v - seam) * (0.03 + 1.17 * smooth(0.14, 0.56, t))
    elif shape in ("Smile", "Laugh"):
        v += 1.94 * t**2
        if shape == "Laugh":
            v += (v - 713) * 0.13 * (1 - t**2)
    z += skin_depth(u, v) - skin_depth(x, y)
    x[:] = u
    y[:] = v


def lashes(points, upper_lash):
    x, y, z = points.T
    u = abs(x)
    if upper_lash:
        # Follow the bulge of the lid between the iris and the temple.
        z += 4.05 * bell(u, 131, 26)
        y += 2.56 * bell(y, 562, 11) + 1.18 * bell(u, 75, 23) * bell(y, 585, 14)
    # Lift only the tip past the side lock so the root stays on the eyelid in profile.
    wing = smooth(152, 174, u)
    x -= np.sign(x) * 5.6 * wing
    y -= 3.6 * wing
    z += 54 * wing


def paint_face(obj, group):
    if group == "Eyes":
        pigment = look.read(obj.data, "Pigment")
        look.attr(obj.data, "Portrait", pigment * (0.91, 0.9, 0.79))
        look.attr(obj.data, "Fire", np.zeros_like(pigment))
    elif obj.name == "Head":
        complexion(obj)
    elif obj.name == "Smile":
        look.attr(obj.data, "Portrait", mix(look.read(obj.data), (0.68, 0.17, 0.2), 0.114))
    elif group == "Eyelids" and not obj.name.startswith("Blush"):
        line = look.read(obj.data) * (0.59, 0.48, 0.57)
        if obj.name.startswith("Wing"):
            x, y, _ = studio.vertices(obj).T
            depth = y - eye_height(abs(x), upper(abs(x)), np.sign(x))
            line = mix(line, (0.61, 0.21, 0.24), 0.76 * smooth(-1, 29, depth))
        elif obj.name.startswith("Lower lid"):
            line = mix(line, (0.28, 0.1, 0.16), 0.19)
        look.attr(obj.data, "Portrait", line)


def fit_face():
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
            for name, layer in layers:
                coords = np.empty((len(layer), 3), "f")
                layer.foreach_get("co", coords.ravel())
                p = (coords + origin - studio.ORIGIN) @ studio.BASIS.T / studio.UNIT
                if obj.name == "Smile":
                    lips(p, name)
                elif obj.name.startswith(("Upper lash", "Wing", "Outer lash")):
                    lashes(p, obj.name.startswith("Upper lash"))
                face_contour(p)
                layer.foreach_set("co", (studio.metric(p) - origin).astype("f").ravel())
            obj.data.update()
