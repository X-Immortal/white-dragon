"""The observatory's detached sleeves. Coordinates are in millimetres about each elbow."""

import binding
import bpy
import look
import numpy as np
import rigging
from numpy import cos, pi, sin
from pose import CUFF_OFFSET, SLEEVE_ORIGIN
from stance import fit_arm

from arms import arm as upper_arm
from export import UNIT, linear
from mesh import bell, mix, profile, smooth, spline, unit, xyz

MM_PER_UNIT = UNIT * 1000
EYE_LINE = np.array([0, 600, 0])
DRAWING_AXES = np.array([1, -1, 1])
OPENING = 40  # Last welded row at the top of the forearm.


def elbow_space(drawing):
    return ((drawing - EYE_LINE) * DRAWING_AXES - SLEEVE_ORIGIN) * MM_PER_UNIT


def fit_fastener(obj):
    import studio
    from portrait import set_points

    # Seat the domed clasp on the front slope of the band.
    points = studio.vertices(obj)
    x, y, z = points.T
    depth = z - 92 + 0.42 * (abs(x) - 333) - 0.08 * (y - 1137)
    z += (11 - depth) * 0.289
    set_points(obj, points)


def silk():
    name = "Observatory · Moon silk"
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    sh = look.Nodes(name)
    geo = sh.node("NewGeometry")
    normal = geo.outputs["Normal"]
    angle = sh.vector("DOT_PRODUCT", normal, (-0.49, -0.72, 0.49), "Key direction")
    facing = sh.vector("DOT_PRODUCT", normal, geo.outputs["Incoming"])
    base = sh.node("VertexColor", "Pleats", layer_name="Portrait").outputs[0]
    shade = sh.tint((0.43, 0.33, 0.61), (0.69, 0.61, 0.81), sh.ramp(angle, -0.24, -0.08))
    satin = sh.tint(shade, (1, 0.98, 1), sh.ramp(angle, 0.27, 0.37))
    lining = sh.tint((0.46, 0.36, 0.62), (0.8, 0.7, 0.96), sh.ramp(angle, -0.12, 0.56))
    fabric = sh.tint(satin, lining, geo.outputs["Backfacing"], "Violet lining")
    ink = sh.tint((0.23, 0.15, 0.37), fabric, sh.ramp(facing, 0.04, 0.165), "Fold edge")
    return sh.finish(sh.emit(sh.times(base, ink), 0.57))


class Sleeve:
    def __init__(self, actor, side):
        self.actor = actor
        self.side = side
        self.mirror = np.array([1 if side == "L" else -1, 1, 1])

    def sew(self, name, grid, shade, weights, *, closed_rows=0, loop=False):
        rows, cols = grid.shape[:2]
        p = (grid.reshape(-1, 3) * 0.001 + SLEEVE_ORIGIN * UNIT) * self.mirror
        p = rigging.EYE + p @ rigging.TO_Z.T
        keep = np.ones((rows, cols), dtype=bool)
        keep[:closed_rows, -1] = False
        ids = (np.cumsum(keep) - 1).reshape(rows, cols)
        ids[:closed_rows, -1] = ids[:closed_rows, 0]
        if loop:
            ids = np.vstack([ids, ids[0]])
        keep = keep.ravel()
        faces = np.stack([ids[:-1, :-1], ids[1:, :-1], ids[1:, 1:], ids[:-1, 1:]], -1).reshape(-1, 4)
        if self.side == "R":
            faces = faces[:, ::-1]
        mesh = bpy.data.meshes.new(f"{name}.{self.side}")
        mesh.from_pydata(p[keep].tolist(), [], faces.tolist(), shade_flat=False)
        mesh.update()
        shade = np.broadcast_to(shade, (rows, cols)).ravel()[keep]
        dye = "5d467e" if name == "Sleeve piping" else "9980be"
        cloth = mix("fffdff", dye, np.clip(shade, 0, 1))
        color = linear(mix(cloth, "54406c", np.clip(2 * (shade - 1), 0, 1)))
        for key in ("Portrait", "Pigment"):
            look.attr(mesh, key, color)
        mesh.materials.append(silk())
        obj = bpy.data.objects.new(mesh.name, mesh)
        bpy.data.collections["Sleeves"].objects.link(obj)
        rigging.skin(
            obj,
            self.actor,
            {
                k + "." + self.side: np.broadcast_to(v, (rows, cols)).ravel()[keep]
                for k, v in weights.items()
            },
            units=1024,
        )
        if obj.modifiers.get("Deform"):
            obj.modifiers["Deform"].use_deform_preserve_volume = False
        return obj

    def bind_edge(self, grid, weights):
        # Walk down one lip, across the hem and up the opposite lip in
        # a single loop. The cord shares the cloth's weights at each stitch.
        rows, cols = grid.shape[:2]
        border = np.arange(rows * cols).reshape(rows, cols)
        path = np.r_[border[OPENING:-1, 0], border[-1], border[-2:OPENING:-1, -1]]
        i, j = np.divmod(path, cols)
        p = grid[i, j]
        tangent = unit(np.roll(p, -1, axis=0) - np.roll(p, 1, axis=0))
        normal = np.cross(*np.gradient(grid, axis=(0, 1)))[i, j]
        away = unit(np.cross(normal, tangent))
        face = unit(np.cross(tangent, away))
        angle = np.linspace(0, 2 * pi, 9)[None, :]
        cord = face[:, None, :] * cos(angle)[..., None] + away[:, None, :] * sin(angle)[..., None]
        radius = 0.51 + 0.65 * smooth(OPENING + 1, 68, i)
        rolled = p[:, None, :] + radius[:, None, None] * cord
        trim = 0.89 + 0.09 * cos(3 * angle) - 0.19 * cos(angle)
        self.sew(
            "Sleeve piping",
            rolled,
            trim,
            {k: v[i, j, None] for k, v in weights.items()},
            closed_rows=len(p),
            loop=True,
        )

    def embroider(self, grid):
        from mathutils.bvhtree import BVHTree
        from portrait import surface

        from brocade import brocade
        from mesh import Sculpture
        from ornaments import weave

        model = Sculpture()
        model.group = "Sleeve knots"
        points = (grid / MM_PER_UNIT + SLEEVE_ORIGIN) * self.mirror * DRAWING_AXES + EYE_LINE
        brocade(model, points if self.side == "L" else points[:, ::-1], 143)
        # Fit the six ribbons in a tangent frame, then let their undersides
        # follow the silk. A fixed number of quads would stretch at each fold.
        row, col = (221, 11) if self.side == "L" else (218, 10)
        patch = points[row - 16 : row + 17, :36]
        ids = np.arange(patch.size // 3).reshape(patch.shape[:2])
        faces = np.stack([ids[:-1, :-1], ids[1:, :-1], ids[1:, 1:], ids[:-1, 1:]], -1).reshape(-1, 4)
        cloth = BVHTree.FromPolygons(patch.reshape(-1, 3).tolist(), faces.tolist())
        center = points[row, col]
        width = unit(points[row, col - 1] - points[row, col + 1])
        height = unit(points[row + 1, col] - points[row - 1, col])
        normal = unit(np.cross(width, height))
        if normal[2] < 0:
            normal = -normal
        width = unit(np.cross(height, normal))
        count = len(model.parts)
        weave(model, np.zeros(3), np.eye(3), steps=27, segments=12)
        for part in model.parts[count:]:
            x, y, z = part.vertices.T
            offsets = 0.82 * (x[:, None] * width + y[:, None] * height)
            silk = []
            for base in center + offsets:
                hit = cloth.ray_cast(base + normal * 69, -normal, 138)[0]
                if hit is None:
                    raise ValueError(f"The embroidery leaves the {self.side} panel")
                silk.append(hit)
            part.vertices = np.array(silk) + (z * 0.43 + 6.5)[:, None] * normal
            part.colors = mix(part.colors, "f5efff", 0.18)
        for part in model.parts:
            obj = surface(part)
            obj.data.materials.append(bpy.data.materials["Frost · Silk"])
            rigging.skin(obj, self.actor, {"Train." + self.side: 1})

    def armlet(self, turn):
        # Roll both edges of the satin band. The lower return is the
        # first row of the gathered silk, with no second shell underneath.
        # Fraction down the band, thickness in drawing units, violet dye.
        t, margin, dye = np.array(
            [
                (0.00, 2.2, 1.48),
                (-0.009, 3.9, 1.32),
                (0.003, 5.7, 0.86),
                (0.023, 6.1, 0.21),
                (0.046, 5.6, 0.71),
                (0.059, 4.7, 0.89),
                (0.081, 4.5, 0.12),
                (0.118, 4.5, 0.05),
                (0.137, 4.9, 0.76),
                (0.154, 5.2, 0.24),
                (0.172, 4.7, 0.07),
                (0.30, 4.6, 0.13),
                (0.52, 4.5, 0.04),
                (0.71, 4.7, 0.10),
                (0.813, 4.7, 0.18),
                (0.835, 5.3, 0.02),
                (0.856, 5.0, 0.74),
                (0.876, 4.8, 0.23),
                (0.916, 4.9, 0.11),
                (0.937, 5.4, 0.88),
                (0.955, 6.9, 0.13),
                (0.977, 7.2, 0.39),
                (0.995, 6.5, 1.05),
                (1.00, 5.1, 1.40),
            ]
        ).T[:, :, None]
        arch = bell(sin(turn), 0.22, 0.52)
        height = 1133 - 37 * arch + t * (104 - 5 * arch)
        # A scooped underarm clears the bodice even with the elbow raised.
        height += (108 - 82 * t) * smooth(0.33, -0.73, sin(turn))
        skin = upper_arm(turn, height) * self.mirror
        weights = binding.weights("Arms", skin.reshape(-1, 3))
        arm = weights["Arm." + self.side].reshape(height.shape)
        band = upper_arm(turn, height, margin)
        band = fit_arm(band.reshape(-1, 3), "Arms").reshape(band.shape)
        diagonal = 10 * turn + 0.6
        weave = (cos(diagonal + 5 * t) + cos(diagonal - 5 * t)) * 0.5
        tint = dye + (0.08 + 0.14 * weave) * smooth(0.15, 0.33, t) * smooth(0.85, 0.61, t)
        return elbow_space(band), tint, arm

    def shoulder(self, u, turn, start):
        # Unroll the seam at the top of the forearm. Up to that point
        # both ends of each row share a vertex on the inside of the elbow.
        a = 2 * pi * u
        q = 1 - abs(2 * u - 1)
        side = np.sign(0.5 - u)
        across = xyz(sin(turn), 0, cos(turn))
        first = start + xyz(9, -23, -1.8) + (3.9 + 1.8 * cos(6 * a - 0.6))[..., None] * across
        rows = [np.concatenate((p, xyz(1, 0, u)[..., :2]), axis=-1) for p in (start, first)]

        if self.side == "R":
            return rows + self.hanging_opening(u)

        # Width, height, depth and the weights of the upper arm and the
        # high point of the cuff. Each section goes from the lip to the
        # outside of the elbow. The opposite side returns to the lip.
        sections = [
            [
                (0, 48, 24, 0.48, 0.18),
                (25, 46, 24, 0.55, 0.13),
                (38, 44, 13, 0.60, 0.05),
                (43, 38, -4, 0.63, 0),
                (39, 31, -24, 0.69, 0),
                (23, 33, -39, 0.72, 0),
                (0, 35, -43, 0.74, 0),
            ],
            [
                (0, 37, 12, 0.08, 0.57),
                (29, 35, 12, 0.11, 0.51),
                (45, 32, 12, 0.19, 0.32),
                (52, 22, 5, 0.22, 0.09),
                (45, 13, -25, 0.32, 0),
                (26, 12, -45, 0.35, 0),
                (0, 10, -49, 0.37, 0),
            ],
            [
                (0, 36, 0, 0, 1),
                (34, 29, 0, 0, 0.92),
                (48, 19, 3, 0, 0.6),
                (56, 3, 11, 0, 0.24),
                (49, -8, -20, 0, 0),
                (31, -15, -46, 0.04, 0),
                (0, -17, -54, 0.08, 0),
            ],
            [
                (30, 26, 4, 0, 1),
                (44, 14, 3, 0, 0.93),
                (55, 3, 4, 0, 0.65),
                (60, -19, 14, 0, 0.31),
                (54, -31, -17, 0, 0.04),
                (32, -36, -44, 0, 0),
                (0, -39, -53, 0, 0),
            ],
            [
                (42, 2, 1, 0, 1),
                (52, -9, 4, 0, 0.92),
                (61, -23, 6, 0, 0.69),
                (66, -42, 16, 0, 0.37),
                (55, -60, -10, 0, 0.08),
                (32, -65, -38, 0, 0),
                (0, -68, -48, 0, 0),
            ],
            [
                (47, -31, 7, 0, 0.94),
                (59, -40, 8, 0, 0.86),
                (68, -57, 12, 0, 0.65),
                (71, -80, 20, 0, 0.39),
                (56, -94, -1, 0, 0.12),
                (30, -98, -31, 0, 0),
                (0, -99, -44, 0, 0),
            ],
        ]
        for i, section in enumerate(sections):
            x, y, z, arm, cuff = np.moveaxis(spline(section, q), -1, 0)
            x *= side
            # Leave space on the inside for the bodice and the sash.
            inside = smooth(0, -37, x)
            x -= (0.37 * y + 4) * arm
            x += 2 * smooth(-12, -37, x) * arm
            x += inside * (3 + i * 3) * smooth(1, 0.04, cuff)
            y -= inside * 16 * bell(i, 0.32, 1.12)
            x -= inside * 6 * bell(i, 0.24, 1.3)
            y += sin(a) * 5 + 3 * sin(2 * a + 0.25)
            rows.append(np.stack([x, y, z, arm, cuff], -1))
        return rows

    def hanging_opening(self, u):
        # The upper edge follows the forearm down. The lower edge goes
        # behind it, opening out toward the side of the skirt. Sections
        # are measured in the resting plane of the sleeve at the elbow.
        a = 2 * pi * u
        rows = []
        for y, center, width, front, back, arm in (
            (65, -26, 40, 38, -45, 0.86),
            (10, 0, 40, 58, -41, 0.35),
            (-39, 6, 42, 80, -39, 0.0),
        ):
            x = center + width * sin(a)
            z = (front + back) / 2 + (front - back) * cos(a) / 2
            h = y - 11 * cos(a) + 4 * sin(a)
            cuff = (1 - arm) * smooth(0.15, 1, cos(a)) * 0.82
            rows.append(np.stack([x, h, z, np.full_like(u, arm), cuff], -1))
        for y, section in (
            (
                -85,
                [
                    (46, 100),
                    (59, 75),
                    (62, 31),
                    (43, -13),
                    (10, -37),
                    (-20, -23),
                    (-31, 15),
                    (-28, 55),
                    (-21, 79),
                ],
            ),
            (
                -126,
                [
                    (70, 121),
                    (85, 98),
                    (86, 48),
                    (66, -4),
                    (30, -30),
                    (-4, -18),
                    (-23, 6),
                    (-23, 35),
                    (-22, 50),
                ],
            ),
            (
                -161,
                [
                    (80, 136),
                    (105, 111),
                    (108, 64),
                    (94, 8),
                    (53, -19),
                    (16, -18),
                    (0, 1),
                    (-2, 18),
                    (4, 32),
                ],
            ),
        ):
            x, z = spline(section, u).T
            h = y - 7 * cos(a) + 9 * sin(a)
            cuff = smooth(-180, -80, y) * smooth(0.1, 1, cos(a)) * 0.72
            rows.append(np.stack([x, h, z, np.zeros_like(u), cuff], -1))
        return rows

    def fall(self, u):
        # The low edge of the sleeve scoops up on the outer side. Its two
        # corners drop at different heights, with a pale lining in between.
        left = self.side == "L"
        d = np.linspace(0, 1, 155)[:, None]
        hem = 856 - 152 * bell(u, 0.19, 0.184) + 44 * sin(2 * pi * u - 0.6) + 18 * cos(4 * pi * u + 0.4)
        hem += 3 * smooth(0.58, 0.97, u) - (0 if left else 51)
        depth = 213 + (hem - 213) * d
        # From the outside lip, around the whole bag, to the inside lip.
        # The fabric grows wider below the hip and turns back at the hem.
        section = [
            (0.085, 1),
            (0.66, 0.92),
            (0.958, 0.726),
            (1, 0.458),
            (0.92, 0.181),
            (0.65, 0.039),
            (0.31, 0.01),
            (0.085, 0.156),
            (0, 0.407),
            (0.073, 0.617),
            (0.41, 0.76),
        ]
        x, z = np.moveaxis(spline(section, u), -1, 0)
        lo, hi, back, front = np.moveaxis(
            profile(
                [
                    (213, -59, 111, -18, 158),
                    (330, -54, 132, 1, 163),
                    (540, -26, 156, 5, 175),
                    (738, -4, 221, 8, 188),
                    (930, 44, 231, -6, 189),
                ]
                if left
                else [
                    (213, 20, 132, -3, 185),
                    (330, 23, 146, 1, 174),
                    (510, 24, 170, 13, 143),
                    (734, 24, 216, 10, 150),
                    (930, 33, 232, 18, 160),
                ],
                depth,
            ),
            -1,
            0,
        )
        x = lo + x * (hi - lo)
        z = back + z * (front - back)
        # Soft vertical flutes follow the bias of the long edge. Broad,
        # staggered return folds gather only along the free part of the rim.
        grain = 2 * pi * (5.5 * u + 0.25 * d + 0.13 * sin(5 * d + 6 * u))
        pleat = 12 * sin(grain) + 4.7 * sin(1.9 * grain - d)
        x += pleat * sin(2 * pi * u) * 0.67
        z += pleat * cos(2 * pi * u)
        edge = profile(
            [
                (156, 45, 58, 6),
                (220, 35, 38, 12),
                (271, 86, 11, 11),
                (283, 91, 13, 22),
                (310, 52, 19, 29),
                (355, -6, 63, 0),
                (372, -11, 71, -9),
                (394, 24, 37, 11),
                (446, 89, 7, 21),
                (468, 78, 16, 39),
                (552, -12, 75, -4),
                (578, -19, 82, -13),
                (619, 29, 47, 3),
                (668, 87, 19, 11),
                (690, 77, 22, 29),
                (765, 29, 70, -4),
                (845, -14, 57, -9),
                (940, 40, 108, 2),
            ]
            if left
            else [
                (170, -31, 43, 3),
                (232, -24, 54, 15),
                (292, 59, 26, 8),
                (315, 75, 15, 15),
                (338, 60, 21, 25),
                (408, -17, 57, -4),
                (436, -24, 64, -11),
                (456, -8, 66, 2),
                (531, 82, 9, 14),
                (554, 75, 12, 27),
                (659, -8, 61, 6),
                (706, -13, 51, 7),
                (810, -12, 68, 4),
                (940, -3, 56, 9),
            ],
            depth,
        )
        drape = smooth(0.185, -0.045, u)
        under = smooth(0.8, 1, u)
        x += drape * edge[..., 0] + under * (edge[..., 1] - (24 if left else 0))
        x += 13 * sin(10 * u + 7 * d) * smooth(0.43, 0.12, u)
        x += 8 * sin(5 * u + 4 * d) * smooth(0.57, 0.92, u)
        if not left:
            x += 44 * smooth(460, 290, depth)
            z -= 51 * smooth(0.57, 0.995, u) * smooth(446, 251, depth)
            z -= 32 * smooth(0.36, 0, u) * smooth(417, 235, depth)
            x -= 11 * smooth(0.67, 0.97, u)
        z += 20 * bell(u, 0.085, 0.065) * sin(6.7 * d + 1.4)
        z += drape * edge[..., 2] + 9 * sin(6 * pi * u + 3 * d) * smooth(0.12, 0.01, u)
        y = -depth + 8 * sin(7 * d + 18 * u) * (under + drape)
        # The bias pulls the lip over itself on the short side of each
        # turn, exposing the underside along the oblique fall of the silk.
        turns = (279, 449, 673) if left else (318, 537)
        for level in turns:
            q = depth - level - 282 * u
            turn = bell(q, 0, 39) * smooth(0.145, -0.023, u)
            x += 19 * turn
            y += 25 * turn
            z += 24 * turn * (1 - (1.8 if left else 1.15) * smooth(0.0, 0.089, u))
        return xyz(x, y, z)

    def pleats(self, t, u):
        # Bias-cut folds fan out from each side of the opening. The crease
        # is narrower than the crest, and dies away before the next turn.
        a = 2 * pi * u
        phase = 5 * a + 0.57 * t + 0.7 * cos(3 * a - 0.65 * t)
        ripple = (sin(phase) + 0.4 * cos(8 * a - t)) * smooth(0.4, 2.7, t) * smooth(9, 7, t)
        projection = 2.6 * ripple
        shade = 0.135 + 0.15 * bell(t, 0.1, 1.2) - 0.12 * ripple
        for start, stop, levels, height, width in (
            (-0.09, 0.35, [1.5, 1.8, 2.8, 3.65, 4.29], 7, 0.33),
            (0.02, 0.30, [3.65, 3.5, 3.73, 4.6, 4.62], 5, 0.22),
            (-0.07, 0.36, [3.97, 4.18, 5.3, 6.43, 6.25], 8.5, 0.42),
            (-0.02, 0.24, [5.2, 5.58, 6.27, 6.63, 6.8], 5.4, 0.26),
            (0.02, 0.45, [6.4, 7.1, 7.4, 6.9, 6.8], 5, 0.36),
            (0.17, 0.69, [2.5, 2, 2.4, 3.2, 2.7], 4.5, 0.32),
            (0.25, 0.67, [5.5, 4.2, 4.8, 4, 3.5], 6, 0.39),
            (0.66, 1.04, [3, 3.76, 3.3, 2.15, 1.8], 4.8, 0.3),
            (0.7, 1.06, [6.6, 5.55, 5.17, 4.33, 3.1], 5.8, 0.37),
            (0.73, 1.12, [7.4, 6, 5.72, 5.8, 5.32], 5.6, 0.32),
        ):
            across = np.clip((u - start) / (stop - start), 0, 1)
            strength = sin(pi * across)
            line = spline(np.array(levels)[:, None], across)[:, 0]
            at = (t - line) / (width * (0.36 + 0.64 * strength))
            light = bell(at, -0.5, 1.3)
            shadow = bell(at, 0.55, 0.65)
            projection += height * strength * (light - 0.38 * shadow)
            shade += strength * (0.78 * shadow + 0.19 * bell(at, 1.2, 1.0) - 0.18 * light)
        return projection, shade

    def turnbacks(self, surface, color, u):
        # One edge rolls outwards as it clears the wrist, then falls back
        # over the lining. Let the other edge lag behind the first.
        i = np.arange(len(surface))[:, None]
        x, y, z = np.moveaxis(surface, -1, 0)
        left = self.side == "L"
        corners = (
            [
                (71, 0, 0),
                (76, -8, 11),
                (77.4, 4, 13),
                (82.3, 47, 0),
                (84, 32, 3),
                (88.6, 7, -2),
                (93, 0, 0),
            ]
            if left
            else [
                (69, 0, 0),
                (75.8, -8, 9),
                (83.1, 47, 7),
                (84, 41, 11),
                (91.4, -7, -2),
                (98, 0, 0),
            ]
        )
        dx, dz = np.moveaxis(profile(corners, i - 0.35 * sin(20 * u)), -1, 0)
        lap = smooth(0.145, 0.002, u)
        x += dx * lap * (0.92 if left else 0.8)
        z += dz * lap + 29 * bell(i, 81, 4.8) * smooth(0.1, -0.02, u)
        # Stagger the inner half of the bell in depth and height.
        inner = smooth(0.79, 1, u)
        if left:
            x -= (66 * bell(i, 88, 6.5) + 44 * bell(i, 124, 13) - 32 * bell(i, 108, 9)) * inner
            edge = bell(i, 82.8, 4.4) * smooth(0.14, -0.04, u)
            z -= 23 * bell(i, 79, 6.4) * smooth(0.19, 0.01, u)
            x += 17 * edge
            z -= 17 * edge
            y += 12 * edge
            x -= 23 * bell(i, 85, 6) * smooth(0.89, 1.0, u)
        else:
            x -= (26 * bell(i, 96, 14) + 33 * bell(i, 167, 24)) * inner
            z += 5 * bell(i, 86, 11) * inner
            x += 22 * bell(i, 96, 12) * smooth(0.31, -0.05, u)
            z -= 26 * bell(i, 137, 31) * inner
        # Thin the shadows toward the free end of each diagonal. The long
        # folds start at different points along the opening, leaving light
        # planes between them.
        for center, drift, span, rise, radius, strength in (
            (0.048, 0.039, 44, 0.15, 0.022, 0.95),
            (0.118, 0.043, 50, 2.36, 0.021, 0.70),
            (0.26, 0.036, 75, 0.4, 0.016, 0.72),
            (0.369, 0.04, 83, 1.46, 0.029, 0.78),
            (0.597, -0.043, 74, 2.93, 0.028, 0.67),
            (0.874, 0.038, 69, 2.7, 0.023, 0.72),
            (0.941, -0.037, 54, 1.24, 0.039, 0.9),
        ):
            turn = (i - 78) / span + rise + (0.4 if left else 0)
            ridge = center + drift * sin(3 * turn) + 0.014 * cos(5.3 * turn + rise)
            wave = (0.32 + 0.68 * sin(2.76 * turn - 0.78) ** 2) * smooth(62, 78, i) * smooth(245, 224, i)
            delta = (u - ridge) / (radius * (0.32 + 0.85 * wave))
            vein = strength * wave
            recess = bell(delta, 0, 0.58)
            relief = bell(delta, 1.26, 1.44)
            volume = (6 * relief - 5.6 * recess) * vein
            x += sin(2 * pi * u) * volume
            z += cos(2 * pi * u) * volume
            color += (0.45 * recess - 0.11 * relief) * vein

        # A long crease cuts diagonally through the smaller folds at the elbow.
        if left:
            along = u - 0.248 + 0.0085 * (i - 68)
            gather = bell(i, 73, 13) * smooth(0.33, 0.23, u)
            color += gather * (0.57 * bell(along, 0, 0.018) - 0.21 * bell(along, 0.04, 0.026))
            z += gather * (13 * bell(along, -0.035, 0.051) - 5 * bell(along, 0.003, 0.023))
        else:
            along = i - 66 - 52 * u - 4 * sin(18 * u)
            gather = smooth(0.02, 0.1, u) * smooth(0.4, 0.31, u)
            color += gather * (0.48 * bell(along, 0, 2.3) - 0.27 * bell(along, -3, 3.9))
            z += gather * (8 * bell(along, -3.4, 5.1) - 3 * bell(along, 0.003, 2.2))

    def drape(self, surface, color, rows, u):
        # Gather the width below the elbow into the vertical pleats.
        # The outer lip hangs forward, the return fold clears the skirt.
        x, _, z = np.moveaxis(surface, -1, 0)
        left = self.side == "L"
        gather = smooth(48, 89, rows) * smooth(214, 128, rows)
        x -= 0.31 * gather * np.maximum(x - 95, 0)
        fall = smooth(56, 142, rows)
        back = smooth(0.29, 0.58, u) * smooth(1, 0.81, u)
        x -= fall * (0.37 * x + (24 if left else 4))
        x += smooth(110, 225, rows) * (30 if left else 21) * back
        x += smooth(186, 244, rows) * (13 if left else 23)
        x -= (27 if left else 28) * bell(rows, 107, 37) * smooth(14, 107, x)
        z -= fall * 0.32 * (z - 76)
        if left:
            z += 39 * smooth(116, 232, rows)
        else:
            # Let the free sleeve fall behind the wrist and in front of the tail.
            z += 22 * smooth(110, 236, rows)
            x -= 28 * bell(rows, 116, 39)
            z -= 14 * bell(rows, 104, 32)
            x += 16 * smooth(194, 241, rows) * smooth(0.165, 0.01, u)
        lining = smooth(0.72, 0.91, u)
        color += smooth(54, 92, rows) * (0.12 * lining + 0.16 * bell(u, 0.94, 0.027))

    def cut(self):
        # u travels around the arm, starting at the front edge. Each row
        # below the elbow joins the outside, back and lining of the bell.
        u = np.linspace(0, 1, 145)
        a = u * 2 * pi
        body = self.fall(u)
        turn = a + (-3 if self.side == "R" else 2) * pi / 36
        band, trim, upper = self.armlet(turn)
        rows = self.shoulder(u, turn, band[-1])

        def free(points):
            return np.c_[points, np.zeros((len(u), 2))]

        blend = (rows[-1] + free(body[0])) * 0.5
        blend[:, 4] *= 0.62
        if self.side == "L":
            blend[:, 2] += 38 * np.maximum(0, cos(a))
        blend[:, 0] += (23 if self.side == "L" else 12) * cos(a) ** 4 - 5 * sin(a)
        blend[:, 1] += 12 * sin(a + 0.54)
        rows.extend([blend, free(body[0]), free(body[15])])
        t = np.arange(90)[:, None] / 10
        raw = spline(np.asarray(rows).reshape(len(rows), -1), t.ravel() / (len(rows) - 1)).reshape(
            len(t), len(u), 5
        )
        x, y, z, arm, cuff = np.moveaxis(raw, -1, 0)
        arm = np.clip(arm, 0, 1)
        cuff = np.clip(cuff, 0, 1 - arm)
        fullness, dye = self.pleats(t, u)
        if self.side == "L":
            fullness *= 1 - 0.9 * smooth(0.35, 0.81, abs(cos(a))) * smooth(5.8, 4.3, t)
        fullness *= 1 - 0.73 * smooth(0.53, 0.75, u) * smooth(0.98, 0.85, u)
        fullness *= 1 - smooth(0.87, 1, abs(cos(a))) * smooth(5.8, 4.8, t)
        # Pinch the heads of the folds into the band, then let them
        # spread and lose height before the first crease at the elbow.
        gather = smooth(0, 0.61, t) * smooth(1.6, 0.67, t)
        ridges = sin(9 * a - 0.5 * t + 0.8 * sin(3 * a + t))
        tuck = 0.65 * ridges + 0.35 * sin(14 * a + 0.6 * t)
        fullness += gather * (1.25 + 2.65 * tuck)
        dye += 0.71 * bell(t, 0, 0.31) + gather * (0.04 - 0.36 * tuck)
        # Pin tucks start far apart on the outer arm and fade at the elbow.
        for start, drift, reach in ((0.08, 0.09, 2.9), (0.25, -0.04, 3.6), (0.37, 0.07, 2.6)):
            pinch = smooth(0, 0.49, t) * smooth(reach, 0.67, t)
            line = (u - start - drift * t / reach) / (0.012 + 0.006 * t)
            crest = bell(line, 1.55, 1.36)
            valley = bell(line, 0, 0.77)
            fullness += pinch * (3.3 * crest - 0.82 * valley)
            dye += pinch * (0.56 * valley - 0.11 * crest)
        x += sin(a) * fullness
        if self.side == "L":
            y += 5 * bell(t, 1.96, 0.73) * smooth(0.02, 0.95, cos(a))
            crease = bell(t, 2.03, 0.82) * bell(u, 0.947, 0.056) * smooth(1, 0.982, u)
            z -= 4.65 * crease
            x += 2 * bell(t, 2.4, 0.52) * bell(u, 0.896, 0.045)
            # Continue the crease across the welded seam. The two edges
            # separate below this bend when the forearm approaches the face.
            seam = (u + 0.5) % 1 - 0.5
            # Ease the inside of the cuff over the forearm as the palm turns up.
            y += 11 * smooth(0, 4, t) * smooth(6.4, 4.3, t) * bell(seam, -0.014, 0.08)
            rim = bell(t, 2.4, 0.82) * bell(seam, -0.054, 0.068)
            # Keep this tuck above the elbow crease so the folds can slide past each other.
            pinch = smooth(1.4, 2.17, t) * smooth(2.99, 2.42, t)
            tuck = pinch * smooth(0.885, 0.963, u) * smooth(1, 0.982, u)
            x -= 17 * rim + 0.75 * tuck
            y += tuck - rim
            z += 2 * rim + 0.5 * tuck
            y += 17.5 * bell(t, 2.5, 1.4) * bell(seam, -0.056, 0.077)
            y -= 18 * bell(t, 3.6, 1.0) * bell(seam, -0.035, 0.122)
            z -= 10 * bell(t, 1.71, 0.63) * bell(u, 0.83, 0.088)
            z += 16 * bell(t, 6.53, 1.12) * (smooth(0.76, 0.95, u) - bell(u, 0.73, 0.078))
            z += 3 * bell(t, 4, 0.67) * bell(u, 0.179, 0.049)
            z += 2.1 * bell(t, 3.4, 0.84) * smooth(0.2, 0.91, cos(a))
            y -= 2.35 * bell(t, 3.6, 0.83) * smooth(0.2, 0.91, cos(a))
            z += 10 * bell(t, 6.35, 1.28) * (bell(u, 0.141, 0.069) - 0.5 * bell(u, 0.247, 0.059))
            tuck = smooth(5, 7.8, t) * smooth(0.17, 0.0, u)
            x -= tuck * 29 + bell(t, 7.99, 0.365) * smooth(0.18, 0.0, u) * 28
            z += tuck * 23 + 11 * bell(t, 8.5, 0.31) * smooth(0.21, 0.01, u)
            roll = smooth(6.15, 7.66, t) * smooth(8.99, 7.94, t) * smooth(0.83, 1, u)
            x += roll * 65
            z -= roll * 5
        else:
            x -= 4 * bell(t, 5.83, 0.74) * smooth(0.84, 1, u)
        # Relax the long edges under the turn of the wrist.
        under = smooth(6.3, 7.4, t) * smooth(8.65, 7.7, t)
        x += under * ((-5 if self.side == "L" else 2) * cos(a) - 4 * sin(2 * a))
        z -= (11 if self.side == "L" else 8) * cuff * smooth(1.4, 4.1, t) * smooth(0.36, 0.94, cos(a))
        z += cos(a) * fullness * (1 - 0.3 * cuff)
        y += cuff * fullness * 0.23
        stay = CUFF_OFFSET * MM_PER_UNIT if self.side == "L" else 0
        surface = np.concatenate((xyz(x, y, z) + cuff[..., None] * stay, body))
        # Ease the longitudinal tension into the flare below the elbow.
        for _ in range(34):
            surface[74:115] = 0.25 * (surface[73:114] + 2 * surface[74:115] + surface[75:116])
        arm, cuff = (np.pad(w, ((0, len(body)), (0, 0))) for w in (arm, cuff))
        train = smooth(290, 538, -surface[..., 1])
        train = np.minimum(train, 1 - arm - cuff)
        front = smooth(0.34, 0.10, u) + smooth(0.64, 0.95, u)
        dye += 0.08 * smooth(3, 5, t) * smooth(7, 6, t) * front
        v = np.linspace(0, 1, len(body))[:, None]
        grain = 2 * pi * (5.5 * u + 0.25 * v + 0.13 * sin(5 * v + 6 * u))
        shade = 0.16 - 0.17 * sin(grain) + 0.07 * cos(grain * 2)
        shade += 0.14 * smooth(0.68, 0.84, u) + 0.20 * bell(u, 0.97, 0.055)
        shade += 0.18 * bell(v, 0.94, 0.004) + 0.12 * bell(v, 0.974, 0.004)
        shade += 0.57 * smooth(0.991, 1, v)
        color = np.vstack([dye, shade])
        for _ in range(28):
            color[76:109] = 0.25 * (color[75:108] + 2 * color[76:109] + color[77:110])
        self.turnbacks(surface, color, u)
        rows = np.arange(len(surface))[:, None]
        if self.side == "R":
            inside = smooth(0.49, 0.76, u) * smooth(0.988, 0.86, u) * bell(rows, 42, 16)
            edge = smooth(0.65, 0.93, u) * smooth(40, 56, rows) * smooth(75, 59, rows)
            surface[..., 0] += 6 * inside + 6 * edge
            # The lower folds pass in front of the moving tail.
            surface[..., 2] += 8 * bell(rows, 125, 36) - 8 * inside
            surface[..., 0] += 34 * smooth(77, 156, rows) * smooth(0.47, 0.74, u)
        else:
            inside = bell(rows, 32, 16) * smooth(0.5, 0.74, u) * smooth(0.94, 0.826, u)
            edge = smooth(46, 60, rows) * smooth(82, 66, rows) * smooth(0.54, 0.810, u)
            surface[..., 0] += 4.5 * inside + 13 * edge
            surface[..., 0] += 23 * smooth(73, 86, rows) * smooth(178, 112, rows) * smooth(0.5, 0.8, u)
            surface[..., 1] -= 5 * bell(rows, 81, 5.3) * smooth(0.145, 0.002, u)
            # Roll the lower lip away from the little finger as the hand rises.
            surface[..., 0] += 33 * bell(rows, 92, 16) * smooth(0.13, 0, u)

        self.drape(surface, color, rows, u)
        border = smooth(OPENING - 0.4, OPENING + 1.5, rows)
        color += border * (0.89 * smooth(0.010, 0.002, np.minimum(u, 1 - u)) + 0.08 * bell(u, 0.024, 0.006))
        weights = {"Arm": arm, "Cuff": cuff, "Sleeve": 1 - arm - cuff - train, "Train": train}
        if self.side == "L":
            # Lift the crease inside the elbow and fan the two sides apart.
            fold = smooth(11, 31, rows) * smooth(55, 34, rows) * smooth(0.35, 0.94, cos(a))
            flare = (
                smooth(20, 51, rows)
                * smooth(72, 52, rows)
                * (bell(u, 0.176, 0.076) + 0.68 * bell(u, 0.775, 0.054))
            )
            fold += 1.19 * flare
            weights["Fold"] = np.minimum(weights["Sleeve"] * 0.93, fold * 0.322)
            weights["Sleeve"] -= weights["Fold"]
        # Share the last band ring with the silk. The opening, cord and
        # embroidery are still measured from this seam.
        panel = np.vstack([band, surface[1:]])
        tones = np.vstack([trim, color[1:]])
        zeros = np.zeros_like(upper)
        skin = {key: np.vstack([upper if key == "Arm" else zeros, w[1:]]) for key, w in weights.items()}
        skin["Clavicle"] = np.vstack([1 - upper, np.zeros_like(arm[1:])])
        self.sew("Water sleeve", panel, tones, skin, closed_rows=OPENING + len(band))
        self.bind_edge(surface, weights)
        self.embroider(surface)


def tailor(arm):
    for side in ("L", "R"):
        Sleeve(arm, side).cut()
