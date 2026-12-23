"""The observatory's detached sleeves. Coordinates are in millimetres about each elbow."""

import binding
import bpy
import look
import numpy as np
import rigging
from numpy import cos, pi, sin
from pose import CUFF_POSITION

from arms import arm as upper_arm
from export import UNIT, linear
from mesh import bell, mix, profile, smooth, unit, xyz

MM_PER_UNIT = UNIT * 1000
EYE_LINE = np.array([0, 600, 0])
DRAWING_AXES = np.array([1, -1, 1])


def elbow_space(drawing):
    return ((drawing - EYE_LINE) * DRAWING_AXES - binding.ELBOW) * MM_PER_UNIT


class Sleeve:
    def __init__(self, actor, side):
        self.actor = actor
        self.side = side
        self.mirror = np.array([1 if side == "L" else -1, 1, 1])

    def sew(self, name, grid, shade, weights, *, tube=False, reverse=False):
        rows, cols = grid.shape[:2]
        p = (grid.reshape(-1, 3) * 0.001 + binding.ELBOW * UNIT) * self.mirror
        p = rigging.EYE + p @ rigging.TO_Z.T
        ids = np.arange(rows * cols).reshape(rows, cols)
        if tube:
            ids = np.c_[ids, ids[:, 0]]
        faces = np.stack([ids[:-1, :-1], ids[1:, :-1], ids[1:, 1:], ids[:-1, 1:]], -1).reshape(-1, 4)
        if (self.side == "R") != reverse:
            faces = faces[:, ::-1]
        mesh = bpy.data.meshes.new(f"{name}.{self.side}")
        mesh.from_pydata(p.tolist(), [], faces.tolist(), shade_flat=False)
        mesh.update()
        shade = np.broadcast_to(shade, (rows, cols)).ravel()
        dye = "5d467e" if name == "Selvage" else "9980be"
        color = linear(mix("fffdff", dye, np.clip(shade, 0, 1)))
        for key in ("Portrait", "Pigment"):
            look.attr(mesh, key, color)
        mesh.materials.append(bpy.data.materials["Frost · Silk"])
        obj = bpy.data.objects.new(mesh.name, mesh)
        bpy.data.collections["Sleeves"].objects.link(obj)
        rigging.skin(
            obj,
            self.actor,
            {k + "." + self.side: np.broadcast_to(v, (rows, cols)).ravel() for k, v in weights.items()},
            units=1024,
        )
        if obj.modifiers.get("Deform"):
            obj.modifiers["Deform"].use_deform_preserve_volume = False
        return obj

    def mantle(self):
        # The bias-cut hem sits high on the inside of the elbow.
        a = np.arange(80)[None, :] * 2 * pi / 80
        t = np.r_[np.linspace(0, 0.956, 28), 0.977, 0.991, 1.0][:, None]
        x, z = sin(a), cos(a)
        y = 1212 - 28 * bell(x, 0.22, 0.52)
        start = elbow_space(upper_arm(a, y, 6))
        edge = 41 * z - 6 - 11 * x + 7 * cos(2 * a - 0.4) + 6 * sin(3 * a + 0.87)
        if self.side == "L":
            edge += 7 * smooth(0.64, 0.96, z)
        h = 85 - t * (85 - edge)
        k = smooth(0, 1, t)
        fold = cos(5 * a - 2.3 * t) + 0.31 * sin(8 * a + 2 * t)
        width = 39 + 8 * k + 8 * k * k + fold * (1.8 + 4 * k)
        slant = smooth(0.71, 0.98, t)
        radius = width + 3 * slant - 8 * k * (self.side == "R")
        target = xyz(-0.39 * h + radius * x + 6 * k, h, 0.08 * h + (radius - 5 * k) * z - 8 * k)
        if self.side == "L":
            target[..., 2] -= 13 * smooth(0.2, 0.84, z) * smooth(0.28, 0.85, t)
        top = (
            start
            + xyz(0.37 * t * 75, -t * 75, -t * 7)
            + xyz(8 * x, 0, 8 * z) * smooth(0.02, 0.33, t)[..., None]
        )
        pos = top + (target - top) * smooth(0.04, 0.64, t)[..., None]
        shadow = 0.05 + 0.1 * (1 - fold) + 0.14 * bell(t, 0.04, 0.13) + 0.12 * bell(t, 0.71 + 0.08 * x, 0.08)
        shadow += 0.57 * smooth(0.979, 0.999, t) + 0.13 * bell(t, 0.936, 0.012)
        self.sew("Folded mantle", pos, shadow, {"Arm": 1}, tube=True)
        lining = elbow_space(upper_arm(a, 1222 + t * 244, 7 + (13 + 6 * sin(4 * a + 8 * t)) * k))
        self.sew("Lining", lining, 0.4 + 0.16 * fold, {"Arm": 1}, tube=True)

    def gather(self):
        # A full bag of silk at the elbow, drawn into diagonal folds by the forearm.
        a = np.arange(88)[None, :] * 2 * pi / 88
        t = np.linspace(0, 1, 72)[:, None]
        axis = unit(binding.WRIST - binding.ELBOW)
        front = unit(np.cross(axis, [1, 0, 0]))
        outside = np.cross(front, axis)
        r = sin(a)[..., None] * outside + cos(a)[..., None] * front
        left = self.side == "L"
        h = -39 + t * (141 if left else 145)
        level = h + (18 * sin(a + 0.24) + 5 * cos(2 * a - 2.7 * t)) * smooth(0.02, 0.53, t)
        fold = h + 8 * cos(3 * a + 0.014 * h) + (22 if left else 16) * sin(a + 1.55 * t - 1.2) - 8 * cos(a)
        if not left:
            fold += 14 * cos(a - 1.25) + 9 * cos(2 * a + 2.1 * t) + 0.28 * h * sin(a)
        w = profile(
            [(-42, 3), (-39, 14), (-25, 29), (-2, 44), (15, 42), (46, 42), (76, 38), (89, 35), (107, 38)], h
        )[..., 0]
        w = w + 1.8 * cos(5 * a + 2 * t) + 0.8 * sin(9 * a - t)
        shade = 0.095 + 0.086 * cos(5 * a + 2 * t)
        for i, (centre, height, size) in enumerate([(0, 5, 10), (27, 4.2, 8), (61, 6.9, 9), (93, 5.1, 11)]):
            dist = fold - centre + 4 * sin(a * i + 1) + 9 * cos(a - i * 0.5)
            crease = 0.56 + 0.44 * cos(a * 2 + 1.7 * i)
            w += (
                (height * crease + 1.2) * bell(dist, 0, size)
                - 1.6 * bell(dist, -7, 4)
                + 2.3 * sin(a + i) * bell(dist, 0, 13)
            )
            shade += (0.27 + 0.23 * crease) * bell(dist, -8, 4.6) - 0.18 * bell(dist, 0, 7)
        cutoff = smooth(0.77, 1, t)
        w += 4 * cutoff + 1.7 * t
        if left:
            level -= (13 * sin(a - 0.18) - 10 * bell(cos(a), -1, 0.49)) * smooth(0.16, 0.96, t)
            w -= 4 * smooth(0.18, 0.86, t)
            hanging = smooth(0.23, 0.98, t) * smooth(0.0, -0.61, cos(a + 0.42))
            ridge = 3 * a - 1.24 * t - 0.51
            w += (10 + 5 * cos(ridge) + 3 * sin(7 * a - t)) * hanging
            level += (-5 + 5 * cos(ridge)) * hanging
            shade += hanging * (0.22 * sin(ridge) + 0.12 * cos(7 * a - t))
        else:
            w += cos(a * 4 + 2.4 * t) - 0.7 * sin(7 * a - 4 * t)
            w += 6 * bell(h, 76, 32) * smooth(-0.9, 0.5, sin(a - 0.7))
            level += 5 * sin(2 * a + 1.5) * smooth(0.3, 1, t)
            # Pull the outer rim along the resting wrist.
            level += (7 + 12 * cos(a - 0.86)) * smooth(0.28, 1, t)
            w += 7 * smooth(0.72, 1, t) * sin(a + 0.3)
        shade += 0.25 * bell(t, 0.946, 0.013)
        shade += 0.45 * smooth(0.982, 1, t)
        pos = r * w[..., None] + axis * level[..., None]
        self.sew("Gathered silk", pos, shade, {"Forearm": 1}, tube=True)

    def edging(self, grid, anchor, lower):
        # Both edges are rolled over a fine lilac cord. Copy the cloth
        # weights at the seam so the piping continues through a wrist turn.
        angle = np.arange(8) * 2 * pi / 8
        for col in (0, -1):
            # The binding starts beyond the turned-back cuff.
            start = 11 if self.side == "L" else 18
            path = grid[start:, col]
            tangent = unit(np.gradient(path, axis=0))
            thread = unit(np.cross(tangent, [1, 0, 0]))
            across = np.cross(tangent, thread)
            ring = thread[:, None, :] * cos(angle)[:, None] + across[:, None, :] * sin(angle)[:, None]
            lip = path[:, None, :] + ring * 0.78
            a = anchor[start:, col, None]
            b = lower[start:, col, None]
            self.sew(
                "Selvage",
                lip,
                0.87 + 0.1 * cos(angle),
                {"Sleeve": 1 - a - b, "Cuff": a, "Train": b},
                tube=True,
                reverse=True,
            )

    def embroider(self, grid):
        from portrait import surface

        from brocade import brocade
        from mesh import Sculpture
        from ornaments import weave

        model = Sculpture()
        model.group = "Sleeve knots"
        points = (grid / MM_PER_UNIT + binding.ELBOW) * self.mirror * DRAWING_AXES + EYE_LINE
        brocade(model, points[:, ::-1], 143)
        # Fit the six ribbons in a tangent frame, then let their undersides
        # follow the silk. A fixed number of quads would stretch at each fold.
        from mathutils.bvhtree import BVHTree

        row = 99 if self.side == "L" else 111
        patch = points[row - 9 : row + 10, :16]
        ids = np.arange(patch.size // 3).reshape(patch.shape[:2])
        faces = np.stack([ids[:-1, :-1], ids[1:, :-1], ids[1:, 1:], ids[:-1, 1:]], -1).reshape(-1, 4)
        cloth = BVHTree.FromPolygons(patch.reshape(-1, 3).tolist(), faces.tolist())
        center = points[row, 7]
        width = unit(points[row, 6] - points[row, 8])
        height = unit(points[row + 1, 7] - points[row - 1, 7])
        normal = unit(np.cross(width, height))
        if normal[2] < 0:
            normal = -normal
        width = unit(np.cross(height, normal))
        count = len(model.parts)
        weave(model, np.zeros(3), np.eye(3), steps=27, segments=12)
        for part in model.parts[count:]:
            x, y, z = part.vertices.T
            offsets = 0.73 * (x[:, None] * width + y[:, None] * height)
            silk = []
            for base in center + offsets:
                hit = cloth.ray_cast(base + normal * 69, -normal, 138)[0]
                if hit is None:
                    raise ValueError(f"The embroidery leaves the {self.side} panel")
                silk.append(hit)
            part.vertices = np.array(silk) + (z * 0.43 + 6.5)[:, None] * normal
            part.colors = mix(part.colors, "f5efff", 0.34)
        for part in model.parts:
            obj = surface(part)
            obj.data.materials.append(bpy.data.materials["Frost · Silk"])
            rigging.skin(obj, self.actor, {"Train." + self.side: 1})

    def train(self):
        left = self.side == "L"
        # Each selvage is drawn independently. The low points are staggered,
        # with a larger sweep near the knee than at the crook of the elbow.
        raised = [
            (0, -22, 52, 16, 18, 52, 7),
            (41, -40, 61, -10, 41, 47, 9),
            (78, -41, 79, 52, -8, 42, 11),
            (122, -41, 80, 8, 61, 29, 12),
            (181, -12, 105, 86, 23, 52, -4),
            (201, -13, 105, 68, 51, 68, -8),
            (228, -7, 91, 25, 84, 65, 3),
            (242, -7, 92, 25, 89, 48, 11),
            (297, 4, 126, 107, 24, 14, 12),
            (312, 7, 119, 94, 52, 47, 5),
            (369, 6, 115, 20, 91, 65, 6),
            (390, 5, 115, 26, 98, 64, 7),
            (471, 7, 156, 135, 54, 35, -1),
            (501, 6, 152, 139, 49, 48, -6),
            (584, 4, 122, 35, 95, 34, 0),
            (602, 5, 124, 25, 102, 29, 5),
            (689, 8, 155, 121, 43, 40, 7),
            (809, 4, 156, 45, 127, 32, 9),
            (929, 3, 149, 75, 115, 53, 21),
        ]
        lowered = [
            (0, -60, 55, -32, -4, 66, 19),
            (78, -59, 52, -31, -12, 64, 18),
            (137, -43, 60, 32, -16, 50, 10),
            (148, -40, 65, 42, -3, 41, 9),
            (214, -23, 74, -13, 33, 34, 0),
            (225, -20, 74, -14, 39, 36, 2),
            (276, -4, 86, 57, 19, 49, 8),
            (293, -2, 85, 66, 15, 32, 6),
            (344, 0, 112, 14, 74, 33, 8),
            (364, -3, 118, 11, 80, 27, 4),
            (436, 0, 113, 80, 28, 44, 1),
            (448, 0, 117, 82, 27, 51, -1),
            (537, -3, 108, 3, 87, 34, -4),
            (570, 0, 102, 7, 82, 29, 0),
            (672, 2, 142, 112, 51, 43, 3),
            (692, 2, 143, 102, 46, 50, 9),
            (826, 8, 132, 37, 102, 45, 10),
            (878, 6, 137, 52, 99, 33, 15),
        ]
        t = np.r_[np.linspace(0, 0.97, 156), 0.978, 0.985, 0.99, 0.995, 1][:, None]
        u = np.r_[0, 0.007, 0.015, np.linspace(0.026, 0.974, 61), 0.985, 0.993, 1][None, :]
        hem = (
            (829 if left else 801) + 81 * sin(2 * pi * u - 0.55) + 23 * sin(6 * pi * u) + 26 * cos(9 * pi * u)
        )
        d = t * (830 if left else 800) + (hem - (830 if left else 800)) * smooth(0.65, 1, t)
        pattern = np.asarray(raised if left else lowered)
        inner, outer, lip, fold, z1, z2 = np.moveaxis(profile(pattern, d), -1, 0)
        lip += 0.77 * (np.interp(d, pattern[:, 0], pattern[:, 3]) - lip) * smooth(498, 389, d)
        # Inward sweep of the long edge over the hip.
        pull = smooth(90, 221, d) * smooth(642, 389, d) * (30 if left else 15)
        inner -= pull
        lip -= pull * 0.46
        mid = 0.5 * (outer + inner)
        clearance = smooth(51, 120, d) * smooth(821, 717, d)
        # Expose both faces of the flounce between successive return folds.
        lip += (-26 if left else 22) * clearance
        fold += (4 if left else -5) * clearance
        # The sheet turns back on itself twice. Its centre lies behind both edges.
        q = 2 * u - 1
        a = pi * q
        spread = np.abs(q)
        lobe = smooth(0.48, 0.986, spread)
        ramp = np.maximum(2 * spread - 1, 0)
        rise = sin(pi * np.minimum(0.5, spread))
        edge = np.where(q < 0, lip, np.minimum(fold, mid + 0.165 * (outer - inner)))
        turn = mid + (1 if left else -1) * np.sign(q) * 0.5 * (outer - inner) * rise
        k = 0.08 * lobe + 0.92 * ramp**1.16
        x = turn * (1 - k) + edge * k
        valley = cos(2.25 * a + 0.7 * sin(d / 78)) + 0.53 * cos(5 * a + d / 90)
        x += sin(a) * (3 * valley + 2 * cos(6 * a - 1.9 * t)) * (1 - ramp) * smooth(0.26, 0.49, spread) + (
            30 if left else 51
        ) * smooth(518, 804, d)
        if not left:
            x += 39 * smooth(43, 179, d) * smooth(678, 398, d)
        sweep = smooth(112, 267, d) * smooth(789, 587, d)
        if left:
            x -= (62 + 5 * cos(a)) * sweep
        else:
            x -= 16 * sweep
        grain = 5.35 * a + 0.85 * sin(d / 89 + a) + 1.1 * t
        ridge = sin(grain)
        dart = smooth(-0.65, 0.1, ridge) * (1 - smooth(0.1, 0.45, ridge))
        rear = -43 * cos(a) + (4 * valley + 3 * ridge) * smooth(0.46, 0.2, spread)
        flare = smooth(604, 393, d)
        near = (
            (58 + 0.86 * z1 + 8 * flare) * ramp + (4.5 + 0.1 * z1) * sin(pi * ramp) + 1.9 * sin(2 * pi * ramp)
        )
        far = (31 + 2 * flare + 0.39 * z2) * ramp + (2.6 - 1.6 * flare) * sin(2 * pi * ramp)
        front = np.where(q < 0, near, far)
        z = np.where(spread > 0.5, front, rear)
        z += (
            5.4
            * (sin(ramp * 4.46 + 0.8 * sin(d / 84)) + 0.29 * sin(ramp * 10.5 + 0.43 * sin(d / 40)))
            * smooth(0.48, 0.68, spread)
        )
        z += (65 if left else 94) * smooth(62, 227, d) + (84 if left else 23) * sweep + 13 * bell(d, 147, 71)
        y = -d + 6 * sin(0.023 * d + 1.45 * q) * lobe * smooth(70, 202, d)
        y += (8 if left else -8) * sin(pi * ramp) * smooth(53, 132, d) * smooth(746, 593, d)
        y -= (9 if left else 7) * smooth(-0.65, -1, q) * smooth(35, 174, d) * smooth(510, 356, d)
        opening = np.array(
            [
                [-24, -6, 20, 0.81],
                [-35, -6, 14, 0.65],
                [-36, -3, 6, 0.41],
                [-31, -4, -19, 0.1],
                [0, -8, -34, 0],
                [32, -12, -22, 0],
                [37, -7, -6, 0.18],
                [34, -7, 11, 0.53],
                [29, -4, 16, 0.84],
            ]
            if left
            else [
                [25, 4, 21, 0.85],
                [27, 3, 22, 0.63],
                [33, 4, 12, 0.25],
                [32, 0, -15, 0],
                [3, -8, -34, 0],
                [-15, -18, -19, 0.05],
                [-22, -28, -9, 0.32],
                [-13, -34, 4, 0.61],
                [0, -37, 12, 0.84],
            ]
        )
        from mesh import spline

        tx, ty, tz, pin = np.moveaxis(spline(opening, u), -1, 0)
        blend = smooth(0, 94 if left else 118, d)
        if left:
            z += smooth(0.1, -0.52, q) * smooth(125, 31, d) * 11
            x += 7 * smooth(-0.55, -0.91, q) * smooth(14, 88, d) * smooth(120, 87, d)
        anchor = np.clip(pin, 0, 1) * (1 - blend)
        x = tx * (1 - blend) + x * blend
        y = (ty - d) * (1 - blend) + y * blend
        z = tz * (1 - blend) + z * blend
        if not left:
            # The inside edge falls around the raised knot on the sash.
            x += (14 + 11 * smooth(0, 0.45, q)) * smooth(10, 68, d) * smooth(221, 124, d)
        # Pressure at the turned-back opening creates diagonal folds. Let
        # them fall out gradually before the silk flares past the waist.
        roll = d + (x * 0.41 if left else -x * 0.62) + 13 * sin(3 * a - 0.8) + 2 * sin(a * 7)
        peak = (
            bell(roll, 44, 8)
            + 0.96 * bell(roll, 73, 11)
            + 0.81 * bell(roll, 112, 14)
            + 0.47 * bell(roll, 159, 17)
        )
        crease = (
            bell(roll, 34, 6) + bell(roll, 61, 8) + 0.81 * bell(roll, 97, 11) + 0.53 * bell(roll, 139, 14)
        )
        fold = smooth(5, 68, d) * smooth(0.47, 0.67, spread) * smooth(1.02, 0.89, spread)
        z += (5.1 * peak - 2.7 * crease) * fold
        lower = smooth(220, 490, d)
        offset = xyz(x, y, z) + anchor[..., None] * CUFF_POSITION * MM_PER_UNIT * (
            binding.WRIST - binding.ELBOW
        )
        shade = (
            0.028 + 0.14 * (1 - spread) + 0.04 * valley - 0.088 * ridge + 0.18 * dart + 0.036 * cos(2 * grain)
        )
        shade += 0.05 * bell(spread, 0.615, 0.04) - 0.07 * bell(spread, 0.79, 0.04)
        shade += fold * (0.20 * crease - 0.13 * peak)
        shade += 0.22 * bell(spread, 0.968, 0.006) - 0.1 * bell(spread, 0.94, 0.024)
        # Recessed silk stays lavender behind a pale, knife-edged fold.
        shade += 0.17 * smooth(0.32, 0.6, q) + 0.13 * bell(t, 0.07, 0.063)
        angle = (lip - inner) / (outer - inner)
        depth = angle if left else 1 - angle
        under = smooth(0.34, 0.96, q)
        shade += (0.07 + 0.44 * smooth(0.11, 0.65, depth)) * under * clearance
        # Small facets fan from each point of suspension into the broad hanging panel.
        cut = ramp * (0.44 + 0.72 * depth) + 0.07 * sin(0.021 * d) + 0.12 * sin(0.038 * d + ramp)
        edge_shadow = 0.26 * smooth(0.52, 0.565, cut) * smooth(0.78, 0.584, cut)
        edge_shadow += 0.32 * smooth(0.16, 0.21, cut) * smooth(0.33, 0.22, cut)
        edge_shadow += 0.19 * smooth(0.91, 0.95, cut)
        shade += (edge_shadow - 0.12) * smooth(-0.44, -0.62, q) * smooth(30, 109, d)
        shade += (0.31 + 0.16 * sin(0.033 * d + 4 * a)) * smooth(0.49, 0.24, spread)
        shade += 0.11 * smooth(0.13, 0.25, spread) * smooth(0.44, 0.26, spread)
        shade += 0.24 * bell(t, 0.978, 0.005) + 0.24 * bell(t, 0.988, 0.002)
        shade += 0.88 * np.maximum(smooth(0.969, 0.998, spread), smooth(0.995, 1, t))
        self.sew(
            "Water sleeve",
            offset,
            shade,
            {"Sleeve": 1 - anchor - lower, "Cuff": anchor, "Train": lower},
            reverse=left,
        )
        self.edging(offset, anchor, lower)
        self.embroider(offset)


def inside_elbow(obj):
    # Only the visible ends of the arm meet the two openings. The lining
    # replaces the skin between the armlet and the gathered cuff.
    import bmesh
    import studio

    points = studio.vertices(obj)
    local = (points - EYE_LINE) * DRAWING_AXES
    local[:, 0] = abs(local[:, 0])
    along = (local - binding.ELBOW) @ unit(binding.WRIST - binding.ELBOW) * MM_PER_UNIT
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    remove = [v for v in bm.verts if -76 < along[v.index] < 65]
    bmesh.ops.delete(bm, geom=remove, context="VERTS")
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()


def tailor(arm):
    for obj in bpy.data.collections["Arms"].objects:
        inside_elbow(obj)
    for side in ("L", "R"):
        sleeve = Sleeve(arm, side)
        sleeve.mantle()
        sleeve.gather()
        sleeve.train()
