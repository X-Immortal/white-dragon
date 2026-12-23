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
        color = linear(mix("fffdff", "9172b4", np.clip(shade, 0, 1)))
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
        h = -39 + t * 145
        level = h + (18 * sin(a + 0.24) + 5 * cos(2 * a - 2.7 * t)) * smooth(0.02, 0.53, t)
        fold = level + 7 * cos(3 * a + 0.016 * h) + 17 * cos(a + 3 * t - 0.25)
        w = profile(
            [(-42, 3), (-39, 20), (-25, 35), (-2, 44), (15, 42), (46, 42), (76, 38), (89, 35), (107, 38)], h
        )[..., 0]
        w = w + 1.8 * cos(5 * a + 2 * t) + 0.8 * sin(9 * a - t)
        shade = 0.095 + 0.086 * cos(5 * a + 2 * t)
        for i, (centre, height, size) in enumerate([(5, 6, 11), (26, 9, 8), (52, 12, 10), (83, 8, 8)]):
            dist = fold - centre + 4 * sin(a * i + 1) + 9 * cos(a - i * 0.5)
            w += height * bell(dist, 0, size) - 1.2 * bell(dist, -8, 4) + 3 * sin(a + i) * bell(dist, 0, 13)
            shade += 0.33 * bell(dist, -8, 6) - 0.18 * bell(dist, 0, 7)
        cutoff = smooth(0.77, 1, t)
        w += 7 * cutoff + 3 * t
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
            start = 17 if self.side == "L" else 24
            path = grid[start:, col]
            tangent = unit(np.gradient(path, axis=0))
            thread = unit(np.cross(tangent, [1, 0, 0]))
            across = np.cross(tangent, thread)
            ring = thread[:, None, :] * cos(angle)[:, None] + across[:, None, :] * sin(angle)[:, None]
            lip = path[:, None, :] + ring * 0.63
            a = anchor[start:, col, None]
            b = lower[start:, col, None]
            self.sew(
                "Selvage",
                lip,
                0.87 + 0.12 * cos(angle),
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

        row = 103 if self.side == "L" else 115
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
            part.colors = mix(part.colors, "ddd0ef", 0.14)
        for part in model.parts:
            obj = surface(part)
            obj.data.materials.append(bpy.data.materials["Frost · Thread"])
            rigging.skin(obj, self.actor, {"Train." + self.side: 1})

    def train(self):
        left = self.side == "L"
        # Each selvage is drawn independently. The low points are staggered,
        # with a larger sweep near the knee than at the crook of the elbow.
        raised = [
            (0, -21, 52, 16, 18, 47, 7),
            (41, -29, 59, -7, 39, 56, 7),
            (72, -32, 68, 43, 16, 57, 14),
            (116, -27, 72, 4, 58, 40, 24),
            (182, -16, 105, 82, 40, 38, 3),
            (192, -16, 105, 88, 34, 42, 1),
            (227, -9, 96, 26, 76, 49, 4),
            (242, -10, 92, 23, 74, 31, 3),
            (318, 5, 128, 100, 37, 26, 7),
            (327, 6, 129, 106, 39, 30, 9),
            (367, 6, 118, 36, 91, 39, 6),
            (381, 4, 120, 30, 98, 48, 7),
            (515, 10, 156, 132, 54, 35, -1),
            (533, 9, 161, 141, 49, 48, -6),
            (618, 2, 122, 39, 95, 34, 0),
            (647, 5, 124, 33, 102, 29, 5),
            (728, 8, 155, 122, 43, 40, 7),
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
            (344, 0, 112, 16, 74, 33, 8),
            (360, 1, 112, 13, 80, 27, 4),
            (466, 4, 106, 73, 28, 44, 1),
            (482, 0, 107, 80, 27, 51, -1),
            (577, -3, 100, 6, 87, 34, -4),
            (608, 0, 102, 10, 82, 29, 0),
            (708, 2, 153, 110, 51, 43, 3),
            (725, 2, 155, 113, 46, 50, 9),
            (826, 8, 132, 37, 102, 45, 10),
            (878, 6, 137, 52, 99, 33, 15),
        ]
        t = np.r_[np.linspace(0, 0.97, 156), 0.978, 0.985, 0.99, 0.995, 1][:, None]
        u = np.r_[0, 0.007, 0.015, np.linspace(0.026, 0.974, 61), 0.985, 0.993, 1][None, :]
        hem = (
            (829 if left else 801) + 81 * sin(2 * pi * u - 0.55) + 23 * sin(6 * pi * u) + 26 * cos(9 * pi * u)
        )
        d = t * (830 if left else 800) + (hem - (830 if left else 800)) * smooth(0.65, 1, t)
        inner, outer, lip, fold, z1, z2 = np.moveaxis(profile(raised if left else lowered, d), -1, 0)
        # Inward sweep of the long edge over the hip.
        pull = smooth(90, 221, d) * smooth(642, 389, d) * (21 if left else 12)
        inner -= pull
        lip -= pull * 0.22
        mid = 0.5 * (outer + inner)
        # The sheet turns back on itself twice. Its centre lies behind both edges.
        q = 2 * u - 1
        a = pi * q
        spread = np.abs(q)
        lobe = smooth(0.48, 0.986, spread)
        ramp = np.maximum(2 * spread - 1, 0)
        rise = 0.5 * (1 - cos(pi * np.minimum(1, 2 * spread)))
        edge = np.where(q < 0, lip, np.minimum(fold, mid + 0.165 * (outer - inner)))
        turn = mid + (1 if left else -1) * np.sign(q) * 0.5 * (outer - inner) * rise
        k = 0.16 * lobe + 0.84 * ramp**1.06
        x = turn * (1 - k) + edge * k
        valley = cos(2.25 * a + 0.7 * sin(d / 78)) + 0.53 * cos(5 * a + d / 90)
        x += sin(a) * (3 * valley + 2 * cos(6 * a - 1.9 * t)) * (1 - ramp) * smooth(0.26, 0.49, spread) + (
            38 if left else 61
        ) * smooth(518, 804, d)
        if not left:
            x += 39 * smooth(43, 179, d) * smooth(678, 398, d)
        grain = 5.35 * a + 0.85 * sin(d / 89 + a) + 1.1 * t
        ridge = sin(grain)
        dart = smooth(-0.65, 0.1, ridge) * (1 - smooth(0.1, 0.45, ridge))
        rear = -43 * cos(a) + (4 * valley + 3 * ridge) * smooth(0.46, 0.2, spread)
        flare = smooth(604, 393, d)
        near = (
            10 * ramp
            + smooth(0, 0.72, ramp) * (38 + 0.89 * z1)
            + (3 - 1.4 * flare) * sin(3 * pi * ramp)
            + 7 * ramp**3 * flare
        )
        far = (31 + 2 * flare + 0.39 * z2) * ramp + (2.6 - 1.6 * flare) * sin(2 * pi * ramp)
        front = np.where(q < 0, near, far)
        z = np.where(spread > 0.5, front, rear)
        z += (54 if left else 91) * smooth(62, 227, d) + 13 * bell(d, 147, 71)
        y = -d + 4 * sin(0.023 * d + 1.45 * q) * lobe * smooth(70, 202, d)
        y -= (19 if left else 12) * smooth(-0.65, -1, q) * smooth(35, 174, d) * smooth(510, 356, d)
        opening = np.array(
            [
                [-25, -6, 16, 0.84],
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
        blend = smooth(0, 89 if left else 118, d)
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
        fold = smooth(5, 68, d) * smooth(0.51, 0.76, spread) * smooth(1.02, 0.89, spread)
        z += (5.1 * peak - 1.3 * crease) * fold
        lower = smooth(220, 490, d)
        offset = xyz(x, y, z) + anchor[..., None] * CUFF_POSITION * MM_PER_UNIT * (
            binding.WRIST - binding.ELBOW
        )
        shade = (
            0.074 + 0.18 * (1 - spread) + 0.05 * valley - 0.125 * ridge + 0.16 * dart + 0.056 * cos(2 * grain)
        )
        shade += 0.17 * bell(spread, 0.618, 0.065) - 0.11 * bell(spread, 0.78, 0.06)
        shade += fold * (0.20 * crease - 0.13 * peak)
        shade += 0.20 * smooth(0.6, 0.96, q) + 0.14 * bell(t, 0.07, 0.063)
        shade += 0.17 * bell(t, 0.978, 0.005) + 0.24 * bell(t, 0.988, 0.002)
        shade += 0.78 * np.maximum(smooth(0.969, 0.998, spread), smooth(0.995, 1, t))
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
