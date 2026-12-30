"""Read the finished animated GLB and drive its painted meshes, joints and facial targets."""

import json
import struct
from pathlib import Path

import moderngl as gl
import numpy as np
from acting import Acting
from skeleton import pose

from rendering import SHADERS
from rendering.character import GROUND, UNIT
from rendering.character import arm as arm_surface
from rendering.geometry import smooth
from rendering.graphics import rect

HERE = Path(__file__).parent
OFFSET = GROUND - 600


def sculpture(filename):
    raw = filename.read_bytes()
    size = struct.unpack_from("<I", raw, 12)[0]
    doc = json.loads(raw[20 : 20 + size])
    types = {5126: "<f4", 5123: "<u2", 5121: "u1"}

    def array(i):
        accessor = doc["accessors"][i]
        view = doc["bufferViews"][accessor["bufferView"]]
        dtype = np.dtype(types[accessor["componentType"]])
        return np.frombuffer(
            raw, dtype, count=view["byteLength"] // dtype.itemsize, offset=28 + size + view["byteOffset"]
        ).reshape(accessor["count"], -1)

    skin = doc["skins"][0]
    bind = array(skin["inverseBindMatrices"])
    origins = {
        doc["nodes"][id]["name"]: -b[12:15].astype(float) / UNIT - [0, OFFSET, 0]
        for id, b in zip(skin["joints"], bind)
    }
    origins.update({"Forearm.L": np.array([446, -858, -38]), "Forearm.R": np.array([-446, -858, -38])})
    anchor = arm_surface(-1.14, 1943, 11)
    for side, sgn in (("L", 1), ("R", -1)):
        origins["Wrist." + side] = np.array([sgn * 716, -1336, -45])
        origins["Charm." + side] = np.array([sgn * anchor[0], 600 - anchor[1], anchor[2]])
    ids = {name: i for i, name in enumerate(origins)}
    vertices, indices, expressions = [], [], []
    x = np.arange(65536) / 65535.0
    srgb = np.where(x < 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)
    offset = 0
    for mesh in doc["meshes"]:
        name = mesh["name"]
        if name in ("Upper lip", "Lower lip glint"):
            continue  # the speaking mouth follows local coordinates on Head
        p = mesh["primitives"][0]
        a = p["attributes"]
        pos = array(a["POSITION"]) / UNIT
        pos[:, 1] -= OFFSET
        n = len(pos)
        part = 1 if name == "Head" else 2 if name.startswith("Brow") else 0
        if "JOINTS_0" in a:
            joints = array(a["JOINTS_0"]).copy()
            weights = array(a["WEIGHTS_0"]) / 65535.0
            side = "L" if pos[:, 0].mean() > 0 else "R"
            arm, fore = ids["Arm." + side], ids["Forearm." + side]
            # The same hinge moves the edge of the fitted sleeve, bare forearm and bangle.
            if name.startswith(("Neck to wrist", "Inner cuff", "Turned edge", "Thread ·")):
                amount = smooth(1390, 1530, 600 - pos[:, 1])
                arm_weight = np.sum(np.where(joints == arm, weights, 0), axis=1)
                weights[joints == arm] *= np.broadcast_to((1 - amount)[:, None], weights.shape)[
                    joints == arm
                ]
                joints[:, 3] = fore
                weights[:, 3] = amount * arm_weight
                # The wrist opening is concealed inside the rigid bracelet.
                direction = np.array([0.55 if side == "L" else -0.55, -0.835, 0.0])
                end = (pos - origins["Wrist." + side]) @ direction
                pos -= (np.maximum(end - 6.0, 0.0) * 0.95)[:, None] * direction
            elif name.startswith(("Hand ·", "Nail ·")):
                joints[:] = ids["Wrist." + side]
                part = 3
            elif np.any(joints == ids["Wrist." + side]):
                # Rigid bangle and drop, neither may inherit the wrist twist.
                joints[:] = ids["Charm." + side] if np.max(-pos[:, 1]) > 1390 else fore
        else:
            joints = np.zeros((n, 4))
            weights = np.zeros_like(joints)
            weights[:, 0] = 1
        section = np.column_stack(
            [
                pos,
                array(a["NORMAL"]),
                srgb[array(a["COLOR_0"])[:, :3]],
                np.full(n, p["material"] + 1),
                np.full(n, part),
                joints,
                weights,
            ]
        ).astype("f")
        vertices.append(section)
        indices.append(array(p["indices"]).ravel().astype("u4") + offset)
        if "targets" in p:
            shapes = {
                key: array(target["POSITION"]) / UNIT
                for key, target in zip(mesh["extras"]["targetNames"], p["targets"])
            }
            if name == "Head":
                for s in (1, -1):
                    expressions.append(
                        (
                            slice(offset, offset + n),
                            s,
                            {"Blink": shapes["Blink"] * ((s * pos[:, 0]) > 0)[:, None]},
                        )
                    )
            else:
                expressions.append((slice(offset, offset + n), 1 if " · L" in name else -1, shapes))
        offset += n
    return origins, np.concatenate(vertices), np.concatenate(indices), expressions


class Actor:
    def __init__(self, ctx, resolution, model: Path):
        self.ctx = ctx
        self.origins, points, indices, self.expressions = sculpture(model)
        self.deform = np.zeros((max(s.stop for s, _, _ in self.expressions), 3), "f")
        self.surface = ctx.program(
            vertex_shader=(HERE / "actor.vert").read_text(),
            fragment_shader=(HERE / "actor.frag")
            .read_text()
            .replace("#include shade", (SHADERS / "shade.glsl").read_text()),
        )
        self.delta = ctx.buffer(reserve=len(points) * 12, dynamic=True)
        self.delta.clear()
        self.vao = ctx.vertex_array(
            self.surface,
            [
                (
                    ctx.buffer(points),
                    "3f 3f 3f 1f 1f 4f 4f",
                    "position",
                    "normal",
                    "pigment",
                    "finish",
                    "part",
                    "joints",
                    "weights",
                ),
                (self.delta, "3f", "delta"),
            ],
            ctx.buffer(indices),
        )
        self.color = ctx.texture(resolution, 4, dtype="f2")
        self.geometry = ctx.texture(resolution, 4, dtype="f4")
        for tex in [self.color, self.geometry]:
            tex.repeat_x = tex.repeat_y = False
            tex.filter = (gl.NEAREST, gl.NEAREST)
        self.target = ctx.framebuffer([self.color, self.geometry], ctx.depth_renderbuffer(resolution))
        self.ink = ctx.program(
            vertex_shader=rect,
            fragment_shader="#version 430\nin vec2 uv;out vec4 result;\n"
            + (SHADERS / "edges.glsl").read_text()
            + "\nvoid main(){result=drawInk(uv);}",
        )
        self.ink["source"] = 0
        self.ink["geometry"] = 1
        self.ink["texel"] = (1 / resolution[0], 1 / resolution[1])
        self.quad = ctx.vertex_array(self.ink, [])
        self.water = ctx.program(vertex_shader=rect, fragment_shader=(HERE / "water.frag").read_text())
        self.reflection = ctx.vertex_array(self.water, [])

    def act(self, performance: Acting):
        self.time = performance.time
        self.palette = pose(performance, self.origins)
        m = np.array([self.palette[k].T for k in self.origins], dtype="f")
        self.surface["bones"].write(m)
        target = self.deform
        target.fill(0)
        weights = {s: performance.face(s) for s in (-1, 1)}
        for section, side, deltas in self.expressions:
            for name, delta in deltas.items():
                w = weights[side].get(name, 0)
                if w:
                    target[section] += delta * w
        self.delta.write(target)
        s = self.surface
        s["voice"] = (performance.jaw, performance.spread, performance.smile, performance.surprise)
        s["emotion"] = (performance.sheepish, performance.frown, performance.wink, performance.gaze_y)
        s["gold"] = performance.gold
        s["blink"] = performance.blink
        s["fingers"] = (
            performance.time,
            performance.gesture(1, performance.time)[1],
            performance.gesture(-1, performance.time)[0],
        )

    def anchor(self, name, point):
        return (self.palette[name] @ [*point, 1])[:3]

    def draw(self, dest, shot, warm, light):
        self.target.use()
        self.ctx.enable_only(gl.DEPTH_TEST)
        self.target.clear(0, 0, 0, -8000)
        s = self.surface
        s["rotation"].write(np.ascontiguousarray(shot.basis.T, dtype="f"))
        s["center"] = tuple(shot.center)
        s["size"] = (shot.height * 8 / 9, shot.height * 0.5)
        s["distanceToTarget"] = shot.distance
        s["pan"] = shot.pan
        s["dawn"] = warm
        s["spark"] = light
        self.vao.render()
        dest.use()
        self.ctx.enable_only(gl.BLEND)
        self.ctx.blend_func = gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA
        self.color.use(0)
        self.geometry.use(1)
        if 16 <= self.time < 20 or 56 <= self.time < 60.82:
            x, y = shot.project((0.0, -3808.0, 0.0))
            if y < 1150:
                self.water["feet"] = (float(x), float(y))
                self.water["time"] = self.time
                self.water["lift"] = float(self.palette["Root"][1, 3] * 1080 / shot.height)
                self.reflection.render(vertices=3)
        s = self.ink
        s["scale"] = shot.height / self.target.height
        s["widthPx"] = min(5.5, max(1.18, 2.15 * self.target.height / shot.height))
        self.quad.render(vertices=3)
