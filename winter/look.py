"""Cycles shaders for painted porcelain, translucent locks and overcast daylight."""

import bpy
import numpy as np

from export import linear
from mesh import bell, mix, smooth


class Nodes:
    """Build connected Blender shader nodes. Socket values can be constants or links."""

    def __init__(self, name):
        self.mat = bpy.data.materials.new(name)
        self.mat.use_nodes = True
        self.mat.cycles.emission_sampling = "NONE"
        self.tree = self.mat.node_tree
        self.tree.nodes.clear()
        self.heights = {}

    def node(self, op, label="", **attributes):
        n = self.tree.nodes.new("ShaderNode" + op)
        n.label = label
        for key, value in attributes.items():
            setattr(n, key, value)
        return n

    def connect(self, node, values, output=0):
        for i, value in values.items():
            socket = node.inputs[i]
            if isinstance(value, bpy.types.NodeSocket):
                self.tree.links.new(value, socket)
            elif socket.type == "RGBA" and len(value) == 3:
                socket.default_value = (*value, 1.0)
            else:
                socket.default_value = value
        return node.outputs[output] if len(node.outputs) else None

    def math(self, operation, a, b, label=""):
        return self.connect(self.node("Math", label, operation=operation), {0: a, 1: b})

    def vector(self, operation, a, b, label=""):
        return self.connect(
            self.node("VectorMath", label, operation=operation),
            {0: a, 1: b},
            "Value" if operation == "DOT_PRODUCT" else "Vector",
        )

    def times(self, a, b):
        return self.vector("MULTIPLY", a, b)

    def tint(self, a, b, f, label=""):
        return self.connect(self.node("MixRGB", label, blend_type="MIX"), {0: f, 1: a, 2: b})

    def ramp(self, x, lo, hi, a=0, b=1, label=""):
        return self.connect(
            self.node("MapRange", label, interpolation_type="SMOOTHERSTEP", clamp=True),
            {0: x, 1: lo, 2: hi, 3: a, 4: b},
        )

    def emit(self, color, intensity=1):
        return self.connect(self.node("Emission"), {0: color, 1: intensity})

    def add(self, *shaders):
        a = shaders[0]
        for b in shaders[1:]:
            a = self.connect(self.node("AddShader"), {0: a, 1: b})
        return a

    def diffuse(self, color, rough=0.1):
        return self.connect(self.node("BsdfDiffuse"), {"Color": color, "Roughness": rough})

    def gloss(self, color, rough):
        return self.connect(self.node("BsdfAnisotropic"), {"Color": color, "Roughness": rough})

    def toon(self, color, size=0.5, soft=0.06):
        return self.connect(self.node("BsdfToon", component="DIFFUSE"), {0: color, 1: size, 2: soft})

    def finish(self, surface):
        out = self.node("OutputMaterial")
        self.connect(out, {0: surface})

        def arrange(n, level):
            if self.heights.get(n, -1) >= level:
                return
            self.heights[n] = level
            for socket in n.inputs:
                for link in socket.links:
                    arrange(link.from_node, level + 1)

        arrange(out, 0)
        row = {}
        for n, depth in self.heights.items():
            y = row.get(depth, 0)
            n.location = (-depth * 244, -y)
            row[depth] = y + 160 + min(12, len(n.inputs)) * 26 + 52 * int(n.type == "MIX_RGB")
        self.mat.diffuse_color = (0.42, 0.38, 0.5, 1.0)
        return self.mat


def character(kind):
    sh = Nodes("Frost · " + kind)
    normal = sh.node("NewGeometry")
    n = normal.outputs["Normal"]
    v = normal.outputs["Incoming"]
    facing = sh.vector("DOT_PRODUCT", n, v)
    base = sh.node("VertexColor", "Paint", layer_name="Portrait").outputs["Color"]
    pigment = sh.node("VertexColor", "Dye", layer_name="Pigment").outputs["Color"]
    if kind in {"Eye", "Ink", "Smile"}:
        if kind == "Eye":
            glare = sh.node("VertexColor", "Cornea", layer_name="Fire").outputs["Color"]
            light = sh.vector("ADD", sh.times(base, (0.47, 0.472, 0.6)), glare)
            return sh.finish(sh.add(sh.emit(light), sh.diffuse(sh.times(base, (0.43, 0.4, 0.48)))))
        return sh.finish(sh.add(sh.emit(base, 0.68), sh.diffuse(sh.times(base, (0.27, 0.25, 0.28)))))
    if kind in {"Silver", "Crystal", "Enamel"}:
        reflection = sh.gloss(sh.times(pigment, (0.51, 0.54, 0.59)), 0.19 if kind == "Crystal" else 0.25)
        shade = sh.tint(base, pigment, 0.4)
        matte = sh.toon(sh.times(shade, (0.49, 0.51, 0.62)), 0.49, 0.09)
        fill = sh.times(base, (0.185, 0.17, 0.31))
        return sh.finish(sh.add(sh.emit(fill), matte, reflection))
    # Pigment controls colour in direct light, the portrait bake retains contact
    # shadows beneath overlapping strands and embroidery under the awning.
    data = {
        "Face": ((0.249, 0.161, 0.191), 0.71, 0.53, 0.055, 0.145),
        "Skin": ((0.185, 0.139, 0.194), 0.68, 0.64, 0.075, 0.17),
        "Hair": ((0.125, 0.146, 0.212), 0.64, 0.54, 0.082, 0.26),
        "Horn": ((0.064, 0.081, 0.133), 0.49, 0.44, 0.081, 0.34),
        "Silk": ((0.102, 0.119, 0.173), 0.63, 0.48, 0.087, 0.266),
        "Thread": ((0.16, 0.153, 0.29), 0.36, 0.48, 0.096, 0.15),
    }
    env, direct, angle, soft, blend = data[kind]
    mixin = sh.tint(base, pigment, blend)
    sky = sh.vector("DOT_PRODUCT", n, (-0.51, -0.43, 0.746))
    ramp = sh.ramp(sky, 0.014, 0.28, 0.61, 1, "Open sky")
    if kind == "Face":
        ramp = sh.ramp(sky, -0.68, -0.21, 0.71, 1, "Cheek shadow")
    diffuse = sh.times(mixin, env)
    edge = sh.ramp(facing, 0.02, 0.29, 0.51, 1, "Contour")
    dark = sh.times(sh.times(diffuse, ramp), edge)
    if kind == "Face":
        # Smooth the diffuse response over the shallow relief of the nose and
        # lips. Keep the shadow under the fringe, with a broad reflected fill.
        daylight = sh.node("Value", "Snow light")
        daylight.name = "Snow light"
        daylight.outputs[0].default_value = 0.37
        softbox = sh.times(sh.times(mixin, (0.157, 0.135, 0.117)), daylight.outputs[0])
        dark = sh.vector("ADD", dark, sh.times(softbox, sh.ramp(facing, 0.12, 0.68, 0.42, 1)))
        real = sh.diffuse(sh.times(mixin, (0.044, 0.039, 0.036)))
        broad = sh.connect(
            sh.node("BsdfToon", component="DIFFUSE"),
            {0: sh.times(mixin, (0.249, 0.213, 0.189)), 1: 0.56, 2: 0.07, "Normal": (-0.16, -0.902, 0.402)},
        )
        # Painting a continuous patch of light across the mouth keeps the fine
        # lip geometry from casting horizontal bands as the head tilts.
        shaded = sh.add(sh.emit(dark), real, broad)
        mask = sh.node("VertexColor", "Soft light", layer_name="Cheeks").outputs["Color"]
        daylight_fill = sh.times((0.259, 0.217, 0.196), daylight.outputs[0])
        fill = sh.vector("ADD", (0.285, 0.182, 0.21), daylight_fill)
        painted = sh.emit(sh.times(base, fill))
        return sh.finish(sh.connect(sh.node("MixShader"), {0: mask, 1: shaded, 2: painted}))
    front = sh.times(mixin, sh.ramp(facing, 0.01, 0.17, 0.31, direct))
    light = sh.toon(front, angle, soft)
    rim = sh.diffuse(sh.times(mixin, (0.164, 0.177, 0.15)))
    if kind in {"Hair", "Silk", "Skin", "Horn"}:
        toward = sh.vector("DOT_PRODUCT", n, (0.962, 0.04, 0.277))
        radiance = sh.math("MULTIPLY", sh.ramp(toward, 0.73, 0.93), sh.ramp(facing, 0.025, 0.185))
        gain = {"Hair": 1.16, "Horn": 0.82, "Silk": 0.12, "Skin": 0.098}[kind]
        if kind == "Hair":
            exposed = sh.node("VertexColor", "Edge", layer_name="Edge").outputs["Color"]
            radiance = sh.times(radiance, exposed)
        dark = sh.vector("ADD", dark, sh.times(radiance, (gain, 0.778 * gain, 0.59 * gain)))
    if kind == "Hair":
        ribbon = sh.node("VertexColor", "Ribbon", layer_name="Lustre").outputs["Color"]
        dark = sh.vector("ADD", dark, sh.times(ribbon, (0.078, 0.082, 0.113)))
    layers = [sh.emit(dark), light, rim]
    if kind == "Horn":
        layers.append(sh.gloss((0.16, 0.145, 0.212), 0.36))
    elif kind == "Silk":
        layers.append(sh.gloss((0.012, 0.012, 0.016), 0.58))
    return sh.finish(sh.add(*layers))


def attr(mesh, name, color):
    a = mesh.color_attributes.get(name) or mesh.color_attributes.new(
        name=name, type="FLOAT_COLOR", domain="POINT"
    )
    rgba = np.column_stack((color, np.ones(len(color), dtype="f"))).astype("f")
    a.data.foreach_set("color", rgba.ravel())


def read(mesh, name="Portrait"):
    rgba = np.empty((len(mesh.vertices), 4), "f")
    mesh.color_attributes[name].data.foreach_get("color", rgba.ravel())
    return rgba[:, :3]


def paint(obj, group, points, materials):
    mesh = obj.data
    kind = mesh.materials[0].name.split(" · ")[-1]
    x, y, z = points.T
    if obj.name == "Head":
        kind = "Face"
        pigment = read(mesh, "Pigment")
        blush = 0.33 * bell(abs(x), 105, 48) * bell(y, 641, 29)
        color = mix(read(mesh), pigment, 0.8)
        color = mix(color, linear(np.array([0.921, 0.35, 0.47])), blush)
        highlight = (abs(x - 1 + 0.16 * (y - 652)) / 5.44) ** 1.3 + (abs(y - 652) / 7.64) ** 1.2
        color += smooth(1.37, 0.62, highlight)[:, None] * [0.837, 0.765, 0.69]
        nose = smooth(1.24, 0.42, ((x + 4 - 0.30 * (y - 666)) / 3.79) ** 2 + ((y - 665) / 6.16) ** 2)
        color *= (1 - 0.148 * nose - 0.048 * bell(x, 0, 14) * bell(y, 733, 4.9))[:, None]
        mask = smooth(590, 645, y) * smooth(786, 748, y) * smooth(133, 58, abs(x)) * smooth(90, 141, z)
        mask *= 0.928 - 0.1 * bell(x, 0, 29) * bell(y, 658, 24)
        attr(mesh, "Cheeks", np.column_stack([mask] * 3))
        attr(mesh, "Portrait", color)
        attr(mesh, "Pigment", color)
    elif group == "Hands" and kind == "Skin":
        from binding import HAND, WRIST

        u, t, depth = ((np.column_stack((abs(x), 600 - y, z)) - WRIST) @ HAND).T
        # A warm thenar pad, a cooler hollow, and two fine folds across the palm.
        pad = bell(u, -32, 27) * bell(t, 79, 31)
        soft = bell(t, 144, 16) + 0.54 * bell(t, 229, 12) + smooth(210, 271, t)
        center = bell(u, 0, 25) * bell(t, 94, 26)
        crease = bell(u, -11 - 0.008 * (t - 58) ** 2, 3.7) * bell(t, 81, 39)
        crease += bell(t, 122 - 0.18 * u - 0.003 * u * u, 3.3) * bell(u, 8, 39)
        crease += 0.49 * bell(t, 32.0 + 0.18 * u, 3.51) * bell(u, 0, 28)
        face = smooth(3, 15, depth)
        c = mix(read(mesh), linear(np.array([0.877, 0.385, 0.392])), 0.21 * pad + 0.21 * soft)
        c *= 1 - ((0.27 * crease + 0.091 * center) * face)[:, None]
        c += ((0.071 * pad + 0.025 * soft) * face)[:, None] * [1, 0.48, 0.29]
        attr(mesh, "Portrait", c)
        attr(mesh, "Pigment", c)
    elif kind == "Hair":
        wave = np.abs(x) + 0.13 * z
        streak = (
            16
            + 15 * np.sin(wave * 0.069)
            + 9 * np.sin(x * 0.238 + z * 0.13)
            + 4 * np.sin(z * 0.37 + x * 0.12)
        )
        width = 13 + 8 * np.cos(wave * 0.12)
        level = y - 394 + 0.13 * abs(x) - streak
        shine = smooth(width + 4, width - 2, abs(level)) * smooth(0.0, 0.59, read(mesh)[:, 0])
        shine += 0.36 * bell(y, 888 + 38 * np.cos(x * 0.023), 82) * smooth(0.54, 0.959, read(mesh)[:, 0])
        attr(mesh, "Lustre", np.broadcast_to(shine[:, None], points.shape))
        exposed = 0.07 + 0.93 * np.maximum(smooth(91, 198, abs(x)), smooth(368, 239, y))
        attr(mesh, "Edge", np.broadcast_to(exposed[:, None], points.shape))
    elif kind == "Eye":
        from face import eye_height

        side = np.sign(x.mean())
        dx = x - side * (94.6 + side * 0.4)
        dy = y - eye_height(94.6 + side * 0.4, 599.4, side)
        d = np.hypot(dx / 33.8, (dy + 1.75) / 36.4)
        core = read(mesh, "Pigment")
        iris = mix(core, core**1.48, 0.88 * smooth(1.04, 0.91, d))
        iris *= 1.0 - 0.25 * smooth(0.97, 1.07, d)[:, None]
        fire = np.zeros_like(core)
        for xx, yy, rx, ry, g in [
            (3.4, -8.9, 3.5, 4.1, 1.82),
            (10, -7, 1.4, 1.2, 0.59),
            (-side * 31, 8.6, 2.7, 1.61, 0.67),
            (0, 23, 14, 7, 0.109),
        ]:
            q = ((dx - xx) / rx) ** 2 + ((dy - yy) / ry) ** 2
            fire += (smooth(1.36, 0.57, q) * g)[:, None] * [0.94, 0.82, 1.2]
        fire += np.maximum(0.0, bell(d, 0.62, 0.27) * smooth(-14, 11, dy))[:, None] * [0.073, 0.054, 0.22]
        attr(mesh, "Portrait", iris)
        attr(mesh, "Fire", fire)
    if kind not in materials:
        materials[kind] = character(kind)
    mesh.materials[0] = materials[kind]
    if group in {"Eyes", "Eyelids", "Face"} and obj.name != "Head":
        obj.visible_shadow = False


def silhouette():
    sh = Nodes("Frost · Linework")
    mask = sh.node("NewGeometry").outputs["Backfacing"]
    visible = sh.node("LightPath").outputs["Is Camera Ray"]
    edge = sh.math("MULTIPLY", sh.math("SUBTRACT", 1, mask), visible)
    clear = sh.node("BsdfTransparent").outputs[0]
    ink = sh.emit((0.025, 0.016, 0.046))
    return sh.finish(sh.connect(sh.node("MixShader"), {0: edge, 1: clear, 2: ink}))


def outline(obj, group, ink):
    widths = {
        "Face": 1.22,
        "Ears": 0.91,
        "Hands": 0.83,
        "Hair": 0.74,
        "Fringe": 0.73,
        "Back hair": 0.8,
        "Underlayer": 0.64,
        "Horns": 0.86,
        "Pearl knot": 0.7,
        "Parting": 0.89,
        "Arms": 0.84,
        "Silk": 0.68,
        "Wings": 0.92,
        "Sleeves": 0.72,
        "Winter": 0.78,
    }
    w = widths.get(group, 0)
    if (
        not w
        or len(obj.data.vertices) < 600
        or obj.name.startswith(("Fine", "Glaze", "Thread", "Fringe fibre", "Tufts"))
    ):
        return
    obj.data.materials.append(ink)
    line = obj.modifiers.new("Line weight", "SOLIDIFY")
    line.thickness = w * 0.00036
    line.offset = 1.0
    line.use_flip_normals = True
    line.material_offset = 1
    line.use_rim = False
    line.use_quality_normals = True
