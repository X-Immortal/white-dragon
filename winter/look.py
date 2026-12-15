"""Cel shading for the character and coloured linework in the winter scene."""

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
        if isinstance(b, (int, float)):
            b = (b, b, b)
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


# Three values per material, in scene-linear RGB. The coloured terminator
# separates the lit plane from deep shadow without turning white hair grey.
PALETTES = {
    # recess, half tone, light, shadow break, light break
    "Hair": ((0.147, 0.169, 0.25), (0.377, 0.412, 0.499), (0.694, 0.736, 0.806), -0.15, 0.39),
    "Horn": ((0.101, 0.117, 0.183), (0.321, 0.361, 0.445), (0.711, 0.718, 0.773), -0.24, 0.35),
    "Skin": ((0.232, 0.136, 0.192), (0.433, 0.298, 0.33), (0.763, 0.601, 0.564), -0.28, 0.28),
    "Hand": ((0.417, 0.289, 0.345), (0.584, 0.421, 0.434), (0.738, 0.566, 0.546), 0.06, 0.425),
    "Silk": ((0.114, 0.136, 0.235), (0.34, 0.359, 0.512), (0.654, 0.666, 0.805), -0.17, 0.32),
    "Thread": ((0.093, 0.122, 0.208), (0.315, 0.37, 0.545), (0.617, 0.677, 0.85), -0.21, 0.39),
}


def snow_light(sh):
    light = sh.node("Value", "Snow light")
    light.name = "Snow light"
    light.outputs[0].default_value = 0.36
    return light.outputs[0]


def face_shader(sh, base, facing):
    # Shadow shapes are projected from the actual fringe. A broad fill keeps
    # the tiny nose and the animated mouth out of the cel threshold.
    day = snow_light(sh)
    shade = sh.node("VertexColor", "Fringe cast", layer_name="Fringe shade").outputs[0]
    shadow = sh.ramp(shade, 0.33, 0.67, label="Fringe edge")
    light = sh.vector("ADD", (0.385, 0.314, 0.363), sh.times(day, (0.231, 0.189, 0.181)))
    dark = sh.vector("ADD", (0.203, 0.134, 0.184), sh.times(day, (0.118, 0.095, 0.106)))
    skin = sh.times(base, sh.tint(light, dark, shadow, "Fringe and jaw"))
    contour = sh.ramp(facing, 0.14, 0.245, 0.82, 1)
    return sh.finish(
        sh.add(sh.emit(sh.times(skin, contour)), sh.diffuse(sh.times(base, (0.055, 0.044, 0.051))))
    )


def character(kind):
    sh = Nodes("Frost · " + kind)
    geo = sh.node("NewGeometry")
    n = geo.outputs["Normal"]
    v = geo.outputs["Incoming"]
    facing = sh.vector("DOT_PRODUCT", n, v)
    base = sh.node("VertexColor", "Paint", layer_name="Portrait").outputs[0]
    if kind == "Face":
        return face_shader(sh, base, facing)
    if kind == "Eye":
        glare = sh.node("VertexColor", "Cornea", layer_name="Fire").outputs[0]
        light = sh.vector("ADD", sh.times(base, (0.673, 0.676, 0.782)), glare)
        return sh.finish(sh.emit(light))
    if kind in {"Ink", "Smile"}:
        return sh.finish(sh.emit(base, 0.77))
    dye = sh.node("VertexColor", "Dye", layer_name="Pigment").outputs[0]
    if kind in {"Silver", "Crystal", "Enamel"}:
        reflection = sh.gloss(sh.times(dye, (0.32, 0.37, 0.44)), 0.13 if kind == "Crystal" else 0.21)
        plane = sh.vector("DOT_PRODUCT", n, (-0.54, -0.679, 0.498))
        strip = sh.ramp(plane, 0.55, 0.6, 0.21, 0.83)
        glint = sh.ramp(plane, 0.938, 0.97, 0, 1.51)
        light = sh.times(base, sh.math("ADD", strip, glint))
        return sh.finish(sh.add(sh.emit(light), reflection))

    occluded, mid, lit, low, high = PALETTES[kind]
    diffuse = sh.tint(base, dye, 0.76 if kind == "Hair" else 0.55)
    key = (-0.124, -0.743, 0.657) if kind == "Hand" else (-0.54, -0.679, 0.498)
    angle = sh.vector("DOT_PRODUCT", n, key, "Key direction")
    soft = 0.035
    if kind == "Hand":
        # Carry one light plane across the palm through the wave. Let the
        # changes of direction at the knuckles show on the oblique view.
        angle = sh.math("ADD", angle, sh.math("MULTIPLY", facing, 0.245))
        soft = 0.114
    low_band = sh.ramp(angle, low - soft, low + soft, label="Shadow break")
    high_band = sh.ramp(angle, high - soft, high + soft, label="Light break")
    palette = sh.tint(sh.tint(occluded, mid, low_band), lit, high_band, "Cel colours")
    color = sh.times(diffuse, palette)
    day = snow_light(sh)
    ambient = 0.596 if kind == "Hand" else 0.476
    open_sky = sh.ramp(day, 0.09, 1.67, ambient, 0.89, "Reflected daylight")
    color = sh.times(color, open_sky)
    if kind == "Hair":
        stripe = sh.node("VertexColor", "Painted light", layer_name="Lustre").outputs[0]
        glint = sh.ramp(stripe, 0.42, 0.59)
        gleam = sh.times(sh.times(glint, high_band), (0.273, 0.258, 0.246))
        color = sh.vector("ADD", color, sh.times(gleam, open_sky))
    if kind in {"Hair", "Horn"}:
        # A world-space cutting plane lets the crown move into the shadow
        # of the awning as she looks out into the street.
        level = sh.vector("DOT_PRODUCT", geo.outputs["Position"], (0.143, 0.833, 1))
        level = sh.math("SUBTRACT", level, sh.math("MULTIPLY", day, 0.052))
        cover = sh.ramp(level, 1.346, 1.351, label="Awning shadow")
        dusk = (0.41, 0.47, 0.61) if kind == "Horn" else (0.32, 0.394, 0.527)
        color = sh.tint(color, sh.times(color, dusk), cover)
        if kind == "Horn":
            stripe = sh.ramp(angle, 0.857, 0.905, 0, 0.167)
            color = sh.vector("ADD", color, sh.times(stripe, (0.88, 0.914, 1)))
    # Restrict the warm counter-light to short sections of the silhouette.
    back = sh.vector("DOT_PRODUCT", n, (0.793, 0.422, 0.438))
    rim = sh.math("MULTIPLY", sh.ramp(back, 0.42, 0.55), sh.ramp(facing, 0.16, 0.366, 1, 0))
    if kind == "Hair":
        exposed = sh.node("VertexColor", "Outer locks", layer_name="Edge").outputs[0]
        rim = sh.times(rim, exposed)
    gain = {"Hair": 1.18, "Horn": 0.89, "Silk": 0.204, "Thread": 0.19, "Hand": 0.32, "Skin": 0.275}
    warm = sh.times(sh.times(rim, gain[kind]), (1, 0.735, 0.51))
    fill = sh.emit(sh.vector("ADD", color, warm))
    # Keep a small physical response to the blue light travelling with the ice.
    real = sh.diffuse(sh.times(diffuse, (0.062, 0.121, 0.205) if kind == "Hand" else 0.067))
    return sh.finish(sh.add(fill, real))


def fringe_shade(mesh, points):
    """Project the locks onto the head in bind space to preserve the drawing through a turn."""
    from mathutils.bvhtree import BVHTree
    from studio import vertices

    verts, faces = [], []
    for obj in bpy.data.collections["Fringe"].objects:
        if obj.type != "MESH" or obj.name.startswith(("Fine", "Glaze", "Fringe fibre")):
            continue
        start = len(verts)
        verts.extend(vertices(obj).tolist())
        faces.extend([start + v for v in face.vertices] for face in obj.data.polygons)
    locks = BVHTree.FromPolygons(verts, faces)
    x, y, z = points.T
    shade = np.zeros(len(x))
    # Subsample the cast edge, then filter over neighbours on the head before
    # the shader narrows it. This avoids the stairsteps of a binary vertex mask.
    samples = [(-0.36 + 0.05 * u, -0.365 + 0.05 * v, 1) for u in (-1, 0, 1) for v in (-1, 0, 1)]
    for i in np.flatnonzero((z > 0) & (y > 360)):
        shade[i] = sum(locks.ray_cast(points[i], ray, 186)[0] is not None for ray in samples) / len(samples)
    shade = np.maximum(shade, smooth(134, 103, z) * smooth(696, 751, y))
    edges = np.empty((len(mesh.edges), 2), "i")
    mesh.edges.foreach_get("vertices", edges.ravel())
    a, b = np.concatenate([edges, edges[:, ::-1]]).T
    count = np.bincount(a, minlength=len(x)).clip(1)
    for _ in range(4):
        shade = 0.3 * shade + 0.7 * np.bincount(a, weights=shade[b], minlength=len(x)) / count
    return np.broadcast_to(shade[:, None], points.shape)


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
        highlight = (abs(x - 1 - 0.145 * (y - 652)) / 6.94) ** 1.31 + (abs(y - 652) / 8.1) ** 1.34
        color += smooth(1.32, 0.58, highlight)[:, None] * [0.357, 0.322, 0.303]
        nose = smooth(1.26, 0.35, ((x - 0.21 * (y - 666)) / 3.34) ** 2 + ((y - 666) / 6.16) ** 2)
        chin = smooth(1.24, 0.75, (abs(x - 1) / 9.2) ** 1.6 + (abs(y - 738) / 2.91) ** 1.2)
        color *= (1 - 0.183 * nose - 0.117 * chin)[:, None]
        attr(mesh, "Fringe shade", fringe_shade(mesh, points))
        attr(mesh, "Portrait", color)
        attr(mesh, "Pigment", color)
    elif group == "Hands":
        kind = "Hand"
    elif obj.name.startswith(("Glaze", "Fine strand")) and kind == "Ink":
        attr(mesh, "Portrait", read(mesh) * (0.52 if obj.name.startswith("Glaze") else 0.556))
    elif kind == "Hair":
        lock = x - 0.28 * np.sign(x) * (y - 408) + 0.085 * z
        teeth = 0.5 + np.arcsin(np.cos(0.264 * lock + 1.19 * np.sin(0.135 * lock))) / np.pi
        level = y - 409 + 0.15 * abs(x) - 4.4 * np.sin(0.093 * lock) - 13 * (teeth - 0.5)
        width = (2.5 + 23 * teeth) * (0.61 + 0.382 * np.sin(0.102 * lock))
        shine = smooth(width + 8, width - 8, abs(level)) * smooth(0.27, 0.61, read(mesh)[:, 0])
        shine += 0.67 * bell(y, 879 + 37 * np.cos(x * 0.023), 17) * smooth(0.58, 0.897, read(mesh)[:, 0])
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
        iris = mix(core, core**1.31, 0.93 * smooth(1.04, 0.91, d))
        iris *= 1.0 - 0.21 * smooth(0.97, 1.07, d)[:, None]
        iris *= (1.0 - 0.31 * smooth(-3, -9, dy + 0.002 * dx**2))[:, None]
        fire = np.zeros_like(core)
        for xx, yy, rx, ry, g in [
            (3.4, -8.9, 3.25, 3.37, 1.66),
            (10, -7, 1.4, 1.2, 0.59),
            (-side * 31, 8.6, 2.7, 1.61, 0.67),
            (0, 23, 13, 7, 0.065),
        ]:
            q = ((dx - xx) / rx) ** 2 + ((dy - yy) / ry) ** 2
            fire += (smooth(1.36, 0.57, q) * g)[:, None] * [0.94, 0.82, 1.2]
        fire += np.maximum(0.0, bell(d, 0.65, 0.267) * smooth(-14, 11, dy))[:, None] * [0.059, 0.032, 0.139]
        attr(mesh, "Portrait", iris)
        attr(mesh, "Fire", fire)
    if kind not in materials:
        materials[kind] = character(kind)
    mesh.materials[0] = materials[kind]
    if group in {"Eyes", "Eyelids", "Face"} and obj.name != "Head":
        obj.visible_shadow = False


def silhouette(kind):
    sh = Nodes("Frost · " + kind + " lines")
    mask = sh.node("NewGeometry").outputs["Backfacing"]
    visible = sh.node("LightPath").outputs["Is Camera Ray"]
    edge = sh.math("MULTIPLY", sh.math("SUBTRACT", 1, mask), visible)
    clear = sh.node("BsdfTransparent").outputs[0]
    dyes = {
        "Silver": (0.029, 0.026, 0.058),
        "Face": (0.098, 0.037, 0.059),
        "Hand": (0.137, 0.052, 0.069),
    }
    ink = sh.emit(dyes[kind])
    return sh.finish(sh.connect(sh.node("MixShader"), {0: edge, 1: clear, 2: ink}))


def outline(obj, group, ink):
    widths = {
        "Face": 1.22,
        "Ears": 0.91,
        "Hands": 0.734,
        "Hair": 1.06,
        "Fringe": 0.98,
        "Back hair": 1.1,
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
    kind = {"Face": "Face", "Ears": "Face", "Hands": "Hand"}.get(group, "Silver")
    if kind not in ink:
        ink[kind] = silhouette(kind)
    obj.data.materials.append(ink[kind])
    line = obj.modifiers.new("Line weight", "SOLIDIFY")
    line.thickness = w * 0.00036
    line.offset = 1.0
    line.use_flip_normals = True
    line.material_offset = 1
    line.use_rim = False
    line.use_quality_normals = True
