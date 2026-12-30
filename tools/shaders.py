"""Build and lay out Blender shader node trees."""

import bpy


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
