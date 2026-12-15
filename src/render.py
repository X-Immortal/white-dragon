"""Offscreen orthographic proof renders and diffuse lighting baked on surface vertices."""

from pathlib import Path

import moderngl as gl
import numpy as np
from numpy import cos, sin, sqrt
from PIL import Image

from mesh import Finish, Sculpture, mix, smooth, unit

HERE = Path(__file__).parent


def camera(yaw, pitch):
    a, b = np.radians([yaw, pitch])
    return np.array(
        [
            [cos(a), 0, -sin(a)],
            [-sin(a) * sin(b), cos(b), -cos(a) * sin(b)],
            [sin(a) * cos(b), sin(b), cos(a) * cos(b)],
        ],
        dtype="f",
    )


def data(model: Sculpture):
    indices = []
    points = []
    count = 0
    for part in model.parts:
        points.append(
            np.column_stack(
                (part.vertices, part.normals, part.colors, np.full(len(part.vertices), part.finish))
            )
        )
        indices.append(part.triangles() + count)
        count += len(part.vertices)
    packed = np.concatenate(points).astype("f")
    # Translate to a Y-up coordinate system centred at eye level.
    packed[:, 1] = 600 - packed[:, 1]
    packed[:, 4] *= -1
    triangles = np.concatenate(indices)[:, ::-1].astype("i")
    return packed, triangles


def shade_vertices(mesh, ambient):
    n = mesh[:, 3:6]
    c = mesh[:, 6:9].copy()
    style = mesh[:, 9]
    occlusion, key = ambient.T
    facing = n @ unit(np.array([-0.46, 0.65, 0.69]))
    zenith = n[:, 1]
    up = smooth(-0.64, 0.72, zenith)
    soft = smooth(-0.35, 0.87, facing)
    lit = 0.45 * soft + 0.55 * key
    shade = 1 - 0.48 * up - 0.52 * lit
    deep = 1 - smooth(-0.3, 0.05, facing)
    # A warm softbox gives the white silk broad, clean lights. Leave the painted
    # creases visible in both light and shade, with cooler colour at the seams.
    silk = style == Finish.SILK
    horn = style == Finish.HORN
    bounce = smooth(-0.28, 0.88, n @ unit(np.array([0.50, 0.51, -0.77])))
    studio = np.maximum(lit, 0.54 * bounce)
    penumbra = smooth(0.52, 0.27, studio)
    contact = smooth(0.05, 0.64, occlusion)
    shadow = 0.050 * shade + 0.12 * penumbra + 0.08 * deep + 0.32 * occlusion + 0.09 * contact
    white = mix(c, "8368ac", np.minimum(0.83, shadow))
    white += (0.013 * smooth(0.49, 0.78, studio) * (1 - contact))[:, None]
    c[horn] = white[horn]
    c[silk] = mix(white[silk], c[silk], 0.30)
    hair = style == Finish.HAIR
    # Fill the far side of the waves without flattening the shadow below each turn.
    light = np.maximum(lit, 0.81 * bounce)
    hair_shade = 0.048 * (1 - up) + 0.057 * (1 - light)
    hair_shade += 0.072 * smooth(0.42, 0.19, light) + 0.32 * occlusion
    shimmer = 0.022 * smooth(0.47, 0.87, light) * smooth(0.47, 0.04, occlusion)
    c[hair] = mix(c[hair], "8b73b0", hair_shade[hair]) + shimmer[hair, None]
    # Warm contact under the fringe, sleeves and collar.
    skin = style == Finish.SKIN
    cast = smooth(0.18, 0.02, key) * smooth(0.06, 0.51, facing)
    skin_shadow = 0.072 * shade + 0.068 * deep + 0.29 * occlusion + 0.034 * cast
    c[skin] = mix(c[skin], "bc6f82", skin_shadow[skin])
    metal = (style == Finish.SILVER) | (style == Finish.CRYSTAL) | (style == Finish.ENAMEL)
    gleam = np.clip(0.25 + facing * 0.58 + 0.16 * up - 0.38 * occlusion, 0, 1)
    reflective = mix(c * 0.56, c * 1.2, gleam)
    band = smooth(-0.4, -0.16, zenith) * (1 - smooth(-0.16, 0.06, zenith))
    reflective += 0.25 * band[:, None]
    reflective += 0.19 * smooth(0.34, 0.48, zenith)[:, None] * (1 - smooth(0.48, 0.6, zenith))[:, None]
    c[metal] = reflective[metal]
    return np.clip(c, 0, 1)


vert = """
#version 430
in vec3 point;
in vec3 normal;
in vec3 pigment;
in float finish;
uniform mat3 rotation;
uniform vec3 pivot;
uniform vec2 size;
out vec3 norm;
out vec3 base;
flat out float style;
out float depth;
void main(){
    vec3 p=rotation*(point-pivot);
    gl_Position=vec4(p.xy/size,-p.z/5000.,1.);
    norm=normal;
    base=pigment;
    style=finish;
    depth=p.z;
}
"""
frag = (
    """
#version 430
in vec3 norm;
in vec3 base;
flat in float style;
in float depth;
uniform vec3 view;
uniform float metalLight;
layout(location=0) out vec4 col;
layout(location=1) out vec4 geo;
"""
    + (HERE / "shade.glsl").read_text()
    + """
void main(){
    vec3 n=normalize(norm);
    col=vec4(shade(base,n,view,style,metalLight),1.);
    geo=vec4(n,depth);
}
"""
)
rect = """
#version 430
out vec2 uv;
void main(){
    uv=vec2((gl_VertexID<<1)&2,gl_VertexID&2);
    gl_Position=vec4(uv*2.-1.,0.,1.);
}
"""
post = (
    """
#version 430
in vec2 uv;
out vec4 color;
"""
    + (HERE / "edges.glsl").read_text()
    + """
void main(){
    color=drawInk(uv);
}
"""
)


class Renderer:
    def __init__(self, model: Sculpture, passes: int = 0):
        self.ctx = ctx = gl.create_standalone_context(require=430)
        self.packed, self.indices = data(model)
        points = self.packed
        self.index = ctx.buffer(self.indices)
        ambient = (
            self.ambient(passes)
            if passes
            else np.column_stack(
                [np.zeros(len(points)), smooth(-0.35, 0.9, points[:, 3:6] @ np.array([-0.4, 0.7, 0.65]))]
            )
        )
        self.packed[:, 6:9] = shade_vertices(points, ambient)
        self.vbo = ctx.buffer(self.packed)
        self.prog = ctx.program(vertex_shader=vert, fragment_shader=frag)
        self.scene = ctx.vertex_array(
            self.prog, [(self.vbo, "3f 3f 3f 1f", "point", "normal", "pigment", "finish")], self.index
        )
        self.effects = ctx.program(vertex_shader=rect, fragment_shader=post)
        self.quad = ctx.vertex_array(self.effects, [])

    def ambient(self, passes):
        """Cosine-weighted skylight and a broad softbox, integrated in object space."""
        ctx = self.ctx
        mesh = self.packed
        # Centre the entire figure in the depth atlas for every light direction.
        vertices = mesh[:, :3]
        position = vertices - (vertices.min(axis=0) + vertices.max(axis=0)) * 0.5
        radius = float(np.linalg.norm(position, axis=1).max() + 8)
        p = ctx.program(
            vertex_shader="""
            #version 430
            in vec3 pt;
            uniform mat3 basis;
            uniform float radius;
            void main(){
                gl_Position=vec4((basis*pt)*vec3(1.,1.,-1.)/radius,1.);
            }""",
            fragment_shader="#version 430\n void main(){}",
        )
        texture = ctx.depth_texture((4096, 4096))
        texture.compare_func = ""
        fb = ctx.framebuffer(depth_attachment=texture)
        vbo = ctx.buffer(position)
        vao = ctx.vertex_array(p, [(vbo, "3f", "pt")], self.index)
        rays = ctx.compute_shader("""
            #version 430
            layout(local_size_x=128) in;
            struct Vertex {vec4 p; vec4 n;};
            layout(std430,binding=1) readonly buffer Source{Vertex inputVerts[];};
            layout(std430,binding=2) buffer Output{vec4 light[];};
            uniform mat3 basis;
            uniform sampler2D depthMap;
            uniform bool direct;
            uniform float radius;
            void main(){
                int i=int(gl_GlobalInvocationID.x);
                if(i>=inputVerts.length())return;
                vec3 n=(basis*inputVerts[i].n.xyz);
                if(n.z<0.)return;
                vec3 q=basis*inputVerts[i].p.xyz+n*1.3;
                vec2 uv=q.xy/(2.*radius)+.5;
                float z=radius*(1.-2.*textureLod(depthMap,uv,0.).x);
                float d=z-q.z;
                float shadow=smoothstep(.65,2.,d);
                if (direct)light[i].zw+=vec2((1.-shadow)*n.z,1.);
                else light[i].xy+=vec2(shadow*(1.-smoothstep(6.,175.,d)),1.)*n.z;
            }""")
        vec = np.zeros((len(mesh), 8), "f")
        vec[:, :3] = position
        p["radius"] = rays["radius"] = radius
        vec[:, 4:7] = mesh[:, 3:6]
        params = ctx.buffer(vec)
        output = ctx.buffer(np.zeros((len(mesh), 4), "f"))
        params.bind_to_storage_buffer(1)
        output.bind_to_storage_buffer(2)
        fb.use()
        ctx.enable_only(gl.DEPTH_TEST)
        direct = max(6, passes // 4)
        for i in range(passes + direct):
            if i < passes:
                basis = camera(i * 137.507764, np.degrees(np.arcsin(2 * (i + 0.5) / passes - 1)))
            else:
                r = 16 * sqrt((i - passes + 0.5) / direct)
                basis = camera(-31 + r * cos(2.4 * i), 40 + r * sin(2.4 * i))
            fb.clear(depth=1.0)
            p["basis"].write(basis.T.copy())
            vao.render()
            texture.use(0)
            rays["depthMap"] = 0
            rays["basis"].write(basis.T.copy())
            rays["direct"] = i >= passes
            rays.run((len(mesh) + 127) // 128, 1, 1)
            ctx.memory_barrier()
        total = np.frombuffer(output.read(), dtype="f").reshape(-1, 4)
        for resource in [vao, fb, texture, params, output, rays, p, vbo]:
            resource.release()
        return total[:, ::2] / np.maximum(0.01, total[:, 1::2])

    def image(
        self,
        yaw=0,
        pitch=0,
        center=(0, 595, 95),
        height=700,
        pixels=(900, 900),
        aa=2,
        ink=1.5,
        transparent=False,
    ):
        ctx = self.ctx
        w, h = resolution = tuple(v * aa for v in pixels)
        color = ctx.texture(resolution, 4, dtype="f1")
        normal = ctx.texture(resolution, 4, dtype="f4")
        depth = ctx.depth_renderbuffer(resolution)
        f = ctx.framebuffer([color, normal], depth)
        for t in [color, normal]:
            t.filter = (gl.NEAREST, gl.NEAREST)
            t.repeat_x = t.repeat_y = False
        f.use()
        ctx.enable_only(gl.DEPTH_TEST)
        f.clear(0, 0, 0, -6000)
        m = camera(yaw, pitch)
        self.prog["rotation"].write(m.T.copy())
        self.prog["pivot"] = (center[0], 600 - center[1], center[2])
        self.prog["size"] = (height / 2 * w / h, height / 2)
        self.prog["view"] = tuple(m[2])
        self.prog["metalLight"] = 1.0
        self.scene.render()
        final = ctx.simple_framebuffer(resolution, components=4)
        final.use()
        ctx.disable(gl.DEPTH_TEST)
        color.use(0)
        normal.use(1)
        self.effects["source"] = 0
        self.effects["geometry"] = 1
        self.effects["texel"] = (1 / w, 1 / h)
        self.effects["scale"] = height / h
        self.effects["widthPx"] = ink * h / height
        self.quad.render(vertices=3)
        img = Image.frombytes("RGBA", resolution, final.read(components=4)).transpose(
            Image.Transpose.FLIP_TOP_BOTTOM
        )
        img = img.resize(pixels, Image.Resampling.LANCZOS)
        if not transparent:
            bg = Image.new("RGB", pixels, "#e4dfed")
            bg.paste(img, mask=img.getchannel("A"))
            img = bg
        for resource in [f, color, normal, depth, final]:
            resource.release()
        return img
