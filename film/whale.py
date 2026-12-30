"""A humpback formed from a stroke of light. The head leads the swimming wave."""

import moderngl as gl
import numpy as np
from acting import ease, key, rotation
from stage import HERE

from rendering.geometry import profile
from rendering.graphics import rect

# From nose to peduncle: dorsal contour, ventral contour and half beam.
BODY = [
    (0.0, 0.028, 0.018, 0.001),
    (0.007, 0.041, -0.001, 0.033),
    (0.025, 0.055, -0.026, 0.063),
    (0.06, 0.066, -0.053, 0.09),
    (0.108, 0.074, -0.074, 0.102),
    (0.153, 0.081, -0.092, 0.106),
    (0.204, 0.092, -0.108, 0.111),
    (0.277, 0.113, -0.12, 0.118),
    (0.345, 0.117, -0.121, 0.116),
    (0.43, 0.114, -0.11, 0.101),
    (0.56, 0.098, -0.083, 0.084),
    (0.66, 0.081, -0.06, 0.066),
    (0.749, 0.055, -0.039, 0.046),
    (0.821, 0.038, -0.028, 0.032),
    (0.912, 0.027, -0.016, 0.023),
    (0.972, 0.02, -0.012, 0.022),
    (1.004, 0.009, -0.006, 0.016),
    (1.021, 0.002, 0.001, 0.002),
]


def surfaces():
    all_vertices = []
    faces = []
    count = 0

    def loft(x, y, z, k):
        nonlocal count
        x, y, z = np.broadcast_arrays(x, y, z)
        a, b = x.shape
        v = np.column_stack((x.ravel(), y.ravel(), z.ravel(), np.full(a * b, k)))
        i = (np.arange(a - 1)[:, None] * b + np.arange(b - 1)).ravel() + count
        faces.append(np.column_stack([i, i + 1, i + b + 1, i, i + b + 1, i + b]))
        all_vertices.append(v)
        count += len(v)

    a = np.linspace(0, 2 * np.pi, 153)[None, :]
    v = np.linspace(0, 1, 202)[:, None]
    c, s = np.cos(a), np.sin(a)
    u = 1.021 * v
    hi, lo, beam = np.moveaxis(profile(BODY, u), -1, 0)
    mid = 0.5 * (hi + lo)
    loft(u, mid + 0.5 * (hi - lo) * c, beam * s, 0.0)
    for side in (-1, 1):
        # Long scalloped pectorals sweep back at their tips.
        x, y, z, width = np.moveaxis(
            profile(
                [
                    (0, 0.257, -0.021, 0.066, 0.021),
                    (0.08, 0.263, -0.039, 0.106, 0.033),
                    (0.145, 0.268, -0.052, 0.134, 0.044),
                    (0.25, 0.298, -0.083, 0.151, 0.048),
                    (0.42, 0.345, -0.138, 0.175, 0.043),
                    (0.68, 0.427, -0.188, 0.214, 0.033),
                    (0.87, 0.499, -0.207, 0.232, 0.022),
                    (0.97, 0.535, -0.222, 0.234, 0.009),
                    (1, 0.54, -0.225, 0.235, 0.0003),
                ],
                v,
            ),
            -1,
            0,
        )
        w = width * (1 + 0.028 * np.sin(v * 75.0))
        loft(
            x + w * s * 0.86,
            y + w * s * 0.54 + c * w * 0.19,
            side * (z + w * c * 0.37 - 1.3 * w * s * s * np.exp(-(((v - 0.118) / 0.095) ** 2))),
            1.0,
        )
        # Elliptical leading edge, concave trailing edge and the split at the centre.
        front, back, h, depth = np.moveaxis(
            profile(
                [
                    (0, 0.894, 1.016, 0.002, 0.014),
                    (0.08, 0.889, 1.048, 0.004, 0.016),
                    (0.24, 0.886, 1.047, 0.003, 0.018),
                    (0.53, 0.901, 1.026, -0.002, 0.013),
                    (0.75, 0.925, 1.034, -0.003, 0.009),
                    (0.93, 0.99, 1.057, -0.01, 0.005),
                    (1, 1.061, 1.064, -0.014, 0.0004),
                ],
                v,
            ),
            -1,
            0,
        )
        x = (front + back) * 0.5 + s * (back - front) * 0.5
        loft(x, h + depth * c - 0.3 * (x - 0.971), side * v * 0.188, 2.0)
    # Dorsal fin, hooked aft.
    x, y, w = np.moveaxis(
        profile(
            [
                (0, 0.66, 0.065, 0.079),
                (0.26, 0.665, 0.083, 0.052),
                (0.62, 0.684, 0.109, 0.021),
                (0.89, 0.703, 0.122, 0.009),
                (1, 0.717, 0.125, 0.0004),
            ],
            v,
        ),
        -1,
        0,
    )
    loft(x + w * s, y, c * w * 0.26, 3.0)
    return np.concatenate(all_vertices).astype("f"), np.concatenate(faces).astype("u4")


def journey(t):
    if t >= 64:
        u = ease(63.85, 68.4, t)
        return (
            np.array([1117 - 233 * u, 240 - 38 * u]),
            515 - 122 * u,
            rotation(22 + 13 * u, -23 + 35 * u, -7 + 11 * u),
        )
    u = ease(31.8, 36.3, t)
    v = ease(35.9, 37.99, t)
    if t >= 37.84:
        a = ease(37.45, 40.79, t)
        return (
            np.array([915 - 826 * a, 392 - 141 * a]),
            1180 + 803 * a,
            rotation(18 - 61 * a, 24 - 55 * a, -6 - 7 * a),
        )
    return (
        np.array([944 + 74 * u - 201 * v, 518 - 38 * u - 41 * v]),
        1310 + 102 * u + 166 * v,
        rotation(16 + 9 * u - 25 * v, -9 + 19 * u + 17 * v, -6 + 4 * u - 5 * v),
    )


class Whale:
    def __init__(self, ctx, size):
        self.ctx = ctx
        v, i = surfaces()
        self.prog = ctx.program(
            vertex_shader=(HERE / "whale.vert").read_text(),
            fragment_shader=(HERE / "whale.frag").read_text(),
        )
        self.body = ctx.vertex_array(self.prog, [(ctx.buffer(v), "3f 1f", "rest", "part")], ctx.buffer(i))
        self.tex = ctx.texture(size, 4, dtype="f2")
        self.fb = ctx.framebuffer([self.tex], ctx.depth_renderbuffer(size))
        overlay = ctx.program(
            vertex_shader=rect,
            fragment_shader="""#version 430
            in vec2 uv;
            uniform sampler2D source;
            out vec4 color;
            void main(){color=texture(source,uv);}
            """,
        )
        self.quad = ctx.vertex_array(overlay, [])

    def draw(self, dest, t):
        anchor, scale, mat = journey(t)
        self.fb.use()
        self.fb.clear()
        self.ctx.enable_only(gl.DEPTH_TEST)
        s = self.prog
        s["time"] = t
        s["orientation"].write(mat.T.astype("f", order="C"))
        s["anchor"] = tuple(anchor)
        s["lengthPx"] = scale
        s["progress"] = key(t, (31.84, -0.025), (33.3, 0.395), (35.76, 1.21))
        s["form"] = ease(34.49, 36.11, t)
        s["fade"] = ease(32, 32.3, t) * (0.78 if t >= 64 else 1.0)
        self.body.render()
        dest.use()
        self.tex.use(0)
        self.ctx.enable_only(gl.BLEND)
        self.ctx.blend_func = gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA
        self.quad.render(vertices=3)
