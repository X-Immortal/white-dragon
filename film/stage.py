"""Light the bay, separate the planes of focus and finish in wide colour buffers."""

from functools import lru_cache
from pathlib import Path

import numpy as np
from acting import ease, hold, key
from shots import heat

from rendering.graphics import rect

HERE = Path(__file__).parent


def fullscreen(ctx, source):
    prog = ctx.program(vertex_shader=rect, fragment_shader=source)
    return prog, ctx.vertex_array(prog, [])


def plane(ctx, size, fmt="f2"):
    color = ctx.texture(size, 4, dtype=fmt)
    color.repeat_x = color.repeat_y = False
    return ctx.framebuffer([color])


def draw(target, quad):
    target.use()
    quad.render(vertices=3)


BLUR = """#version 430
in vec2 uv;
out vec4 result;
uniform sampler2D source;
uniform vec2 direction;
uniform int pairs;
uniform vec2 taps[12];
uniform float center;
void main(){
    result=texture(source,uv);
    if (direction==vec2(0.)) return;
    result*=center;
    for(int i=0;i<pairs;i++){
        vec2 d=direction*taps[i].x;
        result+=(texture(source,uv+d)+texture(source,uv-d))*taps[i].y;
    }
}
"""


@lru_cache(maxsize=32)
def kernel(radius):
    # Pair adjacent texels for bilinear filtering. Widen the kernel itself at
    # higher resolutions so that a defocused star stays a single point of light.
    sigma = max(0.1, radius * 1.68)
    count = min(12, int(np.ceil(1.6 * sigma)))
    x = np.arange(1, 2 * count + 1).reshape(-1, 2)
    weights = np.exp(-0.5 * (x / sigma) ** 2)
    center = 1 / (1 + 2 * weights.sum())
    taps = np.zeros((12, 2), dtype="f")
    taps[:count, 0] = (x * weights).sum(1) / weights.sum(1)
    taps[:count, 1] = weights.sum(1) * center
    return count, center, taps


class Stage:
    def __init__(self, ctx, size, aa):
        self.ctx = ctx
        self.size = size
        self.aa = aa
        high = tuple(n * aa for n in size)
        self.sky = plane(ctx, size)
        self.intermediate = plane(ctx, size)
        self.scene = plane(ctx, high)
        self.reduced = plane(ctx, size)
        self.result = plane(ctx, size, "f1")
        self.bright = plane(ctx, (size[0] // 2, size[1] // 2))
        self.noise = ctx.texture(
            (1024, 1024), 1, np.random.default_rng(381).integers(0, 256, (1024, 1024), dtype=np.uint8)
        )
        self.background, self.back_quad = fullscreen(ctx, (HERE / "sky.frag").read_text())
        self.blur, self.blur_quad = fullscreen(ctx, BLUR)
        self.select, self.select_quad = fullscreen(
            ctx,
            """#version 430
            uniform sampler2D source;
            in vec2 uv;
            out vec4 color;
            void main(){
                vec3 c=texture(source,uv).rgb;
                color=vec4(c*smoothstep(.73,1.29,dot(c,vec3(.29,.54,.17))),1.);
            }""",
        )
        self.halo = []
        for divisor in (2, 6, 18):
            self.halo.append([plane(ctx, tuple(n // divisor for n in size)) for _ in range(2)])
        self.grade, self.grade_quad = fullscreen(ctx, (HERE / "grade.frag").read_text())
        for i, name in enumerate(("source", "sharp", "bloom", "mist")):
            self.grade[name] = i

    def soften(self, source, temp, dest, radius):
        count, center, taps = kernel(round(radius, 3))
        self.blur["pairs"] = count
        self.blur["center"] = center
        self.blur["taps"].write(taps)
        source.color_attachments[0].use(0)
        self.blur["direction"] = (1.0 / temp.width, 0.0)
        draw(temp, self.blur_quad)
        temp.color_attachments[0].use(0)
        self.blur["direction"] = (0.0, 1.0 / temp.height)
        draw(dest, self.blur_quad)

    def open(self, t):
        self.ctx.enable_only(0)
        s = self.background
        s["time"] = t
        s["sun"] = heat(t)
        s["dusk"] = (
            0.94 * ease(2.49, 1.43, t)
            + 0.42 * ease(63.84, 65, t)
            + 0.43 * hold(t, 11.8, 12.27, 15.75, 16.0)
            + 0.84 * hold(t, 23.83, 24.12, 27.86, 28.02)
            + 0.64 * hold(t, 30.55, 30.83, 31.93, 32.23)
        )
        s["space"] = min(1.0, hold(t, 23.61, 24.27, 43.86, 44.06) + 0.86 * ease(63.86, 64.51, t))
        s["comedy"] = hold(t, 43.94, 44.06, 47.81, 48.09) + 0.34 * hold(t, 47.88, 48.08, 49.87, 50.06)
        pan = key(
            t,
            (0, 0),
            (7, 0.116),
            (12, 0.547),
            (16, 0.61),
            (20, -0.46),
            (24, -0.6),
            (30, -0.32),
            (32, -0.05),
            (40, 0.45),
            (44, 0.84),
            (50, 0.83),
            (56, 0.59),
            (61, 0.33),
            (64, 0.19),
            (68, 0.09),
        )
        s["panorama"] = pan
        s["horizon"] = key(
            t,
            (0, 0.81),
            (4, 0.77),
            (8, 0.81),
            (12, 0.69),
            (16, 0.785),
            (20, 0.75),
            (24, 0.81),
            (30, 0.97),
            (40, 0.94),
            (44, 0.8),
            (53, 0.76),
            (56, 0.77),
            (61, 0.68),
            (64, 0.8),
        )
        mx = 0.178 if 16 <= t < 24 or 56 <= t < 64 or t < 8 else 0.866
        s["luminary"] = (mx - pan * 0.11, 0.209 + 0.287 * ease(55.83, 56.1, t))
        self.noise.use(0)
        draw(self.sky, self.back_quad)
        focus = key(
            t,
            (0, 1.0),
            (2.26, 2.21),
            (4, 1.19),
            (6.5, 1.94),
            (8, 0.67),
            (11, 1.27),
            (16, 0.35),
            (20, 1.8),
            (23.3, 1.27),
            (25.6, 1.69),
            (30, 0.45),
            (32, 0.24),
            (40, 0.48),
            (44, 1.24),
            (49, 2.02),
            (53, 2.11),
            (56, 0.42),
            (61, 1.57),
            (64, 0.5),
        )
        self.soften(self.sky, self.intermediate, self.scene, focus * self.size[1] / 1080)

    def resolve(self, t):
        self.ctx.enable_only(0)
        self.scene.color_attachments[0].use(0)
        self.blur["direction"] = (0.0, 0.0)
        draw(self.reduced, self.blur_quad)
        self.reduced.color_attachments[0].use(0)
        draw(self.bright, self.select_quad)
        src = self.bright
        for temp, dest in self.halo:
            self.soften(src, temp, dest, 1.13)
            src = dest
        self.reduced.color_attachments[0].use(0)
        for i, (_, tex) in enumerate(self.halo):
            tex.color_attachments[0].use(i + 1)
        self.grade["time"] = t
        self.grade["sun"] = heat(t)
        draw(self.result, self.grade_quad)
        return self.result
