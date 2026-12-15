"""Opening prompt, credits and subtitles. All positions are in 1080p composition pixels."""

import os
from functools import lru_cache
from math import sin
from pathlib import Path

import moderngl as gl
from acting import ease, hold, pulse
from light import GOLD, IVORY, SKY
from PIL import ImageFont

FONTS = Path(os.environ.get("FILM_FONTS", "C:/Windows/Fonts"))
SONG = "NotoSerifSC-VF.ttf"
LATIN = "BASKVILL.TTF"
MONO = "consola.ttf"
CAPTION = "msyhbd.ttc"
WHITE = (1.0, 0.987, 0.96)
DARK = (0.041, 0.026, 0.114)
YELLOW = (1.0, 0.834, 0.51)
BLUE = (0.51, 0.925, 1.0)

VERT = """#version 430
uniform vec2 size,at;
uniform float angle;
out vec2 uv;
void main(){
    uv=vec2(gl_VertexID&1,gl_VertexID>>1);
    float c=cos(angle),s=sin(angle);
    vec2 p=at+mat2(c,s,-s,c)*((uv-.5)*size);
    gl_Position=vec4(p/vec2(960.,-540.)+vec2(-1.,1.),0.,1.);
}"""
FRAG = """#version 430
uniform sampler2D glyph;
uniform vec4 ink;
uniform float reveal;
uniform int mode;
uniform vec2 size;
in vec2 uv;
out vec4 color;
void main(){
    vec2 p=uv*2.-1.;
    float alpha=1.;
    vec3 c=ink.rgb;
    if(mode==0) {
        alpha=texture(glyph,uv).x*step(uv.x,reveal);
    } else if(mode==2) {
        alpha=1.-smoothstep(.05,.94,length(p));
    } else if(mode==3) {
        alpha=smoothstep(.0,.87,uv.y);
    } else if(mode==4) {
        c*=mix(vec3(.915,.933,1.),vec3(1.,.907,.71),uv.y);
        alpha=texture(glyph,uv).x;
    } else if(mode==5){
        vec2 q=abs(p)*size*.5-size*.5+12.;
        alpha=1.-smoothstep(11.,12.,length(max(q,vec2(0.))));
    }
    color=vec4(c,ink.a*alpha);
}"""


class Letters:
    def __init__(self, ctx, lines):
        self.ctx = ctx
        self.shader = ctx.program(vertex_shader=VERT, fragment_shader=FRAG)
        self.vao = ctx.vertex_array(self.shader, [])
        self.lines = lines
        self.mask = lru_cache(maxsize=360)(self._make_mask)

    @staticmethod
    @lru_cache(maxsize=42)
    def font(face, px):
        font = ImageFont.truetype(str(FONTS / face), px)
        if face == SONG:
            font.set_variation_by_axes([536])
        return font

    def _make_mask(self, text, face, px, stroke):
        font = self.font(face, px * 2)
        m = font.getmask(text, "L", stroke_width=stroke * 2)
        tex = self.ctx.texture(m.size, 1, bytes(m))
        tex.repeat_x = tex.repeat_y = False
        tex.build_mipmaps()
        tex.filter = (gl.LINEAR_MIPMAP_LINEAR, gl.LINEAR)
        return tex

    def begin(self, target):
        target.use()
        self.ctx.enable_only(gl.BLEND)
        self.ctx.blend_func = gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA

    def draw(self, x, y, w, h, c, f=1.0, kind=1, reveal=1.0, angle=0.0):
        if f <= 0 or w <= 0 or h <= 0:
            return
        sh = self.shader
        sh["at"] = float(x), float(y)
        sh["size"] = float(w), float(h)
        sh["ink"] = (*c, min(1.0, f))
        sh["mode"] = kind
        sh["reveal"] = reveal
        sh["angle"] = angle
        self.vao.render(mode=gl.TRIANGLE_STRIP, vertices=4)

    def text(
        self,
        text,
        x,
        y,
        px,
        face=CAPTION,
        c=WHITE,
        f=1,
        align=0.5,
        stroke=0,
        scale=1.0,
        reveal=1.0,
        gilt=False,
        angle=0.0,
    ):
        if f <= 0 or not text:
            return
        tex = self.mask(text, face, px, stroke)
        tex.use(0)
        w, h = tex.width * 0.5 * scale, tex.height * 0.5 * scale
        self.draw(x + (0.5 - align) * w, y, w, h, c, f, 4 if gilt else 0, reveal, angle)

    def spaced(self, text, x, y, px, face, spacing, f=1, c=WHITE, scale=1.0, gilt=False):
        for i, letter in enumerate(text):
            if letter != " ":
                self.text(
                    letter,
                    x + (i - (len(text) - 1) * 0.5) * spacing * scale,
                    y,
                    px,
                    face,
                    c,
                    f,
                    scale=scale,
                    gilt=gilt,
                )

    def caption(self, t):
        for cue in self.lines:
            if cue.start - 0.08 < t < cue.end:
                a = hold(t, cue.start - 0.08, cue.start + 0.046, cue.end - 0.146, cue.end)
                self.draw(960, 981, 1920, 267, (0.014, 0.003, 0.058), 0.55 * a, 3)
                y = 989 + (1.0 - a) * 4
                self.text(cue.words, 960, y + 2.7, 47, c=DARK, f=0.91 * a, stroke=4)
                self.text(cue.words, 960, y, 47, c=WHITE, f=a)
                break

    def prompt(self, t, lights):
        s = ease(1.67, 2.27, t)
        f = hold(t, 0.0, 0.32, 2.37, 2.92)
        x, y = 960.0, 542 + 282 * s
        w = (1.07 - 0.07 * s) * (0.93 + 0.07 * ease(0, 1.49, t))
        self.draw(x, y, 1320 * w, 442 * w, DARK, f * 0.57, 2)
        self.draw(x, y, 1047 * w, 150 * w, (0.347, 0.531, 0.784), f * 0.88, 5)
        self.draw(x, y, 1043 * w, 146 * w, (0.024, 0.04, 0.128), f * 0.978, 5)
        self.text("❯", x - 430 * w, y, 50, "seguisym.ttf", BLUE, f, scale=w)
        greeting = "拜见龙神大人"
        n = sum(t >= i for i in (0.41, 0.57, 0.76, 1.04, 1.19, 1.45))
        for i, ch in enumerate(greeting[:n]):
            self.text(ch, x + (-290 + 97 * i) * w, y, 70, SONG, WHITE, f, scale=w)
        k = x + (-309 + n * 97) * w
        light = f * (1.0 if t < 1.78 else 0.46 + 0.46 * sin(10 * t))
        self.draw(k, y, 22 * w, 69 * w, YELLOW, light)
        lights.sprites(k, y, 122 * w, 142 * w, 0, 0, GOLD * light * 0.6)
        self.spaced("FIRST LIGHT", 960, y - 204 * w, 27, LATIN, 31, f * (1 - s), WHITE)
        self.draw(661, y - 204 * w, 177, 1.6, BLUE, 0.76 * f * (1 - s))
        self.draw(1259, y - 204 * w, 177, 1.6, BLUE, 0.76 * f * (1 - s))
        lights.star((960, y + 194 * w), 25.0, IVORY * (1 - s) * f)

    def credits(self, t, lights):
        # The title is set on a slowly opening celestial arc.
        f = hold(t, 64.12, 64.91, 67.18, 67.87)
        k = 0.98 + 0.053 * ease(64, 68, t)
        self.draw(960, 553, 1960, 928, DARK, 0.69 * f, 2)
        self.spaced("第一束光", 960, 472, 158, SONG, 200, f, WHITE, k, True)
        self.spaced("FIRST LIGHT", 960, 654, 46, LATIN, 49, f, YELLOW, k)
        self.text(
            "角色原设  ZipZipPipe      ·      三维动画  Codex", 960, 869, 32, "msyh.ttc", WHITE, 0.88 * f
        )
        lights.arc((960.0, 476.0), (548 * k, 143 * k), GOLD * f * 0.71, 1.24, 2.29, 4.13, -0.164)
        lights.arc((960.0, 476.0), (548 * k, 143 * k), IVORY * f * 0.71, 1.42, -0.74, 0.89, -0.164)
        for sign in (-1, 1):
            lights.star((960 + sign * 543 * k, 476 - sign * 89 * k), 23, IVORY * f)
            lights.star((960 + sign * 315 * k, 654), 12, GOLD * f)
            self.draw(960 + sign * 406 * k, 654, 132 * k, 1.42, WHITE, 0.81 * f)

    def introduction(self, t, lights):
        f = hold(t, 8.11, 8.78, 11.38, 11.97)
        x = 354 + 22 * ease(8.0, 12.0, t)
        self.draw(x, 349, 1010, 769, DARK, 0.68 * f, 2)
        self.spaced("白龙娘", x, 351, 124, SONG, 156, f, gilt=True)
        self.spaced("CODEX", x, 493, 47, LATIN, 49, f, YELLOW)
        for sign in (-1, 1):
            self.draw(x + sign * 188, 493, 72, 1.55, WHITE, 0.86 * f)
        lights.star((x, 198), 29, IVORY * f)
        lights.arc((x, 373), (293, 174), IVORY * f * 0.534, 1.25, 3.51, 5.92)
        lights.arc((x, 373), (301, 181), SKY * f * 0.48, 1.04, 3.69, 5.71)

    def code(self, t, lights):
        if 12 <= t < 16:
            f = hold(t, 12.0, 12.38, 15.61, 16.0)
            x = 1114 + 25 * ease(12, 16, t)
            self.draw(x + 286, 398, 1337, 923, (0.018, 0.028, 0.113), 0.81 * f, 2)
            lines = [
                ("def glow(t):", YELLOW),
                ("    beat = cos(t * tau)", WHITE),
                ("    return 1 + .25 * beat", BLUE),
            ]
            for i, (s, c) in enumerate(lines):
                start = 12.08 + i * 0.61
                u = ease(start, start + 0.79, t)
                self.text(s, x, 302 + i * 93, 44, MONO, c, f, 0, reveal=u)
            self.draw(x - 36, 396, 2.5, 288, BLUE, f * 0.73)
            lights.star((x - 36, 259), 13, SKY * f)
        elif 44.53 < t < 48:
            a = hold(t, 44.53, 45.29, 47.65, 48.0)
            k = 0.78 + 0.22 * a + 0.14 * pulse(t, 45.26, 0.167)
            self.text("?!", 1452, 323, 234, "timesbi.ttf", WHITE, a, scale=k, angle=-0.11)
            self.draw(1432, 566, 621 * k, 127 * k, DARK, 0.93 * a, 5)
            self.text('iris = "gold"', 1432, 566, 61, MONO, YELLOW, a, scale=k)
            for i in (0, 1):
                f = pulse(t, 47.22 + 0.21 * i, 0.112)
                lights.star((1642 + 41 * i, 512), f * 37, IVORY * f)
        elif 48 <= t < 49.88:
            for i in range(3):
                f = hold(t, 48.08 + i * 0.24, 48.28 + i * 0.24, 49.64, 49.85)
                self.text("●", 1508 + 61 * i, 357.0, 48, "msyhbd.ttc", WHITE, f, scale=0.67 + 0.33 * f)
        elif 50 <= t < 52.87:
            f = hold(t, 50, 50.24, 52.18, 52.73)
            x = 487 - 311 * ease(52.18, 52.87, t)
            self.draw(x, 483, 728, 235, DARK, 0.91 * f, 5)
            self.text('−  iris = "gold"', x - 282, 438, 51, MONO, (1.0, 0.566, 0.571), f, 0)
            self.text(
                '+  iris = "lilac"',
                x - 282,
                529,
                51,
                MONO,
                (0.617, 1.0, 0.812),
                f,
                0,
                reveal=ease(50, 50.78, t),
            )

    def write(self, t, lights):
        if t < 3.44:
            self.prompt(t, lights)
        if 8 <= t < 12:
            self.introduction(t, lights)
        if t >= 64:
            self.credits(t, lights)
        self.code(t, lights)
