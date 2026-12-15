"""Instanced strokes of light, in screen pixels. Paths are sampled in 3D before projection."""

from math import cos, pi, sin, tau

import moderngl as gl
import numpy as np
from acting import ease, hold, pulse
from shots import MID

GOLD = np.array([1.0, 0.604, 0.223])
IVORY = np.array([1.0, 0.902, 0.635])
SKY = np.array([0.262, 0.734, 1.0])
LILAC = np.array([0.667, 0.431, 1.0])


class Lights:
    def __init__(self, ctx):
        self.ctx = ctx
        self.p = ctx.program(
            vertex_shader="""#version 430
            in vec2 center, size;
            in float angle,kind;
            in vec3 radiance;
            out vec2 q;
            flat out float mode;
            flat out vec3 tint;
            void main(){
                q=vec2(gl_VertexID&1, gl_VertexID>>1)*2.-1.;
                float c=cos(angle),s=sin(angle);
                vec2 p=center+mat2(c,s,-s,c)*(q*size);
                gl_Position=vec4(p/vec2(960.,-540.)+vec2(-1.,1.),0.,1.);
                tint=radiance;
                mode=kind;
            }""",
            fragment_shader="""#version 430
            in vec2 q;
            flat in float mode;
            flat in vec3 tint;
            out vec4 col;
            void main(){
                float a;
                if(mode==0.) a=exp(-6.*dot(q,q));
                else if(mode==1.) a=1.-smoothstep(.88,1.02,sqrt(abs(q.x))+sqrt(abs(q.y)));
                else if(mode==2.) a=1.-smoothstep(.36,1.,abs(q.y));
                else if(mode==3.) a=1.-smoothstep(.73,1.,length(q));
                else a=1.-smoothstep(.905,1.,pow(abs(q.x),6.)+pow(abs(q.y),6.));
                col=vec4(tint*a,0.);
            }""",
        )
        self.instances = ctx.buffer(reserve=9 * 4 * 20000, dynamic=True)
        self.quad = ctx.vertex_array(
            self.p, [(self.instances, "2f 2f 1f 1f 3f /i", "center", "size", "angle", "kind", "radiance")]
        )
        self.data = []
        rng = np.random.default_rng(71230)
        self.floaters = rng.random((286, 6)).T
        self.rays = rng.random((771, 5)).T
        self.sparks = rng.random((153, 5)).T

    def sprites(self, x, y, rx, ry, angle, kind, c):
        self.data.append(
            np.column_stack(
                [a.ravel() for a in np.broadcast_arrays(x, y, rx, ry, angle, kind, *np.asarray(c).T)]
            )
        )

    def dot(self, p, r, color):
        self.sprites(*p, r, r, 0, 3, color)

    def star(self, p, r, c=IVORY, a=0.0):
        self.sprites(*p, r * 0.78, r * 1.21, a, 1, c * 1.83)
        self.sprites(*p, r * 2.78, r * 2.78, a, 0, c * 0.43)

    def segments(self, start, end, width, c):
        d = end - start
        half = 0.5 * np.linalg.norm(d, axis=1)
        xy = 0.5 * (start + end)
        self.sprites(*xy.T, half + 0.019, width, np.arctan2(d[:, 1], d[:, 0]), 2, c)

    def path(self, points, width, c):
        self.segments(points[:-1], points[1:], width, c)

    def arc(self, xy, scale, shade, width=1.3, a=0.0, b=tau, angle=0.0):
        phase = np.linspace(a, b, max(13, int(91 * abs(a - b))))
        pts = np.column_stack([np.cos(phase), np.sin(phase)]) * scale
        matrix = np.array([[cos(angle), sin(angle)], [-sin(angle), cos(angle)]])
        self.path(pts @ matrix + xy, width, shade)

    def dust(self, t, front):
        x, y, z, phase, speed, drift = self.floaters[:, ::5] if front else self.floaters
        a = phase * tau + t * 0.6
        f = (y + t * (0.022 + speed * 0.081)) % 1
        px = 1920 * x + np.cos(a) * 72 + 46 * np.sin(a + drift * 7)
        py = 1130 - 1270 * f + 32 * np.sin(a * 2.14)
        v = (0.36 + 0.59 * np.cos(a * 3.17) ** 2) * np.sin(f * pi) ** 2
        color = SKY[None, :] + drift[:, None] * (IVORY - SKY)
        power = v[:, None] * color
        if front:
            r = 8 + z**3 * 49
            self.sprites(px, py, r, r, 0, 0, power * 0.221)
            self.sprites(px, py, r * 0.32, r * 0.32, 0, 3, power * 0.079)
        else:
            r = 0.45 + z**5 * 2.96
            self.sprites(px, py, r, r, 0, 3, power)
            self.sprites(px, py, 6 * r, 6 * r, 0, 0, power * 0.29)
            self.sprites(px, py, 2 * r, 3 * r, a, 1, power * 0.7)

    def cursor(self, t, xy):
        x, y = xy
        heart = pulse((t + 0.035) % 1.0, 0.23, 0.077) + 0.6 * pulse((t + 0.035) % 1.0, 0.46, 0.067)
        k = hold(t, 21.31, 21.87, 30.04, 30.62)
        power = ease(21.33, 21.77, t)
        shine = 1 + 0.51 * heart * hold(t, 24, 24.28, 27.75, 28.0)
        span = 1.0 + 0.44 * hold(t, 23.97, 24.11, 27.89, 28.05)
        r = (20 + 23 * k) * shine * span + 16.0 * hold(t, 30.21, 30.63, 31.98, 32.25)
        if t > 53:
            f = hold(t, 53.61, 53.82, 53.91, 54.63)
            self.star(xy, 61 * f, IVORY * f, t * 2)
            return
        self.sprites(x, y, r * 5, r * 5, 0, 0, GOLD * power * 0.154)
        self.sprites(x, y, r * 2.7, r * 2.7, 0, 0, GOLD * power * 0.261)
        self.sprites(x, y, r * 5, r * 0.16, 0, 0, IVORY * power * 0.34)
        alive = ease(25.82, 26.39, t)
        tilt = (1.0 - ease(21.4, 22.48, t)) * pi * 1.94 + 0.04 * sin(t * 3)
        self.sprites(x, y, r * 0.328, r * 0.894, tilt, 4, IVORY * power * 1.63 * (1.0 - alive))
        self.sprites(
            x,
            y,
            r * (0.07 + alive) * 0.83,
            r * (0.07 + alive) * 1.56,
            0.21 * sin(t * 5),
            1,
            IVORY * 2.14 * power,
        )
        if 21.69 < t < 30.66:
            phase, z, _, speed, shade = self.sparks
            q = (t * (0.32 + 0.32 * speed) + phase) % 1
            theta = t * 2.9 + z * tau
            d = (r * 0.29 + r * 2.64 * q) * (0.48 + 0.92 * shade)
            v = np.sin(q * pi) ** 2 * 0.93 * power
            self.sprites(
                x + np.cos(theta) * d,
                y + np.sin(theta) * 0.65 * d - q * r * 1.63,
                1.0 + shade * 3.0,
                1.0 + shade * 4.0,
                theta,
                1,
                v[:, None] * IVORY * 1.42,
            )
        if 24 <= t < 28:
            a = hold(t, 24.0, 24.34, 27.41, 28.0)
            for delay in (0.24, 0.49):
                f = (t - delay) % 1.0
                r = 69 + 428 * f
                self.arc(xy, r, (GOLD if delay < 0.3 else SKY) * (1.0 - f) * a * 0.74, 2.8 - f)
            u = np.linspace(0, 1, 800)
            phase = (u * 3.68 - t * 1.01) % 1.0
            osc = 124 * np.exp(-(((phase - 0.33) / 0.028) ** 2)) - 59 * np.exp(
                -(((phase - 0.36) / 0.037) ** 2)
            )
            osc += 26 * np.exp(-(((phase - 0.236) / 0.043) ** 2)) + 21 * np.exp(
                -(((phase - 0.54) / 0.062) ** 2)
            )
            pts = np.array([u * 1920, y - osc * a + 5 * np.sin(18 * u + t * 3)]).T
            fade = ease(24, 24.24, t) * ease(28.0, 27.81, t)
            radiance = fade * np.clip((abs(pts[1:, 0] - x) - 26) / 62.0, 0.09, 1.0)[:, None]
            self.path(pts, 2.1, IVORY * 0.76 * radiance)
            self.path(pts, 9.0, GOLD * 0.155 * radiance)

    def starflight(self, t):
        z, theta, size, k, rate = self.rays
        f = (z + (t - 30.66) * (0.33 + 0.57 * rate)) % 1
        a = tau * theta + 1.33 * (t - 30.66)
        r = 52 + 1558 * f**3.0
        center = MID + [69 * sin(t * 3), 114 * cos(t * 3.14)]
        u = np.column_stack([np.cos(a), np.sin(a)])
        start = center + u * (r * (1.0 - 0.28 * f))[:, None]
        end = center + u * r[:, None]
        radiance = (SKY + k[:, None] * (IVORY - SKY)) * (size * f * 2.34)[:, None]
        self.segments(start, end, 1.1 + 2.3 * size * f, radiance)
        self.segments(start, end, 5 + 6 * f, radiance * 0.19)
        for i in range(6):
            phase = (t * 0.714 + i / 6) % 1.0
            radius = 55 + phase**3 * 1290
            self.arc(
                center,
                radius * (1 + sin(i) * 0.067),
                LILAC * phase,
                0.7 + phase * 2,
                -i + t * 3,
                3.96 - i + t * 3,
            )

    def burst(self, t, origin, scale, tint):
        if not -0.64 < t < 2.6:
            return
        p = np.array(origin)
        if t < 0:
            a = t / 0.64
            pt = p + np.array([-scale * 0.18 * a, 615 * a * a])
            self.star(pt, 9.0, tint)
            self.sprites(*pt, 1.35, 144 * abs(a), 0.0, 0, tint * 1.2)
            return
        angle, radius, speed, height, drift = self.sparks
        theta = angle * tau
        direction = np.array([np.cos(theta), np.sin(theta)]).T
        unit = scale * direction * (0.763 + 0.27 * radius)[:, None]

        def trails(u):
            return (
                p
                + unit * (1 - np.exp(-u * (2.21 + speed)))[:, None]
                + np.array([drift * 23 * u * u, 71 * u * u + height * 13 * u]).T
            )

        xy = trails(t)
        tail = trails(max(0.0, t - 0.164))
        a = (1.0 - ease(0.52, 2.36, t)) * (0.61 + 0.56 * np.cos(drift * 511 + t * 13) ** 2)
        color = a[:, None] * (tint + 0.41 * radius[:, None])
        self.segments(xy, tail, 1.14 + speed, color * 0.88)
        self.sprites(*xy.T, 3.2, 3.2, theta, 3, color)
        self.sprites(*xy.T, 16.0, 16.0, theta, 0, color * 0.44)
        self.sprites(*p, scale, scale, 0, 0, tint * pulse(t, 0, 0.133) * 1.44)
        self.sprites(origin[0], 935, scale * 0.46, 184, 0, 0, tint * pulse(t, 0.34, 0.54) * 0.31)

    def flush(self, dest):
        if self.data:
            batch = np.vstack(self.data).astype("f")
            self.data.clear()
            self.instances.write(batch)
            dest.use()
            self.ctx.enable_only(gl.BLEND)
            self.ctx.blend_func = gl.ONE, gl.ONE
            self.quad.render(mode=gl.TRIANGLE_STRIP, vertices=4, instances=len(batch))
