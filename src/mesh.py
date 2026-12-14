"""Parametric surfaces in drawing coordinates. +x right, +y down, +z towards the viewer."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import IntEnum

import numpy as np
from numpy import arange, array, cos, exp, pi, sin
from numpy.typing import NDArray

Array = NDArray[np.floating]
Color = str | Array
Palette = Color | Callable[[Array, Array, Array], Array]
Knots = Sequence[Sequence[float]] | Array


class Finish(IntEnum):
    SKIN = 1
    INK = 2
    HAIR = 3
    HORN = 4
    SILK = 5
    SILVER = 6
    CRYSTAL = 7
    EYE = 8
    THREAD = 9
    ENAMEL = 10


@dataclass
class Part:
    group: str
    name: str
    finish: Finish
    vertices: Array
    quads: NDArray[np.int32]
    normals: Array
    colors: Array

    def triangles(self):
        return self.quads[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3)


def rgb(value: Color):
    if isinstance(value, str):
        return np.frombuffer(bytes.fromhex(value.lstrip("#")), np.uint8).astype(float) / 255
    return np.asarray(value)


def unit(v):
    return v / np.maximum(1e-10, np.linalg.norm(v, axis=-1, keepdims=True))


def smooth(a, b, t):
    v = np.clip((t - a) / (b - a), 0, 1)
    return v * v * (3 - 2 * v)


def bell(x, center, width):
    return exp(-np.square((x - center) / width))


def mix(a: Color, b: Color, t):
    w = np.asarray(t)[..., None]
    return rgb(a) * (1 - w) + rgb(b) * w


def spline(knots: Knots, t):
    """Catmull–Rom interpolant with linear end tangents, t in [0, 1]."""
    k = np.asarray(knots, dtype=float)
    q = np.clip(t, 0, 1) * (len(k) - 1)
    i = np.minimum(q.astype(int), len(k) - 2)
    f = np.asarray(q - i)[..., None]
    v = np.concatenate(([2 * k[0] - k[1]], k, [2 * k[-1] - k[-2]]))
    a, b, c, d = (v[i + j] for j in range(4))
    return b + 0.5 * f * ((c - a) + f * ((2 * a - 5 * b + 4 * c - d) + f * (3 * (b - c) + d - a)))


def profile(rows: Knots, y):
    """Interpolate the cross-section at a specified height without overshoot."""
    k = np.asarray(rows, dtype=float)
    x, v = k[:, 0], k[:, 1:]
    dx = np.diff(x)[:, None]
    m = np.diff(v, axis=0) / dx
    m0, m1 = m[:-1], m[1:]
    den = (2 * dx[1:] + dx[:-1]) * m1 + (dx[1:] + 2 * dx[:-1]) * m0
    tangent = np.where(m0 * m1 > 0, 3 * (dx[1:] + dx[:-1]) * m0 * m1 / np.where(den == 0, 1, den), 0)
    slope = np.vstack([m[0], tangent, m[-1]])
    q = np.clip(y, x[0], x[-1])
    i = np.clip(np.searchsorted(x, q) - 1, 0, len(x) - 2)
    f = (np.asarray(q - x[i])[..., None]) / dx[i]
    return (
        v[i]
        + f * f * (3 - 2 * f) * (v[i + 1] - v[i])
        + dx[i] * f * (1 - f) * ((1 - f) * slope[i] - f * slope[i + 1])
    )


def xyz(x, y, z):
    return np.stack(np.broadcast_arrays(x, y, z), axis=-1)


def angles(count: int):
    return arange(count)[None, :] * (2 * pi / count)


def samples(count: int):
    return np.linspace(0, 1, count)[:, None]


class Sculpture:
    def __init__(self):
        self.parts: list[Part] = []
        self.group = "Face"

    def surface(
        self,
        name: str,
        grid: Array,
        color: Color,
        finish: Finish,
        *,
        loop=False,
        reverse=False,
        closed=False,
    ):
        rows, cols = grid.shape[:2]
        idx = arange(rows * cols, dtype=np.int32).reshape(rows, cols)
        if loop:
            idx = np.column_stack([idx, idx[:, 0]])
        if closed:
            idx = np.vstack([idx, idx[0]])
        quads = np.stack([idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1]], axis=-1).reshape(-1, 4)
        if reverse:
            quads = quads[:, ::-1].copy()

        def gradient(axis, wrap):
            if wrap:
                return np.roll(grid, -1, axis) - np.roll(grid, 1, axis)
            return np.gradient(grid, axis=axis)

        normals = unit(np.cross(gradient(1, loop), gradient(0, closed))) * (-1 if reverse else 1)
        colors = np.clip(np.broadcast_to(rgb(color), grid.shape), 0, 1)
        part = Part(
            self.group,
            name,
            finish,
            grid.reshape(-1, 3).astype("f"),
            quads,
            normals.reshape(-1, 3).astype("f"),
            colors.reshape(-1, 3).astype("f"),
        )
        self.parts.append(part)
        return part

    def sphere(self, name, center, radii, color, finish=Finish.SILVER, *, n=24, m=15, basis=None):
        a = angles(n)
        v = (samples(m) - 0.5) * (pi - 0.001)
        grid = xyz(cos(v) * sin(a), sin(v), cos(v) * cos(a)) * radii
        if basis is not None:
            grid = grid @ np.asarray(basis)
        grid = grid + center
        return self.surface(name, grid, color, finish, loop=True)

    def sweep(
        self,
        name: str,
        keys: Knots,
        color: Palette,
        finish=Finish.INK,
        *,
        axis=(1, 0, 0),
        n=12,
        steps=6,
        transport=False,
        bank=0,
        closed=False,
    ):
        knots = np.asarray(keys, float)
        count = (len(knots) - 1) * steps + 1
        t = samples(count)
        curve = spline(knots, t[:, 0])
        p = curve[:, :3]
        if closed:
            p = p[:-1]
            t = t[:-1]
            curve = curve[:-1]
            tangent = unit(np.roll(p, -1, axis=0) - np.roll(p, 1, axis=0))
        else:
            tangent = unit(np.gradient(p, axis=0))
        frame = axis(t) if callable(axis) else array(axis, dtype=float)
        if transport:
            frame = np.empty_like(p)
            last = np.asarray(axis, dtype=float)
            for i, T in enumerate(tangent):
                v = last - T * np.dot(last, T)
                if np.dot(v, v) < 1e-6:
                    v = np.eye(3)[np.argmin(abs(T))]
                    v -= T * np.dot(v, T)
                last = v / np.linalg.norm(v)
                frame[i] = last
        depth = unit(np.cross(frame, tangent))
        lateral = unit(np.cross(tangent, depth))
        r = bank(t) if callable(bank) else bank
        u = lateral * cos(r) + depth * sin(r)
        v = depth * cos(r) - lateral * sin(r)
        a = angles(n)
        w = np.maximum(curve[:, 3:4], 0.025)
        d = np.maximum(curve[:, 4:5], 0.025) if curve.shape[1] >= 5 else w
        grid = (
            p[:, None, :]
            + u[:, None, :] * (w * sin(a))[..., None]
            + v[:, None, :] * (d * cos(a))[..., None]
        )
        paint = color(t, a, grid) if callable(color) else color
        return self.surface(name, grid, paint, finish, loop=True, closed=closed)

    def stroke(self, name, pts, color, finish=Finish.INK, *, n=8, steps=5, closed=False):
        return self.sweep(
            name, pts, color, finish, axis=(0, 0, 1), n=n, steps=steps, transport=True, closed=closed
        )

    def reflect(self, start: int, end: int | None = None):
        for p in self.parts[start:end]:
            flip = array([-1, 1, 1], dtype="f")
            self.parts.append(
                Part(
                    p.group,
                    p.name + " · R",
                    p.finish,
                    p.vertices * flip,
                    p.quads[:, ::-1].copy(),
                    p.normals * flip,
                    p.colors,
                )
            )
            p.name += " · L"
