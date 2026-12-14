"""Parametric surfaces in drawing coordinates. +x right, +y down, +z towards the viewer."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import IntEnum

import numpy as np
from numpy import arange, array, cos, exp, pi, sin
from numpy.typing import NDArray

GROUND = 4408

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

    def close_seam(self, rows: NDArray[np.integer], width: int) -> None:
        """Weld coincident edges only where the surface forms a complete ring."""
        first = rows * width
        last = first + width - 1
        self.normals[first] = unit(self.normals[first] + self.normals[last])
        remap = np.arange(len(self.vertices))
        remap[last] = first
        keep, indices = np.unique(remap[self.quads], return_inverse=True)
        self.quads = indices.reshape(-1, 4).astype(np.int32)
        self.vertices = self.vertices[keep]
        self.normals = self.normals[keep]
        self.colors = self.colors[keep]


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
        # A batch of disjoint patches can share one mesh and one material.
        idx = arange(grid.size // 3, dtype=np.int32).reshape(grid.shape[:-1])
        if loop:
            idx = np.concatenate([idx, idx[..., :1]], axis=-1)
        if closed:
            idx = np.concatenate([idx, idx[..., :1, :]], axis=-2)
        quads = np.stack(
            [idx[..., :-1, :-1], idx[..., :-1, 1:], idx[..., 1:, 1:], idx[..., 1:, :-1]], axis=-1
        ).reshape(-1, 4)
        if reverse:
            quads = quads[:, ::-1].copy()

        def gradient(axis, wrap):
            if wrap:
                return np.roll(grid, -1, axis) - np.roll(grid, 1, axis)
            return np.gradient(grid, axis=axis)

        normals = unit(np.cross(gradient(-2, loop), gradient(-3, closed))) * (-1 if reverse else 1)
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

    def subdivide(
        self,
        name: str,
        vertices: Knots,
        faces: NDArray[np.integer],
        color: Color | Callable[[Array], Array],
        finish: Finish,
        levels: int = 2,
    ) -> None:
        """Catmull–Clark refinement of an all-quad cage, with open boundary edges."""
        v = np.asarray(vertices, float)
        f = np.asarray(faces, np.int32)
        for _ in range(levels):
            centers = v[f].mean(axis=1)
            pairs = np.stack([f, np.roll(f, -1, axis=1)], axis=-1).reshape(-1, 2)
            edges, edge_ids, nfaces = np.unique(
                np.sort(pairs, axis=1), axis=0, return_inverse=True, return_counts=True
            )
            edge_ids = edge_ids.reshape(f.shape)
            midpoints = v[edges].mean(axis=1)
            interior = nfaces == 2
            edge_points = midpoints.copy() * 2
            np.add.at(edge_points, edge_ids, centers[:, None, :])
            edge_points[interior] /= 4
            edge_points[~interior] = midpoints[~interior]
            neighbors = np.zeros_like(v)
            np.add.at(neighbors, f, centers[:, None, :])
            np.add.at(neighbors, edges, 2 * midpoints[:, None, :])
            n = np.bincount(edges.ravel(), minlength=len(v))[:, None].clip(1)
            refined = (neighbors / n + (n - 3) * v) / n
            boundary = edges[~interior]
            rim = np.unique(boundary)
            refined[rim] = 0.75 * v[rim]
            np.add.at(refined, boundary, 0.125 * v[boundary[:, ::-1]])
            center_ids = np.arange(len(f))[:, None] + len(v) + len(edges)
            edge_ids += len(v)
            v = np.vstack([refined, edge_points, centers])
            f = np.stack(
                [f, edge_ids, np.broadcast_to(center_ids, f.shape), np.roll(edge_ids, 1, axis=1)], axis=-1
            ).reshape(-1, 4)

        q = v[f]
        normal = np.cross(q[:, 2] - q[:, 0], q[:, 3] - q[:, 1])
        normals = np.zeros_like(v)
        np.add.at(normals, f, normal[:, None, :])
        colors = color(v) if callable(color) else np.broadcast_to(rgb(color), v.shape)
        self.parts.append(
            Part(
                self.group,
                name,
                finish,
                v.astype("f"),
                f.astype("i"),
                unit(normals).astype("f"),
                np.clip(colors, 0, 1).astype("f"),
            )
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
