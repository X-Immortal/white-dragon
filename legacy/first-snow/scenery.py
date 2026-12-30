"""Mesh batches for the timber stalls, the street and falling ice."""

import bpy
import numpy as np
from look import Nodes, attr
from numpy import cos, pi, sin

from export import linear
from mesh import rgb, unit, xyz


def paint(color):
    return linear(rgb(color)) if isinstance(color, str) else np.array(color)


def material(label, *, mist=0.0, shine=0.0, light=0.0, texture=0.0):
    sh = Nodes(label)
    field = sh.node("VertexColor", layer_name="Glaze").outputs[0]
    if texture:
        coord = sh.node("NewGeometry").outputs["Position"]
        noise = sh.connect(
            sh.node("TexNoise"), {"Vector": coord, "Scale": texture, "Detail": 3.7, "Roughness": 0.68}, 0
        )
        field = sh.times(field, sh.ramp(noise, 0.21, 0.76, 0.69, 1.21))
    if mist:
        depth = sh.node("CameraData").outputs["View Distance"]
        field = sh.tint(field, (0.401, 0.559, 0.811), sh.ramp(depth, 3.5, 26, 0.0, mist))
    layers = [sh.emit(field)]
    if light:
        layers.append(sh.diffuse(sh.times(field, (light, light, light))))
    if shine:
        layers.append(sh.gloss((shine, shine * 0.98, shine), 0.267))
    return sh.finish(sh.add(*layers))


def basis(direction):
    z = unit(np.array(direction))
    x = unit(np.cross([0, 0, 1] if abs(z[2]) < 0.97 else [0, 1, 0], z))
    return np.array([x, np.cross(z, x), z])


class SetPiece:
    """Combine patches which share a shader and move as a unit."""

    def __init__(self):
        self.points = []
        self.colors = []
        self.indices = []
        self.count = 0

    def grid(self, grid, color, loop=False, reverse=False):
        a = np.asarray(grid)
        c = np.broadcast_to(paint(color), a.shape)
        index = np.arange(a.size // 3, dtype="i").reshape(a.shape[:-1]) + self.count
        if loop:
            index = np.concatenate([index, index[..., :1]], axis=-1)
        faces = np.stack(
            (index[..., :-1, :-1], index[..., :-1, 1:], index[..., 1:, 1:], index[..., 1:, :-1]), -1
        )
        faces = faces.reshape(-1, 4)
        self.points.append(a.reshape(-1, 3))
        self.colors.append(c.reshape(-1, 3))
        self.indices.append(faces[:, ::-1] if reverse else faces)
        self.count += a.size // 3

    def panel(self, corners, color):
        a, b, c, d = corners
        self.grid([[a, b], [d, c]], color)

    def box(self, center, span, color, axes=None):
        p = (
            np.array(
                [
                    [-1, -1, -1],
                    [1, -1, -1],
                    [1, 1, -1],
                    [-1, 1, -1],
                    [-1, -1, 1],
                    [1, -1, 1],
                    [1, 1, 1],
                    [-1, 1, 1],
                ]
            )
            * np.array(span)
            * 0.5
        )
        if axes is not None:
            p = p @ axes
        p += center
        corners = p[
            np.array([[0, 1, 4, 5], [1, 2, 5, 6], [2, 3, 6, 7], [3, 0, 7, 4], [4, 5, 7, 6], [3, 2, 0, 1]])
        ]
        values = np.array([1.0, 1.19, 0.73, 0.64, 1.67, 0.41])[:, None, None, None]
        self.grid(corners.reshape(-1, 2, 2, 3), values * paint(color))

    def beam(self, a, b, radius, color):
        v = np.array(b) - a
        self.box(np.array(a) + v * 0.5, [2 * radius, 2 * radius, np.linalg.norm(v)], color, basis(v))

    def spindle(self, center, section, color, n=12, axes=None):
        h, r = np.array(section).T[:, :, None]
        u = np.arange(n)[None, :] * 2 * pi / n
        points = xyz(r * cos(u), r * sin(u), h)
        if axes is not None:
            points = points @ axes
        self.grid(points + center, color, loop=True)

    def rod(self, a, b, radius, color, n=8):
        length = np.linalg.norm(np.array(b) - a)
        self.spindle(a, [(0, radius), (length, radius)], color, n, basis(np.array(b) - a))

    def ellipse(self, center, size, color, n=12, rows=9):
        u = np.arange(n)[None, :] * 2 * pi / n
        v = np.linspace(-pi * 0.4999, pi * 0.4999, rows)[:, None]
        grid = xyz(cos(v) * sin(u), -cos(v) * cos(u), sin(v))
        self.grid(grid * size + center, color, loop=True)

    def build(self, collection, name, shader, smooth=True, shadow=False):
        mesh = bpy.data.meshes.new(name)
        coords = np.concatenate(self.points).astype("f")
        faces = np.concatenate(self.indices)
        mesh.vertices.add(len(coords))
        mesh.vertices.foreach_set("co", coords.ravel())
        mesh.loops.add(faces.size)
        mesh.loops.foreach_set("vertex_index", faces.ravel())
        mesh.polygons.add(len(faces))
        mesh.polygons.foreach_set("loop_start", np.arange(len(faces), dtype="i") * 4)
        mesh.polygons.foreach_set("use_smooth", np.full(len(faces), smooth, dtype=bool))
        mesh.update(calc_edges=True)
        attr(mesh, "Glaze", np.concatenate(self.colors))
        mesh.materials.append(shader)
        obj = bpy.data.objects.new(name, mesh)
        collection.objects.link(obj)
        obj.visible_shadow = shadow
        return obj
