"""Check posed cloth, hands, hair ornaments, wings and tail in the saved Blender scene."""

import sys
from functools import cached_property
from itertools import product
from pathlib import Path

import bpy
import numpy as np
from mathutils.bvhtree import BVHTree

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / folder) for folder in ("observatory", "winter", "src")]

import studio
from portrait import COIL


class Surface:
    def __init__(self, obj, graph):
        pose = obj.evaluated_get(graph)
        self.mesh = pose.data
        matrix = np.asarray(pose.matrix_world)
        self.rotation, self.location = matrix[:3, :3], matrix[:3, 3]
        bounds = np.asarray(pose.bound_box) @ self.rotation.T + self.location
        self.low, self.high = bounds.min(axis=0), bounds.max(axis=0)

    @cached_property
    def tree(self):
        vertices = np.empty((len(self.mesh.vertices), 3), "f")
        self.mesh.vertices.foreach_get("co", vertices.ravel())
        self.points = vertices @ self.rotation.T + self.location
        self.faces = np.empty((len(self.mesh.loop_triangles), 3), "i")
        self.mesh.loop_triangles.foreach_get("vertices", self.faces.ravel())
        return BVHTree.FromPolygons(self.points.tolist(), self.faces.tolist(), all_triangles=True)

    def overlaps(self, other):
        if (self.low > other.high).any() or (self.high < other.low).any():
            return []
        hits = self.tree.overlap(other.tree)
        if self is other:
            # Neighbouring faces share vertices along the seam.
            return [(i, j) for i, j in hits if set(self.faces[i]).isdisjoint(self.faces[j])]
        return hits


def check(frame, pairs, arm):
    bpy.context.scene.frame_set(frame)
    graph = bpy.context.evaluated_depsgraph_get()
    surfaces = {}
    for a, b in pairs:
        for obj in (a, b):
            if obj not in surfaces:
                surfaces[obj] = Surface(obj, graph)
        cloth = surfaces[a]
        hits = cloth.overlaps(surfaces[b])
        if not hits:
            continue
        if a.name == "Open train" and b.users_collection[0].name == "Tail":
            # The first section of the tail emerges through the back of the skirt.
            root = arm.pose.bones["Root"]
            matrix = np.asarray(arm.matrix_world @ root.matrix @ root.bone.matrix_local.inverted())
            spine = studio.metric(np.asarray(COIL[:2])[:, :3] * [-1, 1, 1])
            start, end = spine @ matrix[:3, :3].T + matrix[:3, 3]
            centers = cloth.points[cloth.faces[[i for i, _ in hits]]].mean(axis=1)
            if np.all(np.linalg.norm(centers - start, axis=1) < np.linalg.norm(end - start)):
                continue
        raise ValueError(f"Frame {frame}: {a.name} touches {b.name}")


def objects(*names):
    meshes = [obj for name in names for obj in bpy.data.collections[name].objects if obj.type == "MESH"]
    if not meshes:
        raise ValueError(f"Missing meshes in {names}")
    return meshes


def verify(scene):
    sleeves = objects("Sleeves", "Sleeve knots")
    skirt = objects("Skirt")
    hair = objects("Fringe", "Hair")
    ribbons = [o for o in objects("Pearl knot") if o.name.startswith("Ivory weave")]
    locks = [o for o in hair if o.name in {"Ripple", "Drift"}]
    pairs = [
        *((o, o) for o in sleeves if o.name.startswith(("Water sleeve", "Folded mantle", "Gathered silk"))),
        *product(sleeves, objects("Arms", "Hands", "Silk", "Torso", "Sash") + skirt),
        *product(objects("Hands"), objects("Silk", "Sash")),
        *product(objects("Tassel"), hair + objects("Ears")),
        *product(ribbons, hair),
        *product(objects("Parting"), objects("Horns")),
        *product(skirt + sleeves, objects("Tail")),
        *product(objects("Wings"), sleeves + objects("Arms", "Hands", "Tail")),
        *product(locks, sleeves + objects("Arms", "Hands", "Wings")),
    ]
    arm = next(o for o in scene.objects if o.type == "ARMATURE")
    keyframes = {scene.frame_start, scene.frame_end, *(marker.frame for marker in scene.timeline_markers)}
    frames = range(scene.frame_start, scene.frame_end + 1) if "--all" in sys.argv else sorted(keyframes)
    for frame in frames:
        check(frame, pairs, arm)
        if frame % 50 == 0:
            print(f"Checked frame {frame}", flush=True)
    print(f"Checked {len(frames)} poses")


if __name__ == "__main__":
    scene = bpy.context.scene
    start = scene.frame_current
    try:
        verify(scene)
    finally:
        scene.frame_set(start)
