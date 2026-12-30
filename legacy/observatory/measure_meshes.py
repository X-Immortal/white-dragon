"""Measure the mesh bounds and horizontal sections in an open observatory scene."""

import sys
from pathlib import Path

import bpy
import numpy as np

HERE = Path(__file__).resolve().parent
LEGACY = HERE.parent
sys.path[:0] = [
    str(HERE),
    str(LEGACY.parent),
    str(LEGACY.parent / "tools"),
    str(LEGACY / "first-snow"),
    str(LEGACY / "model"),
]

import studio
from stance import MM

from rendering.character import GROUND

GROUPS = [
    "Sash",
    "Girdle pendants",
    "Tassel",
    "Legs",
    "Shoes",
    "Skirt",
    "Silk",
    "Torso",
    "Arms",
    "Sleeves",
    "Hands",
    "Sleeve pendants",
    "Back hair",
    "Hair",
    "Fringe",
    "Anklets",
    "Garter",
    "Armlets",
]
SECTIONS = (30, 90, 165, 300, 455, 651, 800, 860, 922, 980, 1060, 1120, 1190)


def coordinates(obj):
    return (studio.vertices(obj) * [1, -1, 1] + [0, GROUND, 0]) * MM


def bounds(points):
    return [tuple(np.round(f(points, 0)).astype(int).tolist()) for f in (np.min, np.max)]


def main():
    armature = next(o for o in bpy.context.scene.objects if o.type == "ARMATURE")
    for name in GROUPS:
        group = bpy.data.collections.get(name)
        if not group:
            continue
        parts = [o for o in group.objects if o.type == "MESH"]
        if not parts:
            continue
        print(name, len(parts), bounds(np.vstack([coordinates(o) for o in parts])))
        parts.sort(key=lambda o: len(o.data.vertices), reverse=True)
        limit = 6 if name in ("Sash", "Legs", "Shoes", "Skirt", "Sleeves", "Arms", "Fringe") else 1
        for obj in parts[:limit]:
            vertices = coordinates(obj)
            print(
                obj.name,
                len(vertices),
                bounds(vertices),
                obj.parent_bone,
                [g.name for g in obj.vertex_groups][:6],
            )
            if obj == parts[0] and name in ("Legs", "Skirt", "Silk", "Torso", "Shoes"):
                for height in SECTIONS:
                    section = vertices[abs(vertices[:, 1] - height) < 13]
                    if len(section):
                        print(height, bounds(section))
    print("bones", len(armature.data.bones))


if __name__ == "__main__":
    main()
