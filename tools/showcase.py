"""Light and frame the full costume for an orbiting portrait."""

import math
import sys
from pathlib import Path

import bpy

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

from cycles_render import frame_camera, select_device
from shaders import Nodes

NIGHT = (0.012, 0.015, 0.058)


def panel(name, corners, material, *, faces=((0, 1, 2, 3),)):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(corners, [], faces)
    mesh.update()
    mesh.materials.append(material)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    obj.visible_shadow = obj.visible_diffuse = obj.visible_glossy = False


def backdrop():
    sky = Nodes("Moonrise")
    point = sky.node("NewGeometry").outputs["Position"]
    distance = sky.connect(
        sky.node("VectorMath", operation="DISTANCE"), {0: point, 1: (-0.27, 1.9, 1.1)}, "Value"
    )
    height = sky.connect(sky.node("SeparateXYZ"), {0: point}, "Z")
    fade = sky.math("MULTIPLY", sky.ramp(distance, 0.22, 1.53, 1, 0), sky.ramp(height, 0.004, 0.52))
    violet = sky.tint(NIGHT, (0.029, 0.033, 0.102), fade)
    corners = [(-5, 1.9, -2), (5, 1.9, -2), (5, 1.9, 5), (-5, 1.9, 5)]
    panel("Violet sky", corners, sky.finish(sky.emit(violet)))


def dial():
    floor = Nodes("Sundial")
    point = floor.node("NewGeometry").outputs["Position"]
    split = floor.node("SeparateXYZ")
    floor.tree.links.new(point, split.inputs[0])
    radius = floor.connect(floor.node("VectorMath", operation="LENGTH"), {0: point}, "Value")
    falloff = floor.ramp(radius, 0.15, 1.02, 1, 0)
    stone = floor.tint(NIGHT, (0.069, 0.066, 0.162), falloff)
    angle = floor.math("ARCTAN2", split.outputs["Y"], split.outputs["X"])
    ticks = floor.connect(floor.node("Math", operation="COSINE"), {0: floor.math("MULTIPLY", angle, 48)})

    def band(inner, outer):
        start = floor.ramp(radius, inner - 0.003, inner)
        end = floor.ramp(radius, outer, outer + 0.003, 1, 0)
        return floor.math("MULTIPLY", start, end)

    rings = floor.math("ADD", band(0.474, 0.479), band(0.529, 0.531))
    marks = floor.math("MULTIPLY", band(0.492, 0.514), floor.ramp(ticks, 0.95, 0.99))
    silver = floor.math("MULTIPLY", floor.math("ADD", marks, rings), 0.4)
    paint = floor.tint(stone, (0.25, 0.217, 0.359), silver)
    contact = floor.connect(floor.node("AmbientOcclusion", samples=4), {"Distance": 0.2}, "AO")
    color = floor.tint((0.004, 0.003, 0.015), paint, contact)
    corners = [(-6, -7, -0.003), (6, -7, -0.003), (6, 2, -0.003), (-6, 2, -0.003)]
    panel("Dial", corners, floor.finish(floor.emit(color)))


def orbit(scene):
    camera = scene.camera
    for frame in range(scene.frame_start, scene.frame_end + 1):
        phase = (frame - scene.frame_start) / (scene.frame_end - scene.frame_start)
        turn = math.cos(math.tau * phase)
        camera.data.ortho_scale = 1.795 + 0.008 * turn
        frame_camera(camera, (0.008, 0, 0.796), 4, camera.data.ortho_scale, yaw=5.8 + 11 * turn, pitch=4.9)
        camera.keyframe_insert("location", frame=frame)
        camera.keyframe_insert("rotation_euler", frame=frame)
        camera.data.keyframe_insert("ortho_scale", frame=frame)


if __name__ == "__main__":
    scene = bpy.context.scene
    select_device(scene)
    backdrop()
    dial()
    orbit(scene)
    # Sample the fine silver threads directly to keep them stable across frames.
    scene.cycles.use_denoising = False
    scene.cycles.samples = 32
    scene.render.image_settings.compression = 14
    scene.render.resolution_x = 1080
    scene.render.resolution_y = 1620
    scene.render.filepath = bpy.path.relpath(str(TOOLS.parent / "work" / "observatory" / "frames" / "f"))
