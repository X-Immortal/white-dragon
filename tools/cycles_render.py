"""Camera framing and Cycles rendering for Blender scenes."""

import math

import bpy
from mathutils import Vector


def frame_camera(cam, target, distance, width, yaw=0, pitch=0, shift=0, roll=0, stop=0):
    a, b = math.radians(yaw), math.radians(pitch)
    v = Vector((math.sin(a) * math.cos(b), -math.cos(a) * math.cos(b), math.sin(b)))
    cam.location = Vector(target) + v * distance
    r = (-v).to_track_quat("-Z", "Y")
    cam.rotation_euler = r.to_euler()
    cam.rotation_euler.rotate_axis("Z", math.radians(roll))
    cam.data.lens = cam.data.sensor_width * distance / width
    cam.data.shift_x = shift
    cam.data.dof.use_dof = bool(stop)
    if stop:
        cam.data.dof.aperture_fstop = stop
        cam.data.dof.focus_distance = distance


def select_device(scene):
    prefs = bpy.context.preferences.addons["cycles"].preferences
    backends = {entry[0] for entry in prefs.get_device_types(bpy.context)}
    devices = []
    if "OPTIX" in backends:
        prefs.compute_device_type = "OPTIX"
        devices = prefs.get_devices_for_type("OPTIX")
    for d in devices:
        d.use = d.type == "OPTIX"
    gpu = any(d.use for d in devices)
    scene.cycles.device = "GPU" if gpu else "CPU"
    scene.cycles.denoising_use_gpu = gpu
    scene.render.compositor_device = "GPU" if gpu else "CPU"


if __name__ == "__main__":
    scene = bpy.context.scene
    select_device(scene)
    print(f"Cycles {scene.cycles.device}, {scene.cycles.samples} samples per pixel", flush=True)
    bpy.ops.render.render(animation=True)
