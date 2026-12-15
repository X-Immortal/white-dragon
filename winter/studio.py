"""Camera and daylight for a winter morning, measured in metres."""

import math
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

from export import UNIT
from mesh import GROUND

ROOT = Path(__file__).resolve().parents[1]
BASIS = np.array([[1, 0, 0], [0, 0, -1], [0, -1, 0]], dtype="f")
ORIGIN = np.array([0, 0, GROUND * UNIT], dtype="f")


def metric(points):
    return np.asarray(points) @ BASIS * UNIT + ORIGIN


def vertices(obj):
    co = np.empty((len(obj.data.vertices), 3), "f")
    obj.data.vertices.foreach_get("co", co.ravel())
    return (co + np.asarray(obj.location) - ORIGIN) @ BASIS.T / UNIT


def configure(scene, samples):
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "OPTIX"
    prefs.refresh_devices()
    gpu = any(d.type == "OPTIX" for d in prefs.devices)
    if gpu:
        for d in prefs.devices:
            d.use = d.type == "OPTIX"
    scene.cycles.device = "GPU" if gpu else "CPU"
    scene.cycles.samples = samples
    scene.cycles.max_bounces = 1
    scene.cycles.diffuse_bounces = 0
    scene.cycles.glossy_bounces = 1
    scene.cycles.use_denoising = False
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.sample_clamp_indirect = 5
    scene.render.use_persistent_data = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"
    scene.render.resolution_x = 1920
    scene.render.resolution_y = 1080
    scene.render.resolution_percentage = 100
    scene.render.fps = 30
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.exposure = 0
    scene.render.film_transparent = False
    world = scene.world.node_tree.nodes.get("Background")
    world.inputs[0].default_value = (0.047, 0.065, 0.122, 1)
    world.inputs[1].default_value = 0.79
    scene.frame_start = 1
    scene.frame_end = 300
    scene.name = "Snowfall"


def collection(name):
    c = bpy.data.collections.new(name)
    bpy.context.scene.collection.children.link(c)
    return c


def sun(col, name, direction, color, energy, angle):
    light = bpy.data.lights.new(name, "SUN")
    light.angle = math.radians(angle)
    light.energy = energy
    light.color = color
    source = bpy.data.objects.new(name, light)
    col.objects.link(source)
    source.rotation_euler = Vector(direction).to_track_quat("Z", "Y").to_euler()
    source.location = Vector(direction) * 3
    return light


def daylight():
    lights = collection("Daylight")
    key = sun(lights, "Snow bounce", (-0.23, -0.97, 0.226), (1, 0.884, 0.82), 2.26, 1.27)
    sun(lights, "Morning sun", (0.64, 0.83, 0.28), (1, 0.787, 0.533), 15.8, 1.7)
    return key


def camera(scene):
    cam = bpy.data.cameras.new("Winter lens")
    ob = bpy.data.objects.new(cam.name, cam)
    scene.collection.objects.link(ob)
    cam.clip_start = 0.025
    cam.clip_end = 100.0
    cam.dof.aperture_blades = 8
    cam.display_size = 0.065
    scene.camera = ob
    return ob


def frame(cam, target, distance, width, yaw=0, pitch=0, shift=0, roll=0, stop=0):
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
