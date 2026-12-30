"""Make an editable Blender performance from the standing observatory rig."""

import sys
from math import cos, pi, sin
from pathlib import Path

import bpy
import numpy as np
from mathutils import Quaternion

HERE = Path(__file__).resolve().parent
LEGACY = HERE.parent
sys.path[:0] = [
    str(HERE),
    str(LEGACY.parent),
    str(LEGACY.parent / "tools"),
    str(LEGACY / "first-snow"),
    str(LEGACY / "model"),
]

import look
import rigging
import showcase
from cycles_render import frame_camera, select_device
from footwork import FPS, FRAME_COUNT, bump, motion
from movement import between, curve, ease

from expression import lid_curves
from mesh import smooth
from model_paths import OBSERVATORY, REBUILD

TIMES = np.arange(FRAME_COUNT) / FPS
FRAMES = np.arange(1, FRAME_COUNT + 1)


def expression(scene):
    blink = 0.026 + 0.021 * (np.cos(2.6 * TIMES) + 1) * 0.5
    for center, a, b in (
        (7, 2.2, 3.1),
        (51, 2.4, 3.2),
        (91, 2.2, 2.6),
        (159, 2.2, 3.6),
    ):
        blink += np.array([bump(t * FPS, center, a if t * FPS < center else b) for t in TIMES])
    # Hold the smile through the little nod and reopen on the return.
    blink += np.array([between(f, 116, 120, 124, 130) for f in range(FRAME_COUNT)])
    blink = np.minimum(1, blink)
    blink[blink > 0.94] = 1.0
    # Frame, cheek, brow, horizontal and vertical gaze, smile, lip opening.
    cheek, brow, x, y, smile, part = np.array(
        [
            curve(
                f,
                (0, 0.21, 0.07, -0.27, -0.1, 0.35, 0.0),
                (3, 0.21, 0.08, -0.21, -0.11, 0.32, 0),
                (5, 0.04, 0.56, 0.61, 0.33, 0.08, 0.18),
                (10, 0.04, 0.84, 0.6, 0.33, 0.06, 0.55),
                (15, 0.03, 0.64, 0.57, 0.27, 0.08, 0.43),
                (22, 0.08, 0.4, 0.45, 0.32, 0.12, 0.17),
                (33, 0.14, 0.31, 0.5, 0.37, 0.19, 0.11),
                (39, 0.18, 0.32, 0.44, 0.33, 0.27, 0.05),
                (45, 0.22, 0.25, 0.32, 0.29, 0.31, 0.02),
                (48, 0.2, 0.27, 0.24, 0.34, 0.29, 0.06),
                (53, 0.12, 0.37, 0.04, 0.9, 0.23, 0.29),
                (61, 0.1, 0.44, -0.13, 0.86, 0.21, 0.21),
                (70, 0.06, 0.4, -0.12, 0.57, 0.13, 0.15),
                (75, 0.08, 0.31, -0.18, 0.57, 0.12, 0.08),
                (78, 0.09, 0.25, 0.27, 0.54, 0.17, 0.06),
                (84, 0.1, 0.27, 0.29, 0.5, 0.23, 0.04),
                (86, 0.1, 0.26, 0.07, 0.52, 0.23, 0.04),
                (89, 0.1, 0.23, -0.24, 0.52, 0.24, 0.03),
                (93, 0.07, 0.43, 0.48, -0.15, 0.31, 0.30),
                (97, 0.15, 0.54, 0.44, -0.22, 0.4, 0.42),
                (107, 0.29, 0.48, 0.28, -0.29, 0.6, 0.14),
                (113, 0.37, 0.33, 0.26, -0.2, 0.72, 0.08),
                (119, 0.85, 0.49, 0.21, -0.21, 0.97, 0.18),
                (123, 0.94, 0.46, 0.24, -0.2, 1, 0.35),
                (128, 0.47, 0.38, 0.18, -0.12, 0.8, 0.15),
                (134, 0.34, 0.34, 0.18, -0.06, 0.75, 0.07),
                (144, 0.32, 0.31, 0.22, 0.05, 0.7, 0.11),
                (151, 0.33, 0.21, 0.07, 0.11, 0.64, 0.07),
                (157, 0.3, 0.2, -0.05, 0.02, 0.58, 0.02),
                (163, 0.27, 0.19, -0.25, 0.09, 0.54, 0.01),
                (180, 0.25, 0.14, 0.0, 0.13, 0.49, 0),
                (192, 0.24, 0.13, 0.08, 0.13, 0.46, 0),
            )
            for f in range(FRAME_COUNT)
        ]
    ).T
    free = smooth(0.39, 0.04, blink)
    shapes = dict(
        Blink=blink,
        Smile=cheek,
        Cheek=cheek,
        Lift=brow,
        Jaw=part * 0.16,
        LookLeft=x.clip(0, 1) * free,
        LookRight=(-x).clip(0, 1) * free,
        LookUp=(-y).clip(0, 1) * free,
        LookDown=y.clip(0, 1) * free,
        **lid_curves(blink, cheek),
    )
    # The open smile has its own lip contour. Blend the overlap into it.
    smile = smile.clip(0, 1)
    part = part.clip(0, 1)
    laugh = smile * part
    mouth = {
        "Smile": smile - laugh,
        "Part": part - laugh,
        "Breathe": np.zeros(FRAME_COUNT),
        "Purse": np.zeros(FRAME_COUNT),
        "Laugh": laugh,
    }
    for o in scene.objects:
        if o.type != "MESH" or not o.data.shape_keys:
            continue
        shape = o.data.shape_keys
        if shape.animation_data:
            shape.animation_data.action = None
        speech = "Part" in shape.key_blocks
        for name, b in shape.key_blocks.items():
            if name == "Basis" or name.startswith("Profile"):
                continue
            v = (mouth if speech else shapes).get(name)
            if v is not None:
                rigging.keys(shape, b.path_from_id("value"), v, FRAMES, "Expression")
        if shape.animation_data and shape.animation_data.action:
            shape.animation_data.action.name = "Footwork · " + o.name


def scenery():
    showcase.dial()
    sky = look.Nodes("Violet evening")
    position = sky.node("NewGeometry").outputs["Position"]
    z = sky.connect(sky.node("SeparateXYZ"), {0: position}, "Z")
    blue = sky.tint(showcase.NIGHT, (0.055, 0.060, 0.171), sky.ramp(z, 0.0, 0.67))
    blue = sky.tint(blue, (0.008, 0.010, 0.041), sky.ramp(z, 0.31, 1.67))
    v = []
    faces = []
    for angle in np.linspace(-0.94, 2.25, 145):
        n = len(v)
        v.extend([(-2.0 * sin(angle), 2 * cos(angle) - 0.1, h) for h in (-1.1, 3)])
        if n:
            faces.append((n - 2, n - 1, n + 1, n))
    showcase.panel("Afterglow", v, sky.finish(sky.emit(blue)), faces=faces)
    rnd = np.random.default_rng(75)
    for layer, (size, tint, count) in enumerate(
        [
            (0.0014, (0.14, 0.13, 0.31), 1010),
            (0.0022, (0.35, 0.30, 0.49), 369),
            (0.006, (0.61, 0.5, 0.58), 41),
        ]
    ):
        v = []
        faces = []
        for _ in range(count):
            a = rnd.uniform(-0.58, 1.97)
            h = rnd.uniform(0.04, 1.83)
            p = np.array([-1.76 * sin(a), 1.76 * cos(a) - 0.1, h])
            mag = size * rnd.uniform(0.50, 1.5)
            n = len(v)
            for i in range(8):
                b = i * pi * 0.25
                scale = mag * (0.33 if i % 2 and layer == 2 else 1)
                v.append(
                    tuple(
                        p
                        + scale
                        * np.array(
                            (
                                cos(a) * cos(b),
                                sin(a) * cos(b),
                                sin(b) * (1.46 if layer == 2 else 1),
                            )
                        )
                    )
                )
            faces.append(tuple(range(n, n + 8)))
        m = look.Nodes("Starlight " + str(layer))
        showcase.panel("Star field " + str(layer), v, m.finish(m.emit(tint)), faces=faces)


def camera(scene, f):
    # Hold the whole figure in the frame until the second foot has landed.
    close = ease(f, 52, 98) * ease(f, 167, 126)
    pivot = ease(f, 46, 110)
    yaw = 53.5 - 19.5 * pivot - 3 * ease(f, 126, 181)
    pitch = 5.4 - 0.82 * close
    scale = 1.90 - 0.95 * close - 0.07 * ease(f, 142, 174)
    x = 0.071 + 0.037 * ease(f, 37, 72) + 0.105 * close
    y = -0.162 - 0.207 * ease(f, 43, 88) - 0.185 * close
    z = 0.811 + 0.319 * close + 0.038 * bump(f, 126, 35) + 0.058 * bump(f, 139, 18)
    scene.camera.data.ortho_scale = float(scale)
    frame_camera(scene.camera, (x, y, z), 4.0, scale, yaw=yaw, pitch=pitch)


def key_body(scene, arm):
    poses = motion(scene, arm)
    arm.animation_data_clear()
    for name, bone in arm.pose.bones.items():
        values = np.array([q[name] for q, _ in poses])
        # Adjacent quaternion samples must follow the short arc.
        signs = np.where((values[1:] * values[:-1]).sum(axis=1) < 0, -1, 1)
        values[1:] *= np.cumprod(signs)[:, None]
        if bone.rotation_mode == "XYZ":
            # ToeRoll is a single hinge about local X.
            angles = [Quaternion(v).to_euler("XYZ").x for v in values]
            rigging.keys(arm, bone.path_from_id("rotation_euler"), angles, FRAMES, name)
        else:
            bone.rotation_quaternion = Quaternion(values[0])
            if np.max(np.ptp(values, axis=0)) > 1.0e-6:
                for index, track in enumerate(values.T):
                    rigging.keys(
                        arm,
                        bone.path_from_id("rotation_quaternion"),
                        track,
                        FRAMES,
                        name,
                        index,
                    )
        if name in poses[0][1]:
            location = np.array([p[name] for _, p in poses])
            for index, track in enumerate(location.T):
                rigging.keys(arm, bone.path_from_id("location"), track, FRAMES, name, index)
    arm.animation_data.action.name = "Footwork · Step and lean"


def build(scene):
    arm = next(o for o in scene.objects if o.type == "ARMATURE")
    key_body(scene, arm)
    scene.frame_start = 1
    scene.frame_end = FRAME_COUNT
    scene.render.fps = FPS
    scene.render.fps_base = 1
    scene.render.use_compositing = False
    bpy.data.collections["Starlight"].hide_render = True
    bpy.data.collections["Starlight"].hide_viewport = True
    scene.timeline_markers.clear()
    for frm, beat in [
        (1, "Quiet"),
        (9, "Notice"),
        (21, "Push off"),
        (34, "Land right"),
        (50, "Land left"),
        (61, "Gather"),
        (78, "Read"),
        (105, "Question"),
        (121, "Smile"),
        (150, "Recover"),
        (177, "Settle"),
    ]:
        scene.timeline_markers.new(beat, frame=frm)

    for frame in range(FRAME_COUNT):
        camera(scene, frame)
        scene.camera.keyframe_insert("location", frame=frame + 1)
        scene.camera.keyframe_insert("rotation_euler", frame=frame + 1)
        scene.camera.data.keyframe_insert("ortho_scale", frame=frame + 1)
    expression(scene)
    scenery()
    scene.cycles.use_denoising = False
    scene.render.use_persistent_data = True
    scene.render.resolution_x = 960
    scene.render.resolution_y = 1280
    scene.cycles.samples = 26
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.compression = 12
    scene.render.filepath = "//observatory/approach/f"
    scene.frame_set(105)
    scene.name = "White Dragon · Footwork"


if __name__ == "__main__":
    bpy.ops.wm.open_mainfile(filepath=str(OBSERVATORY))
    bpy.context.preferences.filepaths.save_version = 0
    bpy.context.preferences.filepaths.file_preview_type = "NONE"
    scene = bpy.context.scene
    select_device(scene)
    build(scene)
    bpy.ops.wm.save_as_mainfile(filepath=str(REBUILD / "WhiteDragon-Approach.blend"), compress=True)
