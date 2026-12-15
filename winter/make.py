"""Build the self-contained Blender scene for First Snow from WhiteDragon.blend."""

import sys
from pathlib import Path

import bpy

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "winter"), str(ROOT / "src")]

import acting
import binding
import camera
import costume
import hands as hand_model
import performance
import rigging
import snow
import soundtrack
import street
import studio

WORK = ROOT / "work" / "first-snow"
PROJECT = ROOT / "WhiteDragon-Snow.blend"


def record(scene):
    wav = WORK / "first-snow.wav"
    soundtrack.write(wav)
    sound = bpy.data.sounds.load(str(wav))
    sound.pack()
    assert sound.packed_file
    sound.filepath = bpy.path.relpath(str(wav))
    # The speaker's NLA strip refers directly to the packed sound. Disable
    # distance attenuation so camera travel never changes the stereo mix.
    bpy.ops.object.speaker_add(location=(0, 0, 0))
    speaker = bpy.context.object
    speaker.name = "First snow"
    speaker.data.sound = sound
    speaker.data.attenuation = 0
    strip = speaker.animation_data.nla_tracks[0].strips[0]
    strip.name = "First snow"
    strip.frame_end = scene.frame_end + 1
    scene.use_audio = True
    scene.sync_mode = "AUDIO_SYNC"


def viewport(scene):
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type != "VIEW_3D":
                continue
            space = area.spaces.active
            space.camera = scene.camera
            space.clip_end = 100
            space.overlay.show_overlays = False
            space.region_3d.view_perspective = "CAMERA"
            space.region_3d.view_camera_zoom = 8.0
    for obj in bpy.context.selected_objects:
        obj.select_set(False)
    bpy.context.view_layer.objects.active = scene.camera


def assemble(scene):
    studio.configure(scene, 32)
    cam = studio.camera(scene)
    key = studio.daylight()
    costume.prepare(scene)
    hand_model.prepare()
    joints = binding.bones()
    face = acting.Face(scene)
    arm = rigging.bind(scene, joints, face)
    acting.mouth(arm, face)
    frames = performance.performance(joints)
    rigging.animate(arm, frames)
    eyes, hands = camera.marks(frames, joints)
    camera.animate(scene, cam, key, eyes, hands)
    col = street.street()
    street.awning(col)
    street.fruit(col)
    snow.weather(hands)
    studio.finish(scene)
    scene.render.filepath = "//work/first-snow/frames/f####"
    scene.frame_set(1)
    return arm


def main():
    bpy.ops.wm.open_mainfile(filepath=str(ROOT / "WhiteDragon.blend"))
    bpy.context.preferences.filepaths.save_version = 0
    bpy.context.preferences.filepaths.file_preview_type = "NONE"
    WORK.mkdir(parents=True, exist_ok=True)
    scene = bpy.context.scene
    arm = assemble(scene)
    record(scene)
    viewport(scene)
    print(f"{scene.frame_end} frames, {len(arm.pose.bones)} joints, {len(scene.objects)} objects")
    bpy.ops.wm.save_as_mainfile(filepath=str(PROJECT), compress=True, relative_remap=True)


if __name__ == "__main__":
    main()
