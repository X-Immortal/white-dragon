"""Build the observatory portrait from the daylight sculpture in Blender 5.2."""

import sys
from pathlib import Path

import bpy
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(HERE), str(ROOT / "winter"), str(ROOT / "src")]

import acting
import binding
import hands
import look
import portrait
import rigging
import stance
import studio
from performance import TIMES, core
from pose import HAND_SIZE, HEAD_SIZE, TURN, add_controls, arrange
from wardrobe import tailor

import tail
from expression import lid_curves
from mesh import smooth


def lens(scene):
    studio.configure(scene, 16)
    scene.render.use_persistent_data = False
    scene.name = "Observatory"
    studio.daylight()
    cam = studio.camera(scene)
    cam.name = "Observatory · portrait"
    cam.data.type = "ORTHO"
    cam.data.ortho_scale = 1.37
    studio.frame(cam, (0.035, 0, 0.935), 4, 1.37)
    scene.render.resolution_x = 1056
    scene.render.resolution_y = 1584
    scene.view_settings.exposure = 0.72
    scene.render.filepath = "//work/observatory/portrait.png"
    scene.render.film_transparent = False
    scene.world.node_tree.nodes.get("Background").inputs[0].default_value = (0.012, 0.015, 0.058, 1)
    # Look towards the conversation from the right margin.
    tree = bpy.data.node_groups.new("Facing the conversation", "CompositorNodeTree")
    scene.compositing_node_group = tree
    scene.render.use_compositing = True
    tree.interface.new_socket(name="Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    img = tree.nodes.new("CompositorNodeRLayers")
    flip = tree.nodes.new("CompositorNodeFlip")
    flip.inputs["Flip X"].default_value = True
    out = tree.nodes.new("NodeGroupOutput")
    tree.links.new(img.outputs["Image"], flip.inputs["Image"])
    tree.links.new(flip.outputs["Image"], out.inputs[0])
    flip.location = (320, 0)
    out.location = (580, 0)


def body():
    bpy.ops.wm.open_mainfile(filepath=str(ROOT / "WhiteDragon.blend"))
    scene = bpy.context.scene
    lens(scene)
    for obj in list(scene.objects):
        if obj.type != "MESH":
            continue
        group = obj.users_collection[0].name
        if group in ("Sleeves", "Sleeve knots"):
            bpy.data.objects.remove(obj, do_unlink=True)
        elif group == "Arms":
            # Match the articulated hand just inside the bracelet.
            q = studio.vertices(obj)
            p = np.column_stack((abs(q[:, 0]), 600 - q[:, 1], q[:, 2]))
            axis = binding.HAND[:, 1]
            delta = p - binding.WRIST
            extent = delta @ axis
            p -= smooth(-22, 38, extent)[:, None] * ((delta - extent[:, None] * axis) * 0.51 + axis * 37)
            q = p * [1, -1, 1] + [0, 600, 0]
            q[:, 0] *= np.sign(studio.vertices(obj)[:, 0])
            obj.data.vertices.foreach_set(
                "co", (studio.metric(q) - np.array(obj.location)).astype("f").ravel()
            )
    portrait.coil()
    hands.prepare()
    joints = binding.bones()
    joints["Tail.5"].tip = np.array(portrait.COIL[-1][:3]) * [1, -1, 1] + [0, 600, 0]
    add_controls(joints)
    portrait.wing_pivots(joints)
    face = acting.Face(scene)
    look.PALETTES.update(
        {
            "Hair": ((0.35, 0.32, 0.53), (0.71, 0.69, 0.87), (0.99, 0.956, 1.0), -0.26, 0.34),
            "Horn": ((0.26, 0.24, 0.37), (0.54, 0.50, 0.65), (0.962, 0.954, 1.0), -0.32, 0.19),
            "Silk": ((0.32, 0.27, 0.48), (0.68, 0.61, 0.84), (0.984, 0.966, 1.0), -0.23, 0.26),
            "Skin": ((0.58, 0.37, 0.44), (0.85, 0.65, 0.72), (0.991, 0.921, 0.91), -0.26, 0.19),
            "Hand": ((0.49, 0.31, 0.38), (0.77, 0.56, 0.58), (0.994, 0.887, 0.94), -0.21, 0.24),
        }
    )
    breathe = smooth(4.55, 5.27, TIMES) * smooth(6.49, 5.84, TIMES)
    for key, values in face.mouth.items():
        face.mouth[key] = (1 - breathe) * values + breathe * (0.78 if key == "Smile" else 0)
    # The last smile continues across the cut; her eyes open before
    # the head finishes turning toward the viewer.
    for cues in (*face.eyes.values(), face.mouth):
        for name, values in cues.items():
            release = smooth(0.04, 0.33 if name == "Blink" else 0.45, TIMES)
            cues[name] = values[-1] + release * (values - values[-1])
    for eye in face.eyes.values():
        eye.update(lid_curves(eye["Blink"], eye["Smile"]))
    arm = rigging.bind(scene, joints, face)
    # The camera faces left, with the silver knot and tail on the outer side.
    from mathutils import Matrix

    opposite = Matrix.Scale(-1, 4, (1, 0, 0))
    for obj in scene.objects:
        if obj.type != "MESH":
            continue
        group = obj.users_collection[0].name
        if group in {
            "Pearl knot",
            "Tassel",
            "Tail",
            "Anklets",
            "Skirt",
            "Shoes",
            "Shoe ornaments",
            "Garter",
            "Legs",
            "Girdle pendants",
            "Sash",
            "Hem knots",
            "Silk",
            "Bodice embroidery",
            "Brooch",
            "Torso",
        }:
            obj.data.transform(opposite)
            obj.data.flip_normals()
            obj.location.x *= -1
        if group == "Wings":
            points = portrait.fit_wings(studio.vertices(obj))
            portrait.set_points(obj, points)
        if group == "Bracelets" and obj.location.x < 0:
            pivot = rigging.to_world(binding.FLIP @ binding.WRIST)
            spin = rigging.TO_Z @ TURN @ rigging.TO_Z.T
            obj.data.transform(Matrix(spin).to_4x4())
            obj.location = pivot + spin @ (np.array(obj.location) - pivot)
        if group == "Arms":
            obj.modifiers["Deform"].use_deform_preserve_volume = False
    for name in ("Hair", "Horn"):
        graph = bpy.data.materials["Frost · " + name].node_tree
        shade = next(node for node in graph.nodes if node.label == "Awning shadow")
        graph.links.remove(shade.inputs[0].links[0])
        shade.inputs[0].default_value = 0
    portrait.curls(arm)
    acting.mouth(arm, face)
    return scene, arm, joints


def proportions():
    from mathutils import Matrix

    def scale(ob, pivot, ratio):
        ob.data.transform(Matrix.Scale(ratio, 4), shape_keys=True)
        ob.location = pivot + ratio * (np.array(ob.location) - pivot)

    for group in (
        "Face",
        "Ears",
        "Eyes",
        "Eyelids",
        "Hair",
        "Fringe",
        "Back hair",
        "Underlayer",
        "Horns",
        "Parting",
        "Pearl knot",
        "Tassel",
    ):
        for ob in bpy.data.collections[group].objects:
            if ob.type == "MESH":
                scale(ob, rigging.EYE, HEAD_SIZE)
    for ob in bpy.data.collections["Hands"].objects:
        wrist = binding.WRIST.copy()
        if ob.vertex_groups.get("Wrist.R"):
            wrist = binding.FLIP @ wrist
        scale(ob, rigging.to_world(wrist), HAND_SIZE)
    for group in ("Sash", "Pearl knot"):
        clasps = bpy.data.collections[group].objects
        centers = [np.array(ob.location) for ob in clasps if ob.name.startswith("Knot ground")]
        for ob in clasps:
            if group == "Sash" and ob.data.materials[0].name != "Frost · Thread":
                continue
            center = min(centers, key=lambda c: np.linalg.norm(np.array(ob.location) - c))
            scale(ob, center, 1.13 if group == "Sash" else 1.27)
            if ob.name.startswith("Ivory weave"):
                ob.data.materials[0] = bpy.data.materials["Frost · Silk"]


def close_loop(frames):
    from mathutils import Matrix

    # Keep the authored greeting, using the quiet half-second before it
    # to settle the shoulders, wrists, hair and the trailing fabric.
    for frame, t in zip(frames, TIMES, strict=True):
        if t >= 0.55:
            break
        weight = smooth(0, 0.55, t)
        for bone, rotation in frame.items():
            start = Matrix(frames[-1][bone]).to_quaternion()
            end = Matrix(rotation).to_quaternion()
            frame[bone] = np.array(start.slerp(end, weight).to_matrix())


def build():
    bpy.context.preferences.filepaths.save_version = 0
    bpy.context.preferences.filepaths.file_preview_type = "NONE"
    tail.CURVE[:] = portrait.COIL
    scene, arm, joints = body()
    proportions()
    portrait.moonlight()
    portrait.crown()
    stance.settle(scene)
    frames = [core(i) for i in range(len(TIMES))]
    arrange(frames, joints)
    close_loop(frames)
    rigging.animate(arm, frames)
    tailor(arm)
    for side in ("L", "R"):
        arm.data.collections["Sleeves"].assign(arm.data.bones["Cuff." + side])
        arm.data.collections["Body"].unassign(arm.data.bones["Cuff." + side])
    for mesh in bpy.data.meshes:
        paint = mesh.color_attributes.get("Portrait")
        if paint:
            mesh.color_attributes.active_color = paint
    for marker, frame in [
        ("Greeting", 201),
        ("Question", 296),
        ("Moon", 329),
        ("Thinking", 413),
        ("Rest", 579),
    ]:
        scene.timeline_markers.new(marker, frame=frame)
    scene.frame_set(329)
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == "VIEW_3D":
                space = area.spaces.active
                space.camera = scene.camera
                space.shading.type = "SOLID"
                space.shading.color_type = "VERTEX"
                space.shading.show_specular_highlight = False
                space.overlay.show_overlays = False
                space.region_3d.view_perspective = "CAMERA"
                space.region_3d.view_camera_zoom = 7
    for obj in bpy.context.selected_objects:
        obj.select_set(False)
    bpy.context.view_layer.objects.active = arm
    path = ROOT / "WhiteDragon-Observatory.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(path), compress=True)


if __name__ == "__main__":
    build()
