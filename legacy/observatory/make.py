"""Rebuild the self-contained Observatory scene from the original quad model."""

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

import acting
import balance
import binding
import hands
import head
import look
import portrait
import rigging
import stance
import starlight
import studio
from attention import expression
from cycles_render import frame_camera
from performance import TIMES, core
from pose import HAND_SIZE, HEAD_SIZE, TURN, add_controls, arrange
from wardrobe import fit_fastener, tailor

import tail
from mesh import smooth
from model_paths import MODEL, OBSERVATORY


def lens(scene):
    studio.configure(scene, 16)
    scene.render.use_persistent_data = False
    scene.name = "Observatory"
    studio.daylight()
    cam = studio.camera(scene)
    cam.name = "Observatory · portrait"
    cam.data.type = "ORTHO"
    # Leave room on both sides for the swinging hems in the resting pose.
    cam.data.ortho_scale = 1.78
    frame_camera(cam, (0.016, 0, 0.8), 4, cam.data.ortho_scale)
    scene.render.resolution_x = 1056
    scene.render.resolution_y = 1584
    scene.view_settings.exposure = 0.72
    scene.render.filepath = "//observatory/portrait.png"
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
    bpy.ops.wm.open_mainfile(filepath=str(MODEL))
    scene = bpy.context.scene
    lens(scene)
    for obj in list(scene.objects):
        if obj.type != "MESH":
            continue
        group = obj.users_collection[0].name
        if group in ("Armlets", "Sleeves", "Sleeve knots"):
            bpy.data.objects.remove(obj, do_unlink=True)
        elif group == "Sleeve pendants" and obj.name.startswith("Armlet fastener"):
            fit_fastener(obj)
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
            # Set the throat behind the jaw, returning to the collar at full width.
            throat = smooth(794, 721, q[:, 1])
            q[:, 0] *= 1 - 0.092 * throat
            q[:, 2] -= (9 + 24 * smooth(-55, 83, q[:, 2])) * throat
            obj.data.vertices.foreach_set(
                "co", (studio.metric(q) - np.array(obj.location)).astype("f").ravel()
            )
    head.comb()
    head.iris()
    portrait.coil()
    hands.prepare()
    joints = binding.bones()
    joints["Tail.5"].tip = np.array(portrait.COIL[-1][:3]) * [1, -1, 1] + [0, 600, 0]
    add_controls(joints)
    portrait.wing_pivots(joints)
    face = acting.Face(scene)
    look.PALETTES.update(
        {
            "Hair": ((0.395, 0.35, 0.57), (0.79, 0.75, 0.93), (1.076, 1.032, 1.08), -0.31, 0.26),
            "Horn": ((0.26, 0.24, 0.37), (0.54, 0.50, 0.65), (0.962, 0.954, 1.0), -0.32, 0.19),
            "Silk": ((0.32, 0.27, 0.48), (0.68, 0.61, 0.84), (0.984, 0.966, 1.0), -0.23, 0.26),
            "Skin": ((0.58, 0.37, 0.44), (0.85, 0.65, 0.72), (0.991, 0.921, 0.91), -0.26, 0.19),
            "Hand": ((0.49, 0.31, 0.38), (0.77, 0.56, 0.58), (0.994, 0.887, 0.94), -0.21, 0.24),
        }
    )
    expression(face)
    arm = rigging.bind(scene, joints, face, weights=portrait.skin_weights)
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
    head.fit_face(face.eyes[1]["Smile"])
    head.mouth(arm, face)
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
                if group in {"Fringe", "Back hair", "Underlayer"}:
                    portrait.drape(ob)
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
            if group == "Pearl knot":
                turn = Matrix.Rotation(np.deg2rad(8), 4, "Z")
                ob.data.transform(turn)
                ob.location = center + np.asarray(turn.to_3x3()) @ (np.array(ob.location) - center)
            scale(ob, center, 1.13 if group == "Sash" else 1.015)
            if ob.name.startswith("Ivory weave"):
                ob.data.materials[0] = bpy.data.materials["Frost · Silk"]


def close_loop(frames):
    from mathutils import Matrix

    # Settle the strands and silk across the cut as both arms come to rest.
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
    portrait.hairpin()
    stance.settle(scene)
    frames = [core(i) for i in range(len(TIMES))]
    arrange(frames, joints)
    close_loop(frames)
    rigging.animate(arm, frames)
    tailor(arm)
    balance.build(scene, arm)
    starlight.light(frames, joints)
    for bone in arm.data.bones:
        if bone.name in {"Nape", "Curl"} or bone.name.startswith(
            ("LockTip.", "Wisp.", "SideWave.", "WaveTip.", "Mantle.")
        ):
            arm.data.collections["Hair and jewellery"].assign(bone)
            arm.data.collections["Body"].unassign(bone)
    for name in ("Cuff.L", "Cuff.R", "Fold.L", "Gather.L", "Pleat.L"):
        arm.data.collections["Sleeves"].assign(arm.data.bones[name])
        arm.data.collections["Body"].unassign(arm.data.bones[name])
    for mesh in bpy.data.meshes:
        paint = mesh.color_attributes.get("Portrait")
        if paint:
            mesh.color_attributes.active_color = paint
    for marker, frame in [
        ("At ease", 82),
        ("Consider", 201),
        ("Unfurl", 277),
        ("Guiding star", 329),
        ("Exhale", 481),
        ("Settle", 579),
    ]:
        scene.timeline_markers.new(marker, frame=frame)
    scene.frame_set(82)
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
    bpy.ops.wm.save_as_mainfile(filepath=str(OBSERVATORY), compress=True)


if __name__ == "__main__":
    build()
