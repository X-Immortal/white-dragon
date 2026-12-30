"""Import the original quad surfaces into a self-contained Blender studio scene."""

import sys
from math import cos, radians, sin
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))

from model_paths import MODEL, QUADS

XFORM = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype="f")
COLLECTIONS = {
    "Skin": ["Face", "Ears", "Torso", "Arms", "Hands", "Legs"],
    "Gaze": ["Eyes", "Eyelids"],
    "Hair": ["Hair", "Fringe", "Parting", "Underlayer", "Back hair"],
    "Adornment": ["Horns", "Pearl knot", "Tassel"],
    "Costume": ["Silk", "Brooch", "Bodice embroidery", "Skirt", "Sleeves", "Shoes"],
    "Jewellery": [
        "Sash",
        "Girdle pendants",
        "Armlets",
        "Bracelets",
        "Anklets",
        "Garter",
        "Sleeve pendants",
        "Sleeve knots",
        "Hem knots",
        "Shoe ornaments",
    ],
    "Dragon": ["Wings", "Tail"],
}


def color_material(kind, average):
    material = bpy.data.materials.new("Dragon · " + kind)
    material.diffuse_color = (*average, 1)
    nodes = material.node_tree.nodes
    link = material.node_tree.links.new
    nodes.clear()

    def node(op, x, y, label):
        n = nodes.new("ShaderNode" + op)
        n.location = x, y
        n.label = label
        return n

    color = node("VertexColor", -640, 260, "Pigment")
    color.layer_name = "Pigment"
    painted = node("VertexColor", -640, 70, "Painted light")
    painted.layer_name = "Portrait"
    layer = node("MixRGB", -390, 235, "Baked shading")
    layer.inputs[0].default_value = 1
    link(color.outputs[0], layer.inputs[1])
    link(painted.outputs[0], layer.inputs[2])
    edge = node("LayerWeight", -655, -164, "Facing")
    fade = node("MapRange", -390, -98, "Rim softness")
    fade.interpolation_type = "SMOOTHERSTEP"
    fade.inputs["From Min"].default_value = 0.64
    fade.inputs["From Max"].default_value = 0.992
    fade.inputs["To Max"].default_value = {"Skin": 0.32, "Ink": 0, "Eye": 0, "Thread": 0.5}.get(kind, 0.54)
    link(edge.outputs["Facing"], fade.inputs[0])
    mix = node("MixRGB", -120, 165, "Contour")
    mix.inputs[2].default_value = (0.025, 0.012, 0.047, 1)
    link(fade.outputs[0], mix.inputs[0])
    link(layer.outputs[0], mix.inputs[1])
    shader = node("Emission", 113, 163, "Illustration")
    link(mix.outputs[0], shader.inputs[0])
    output = node("OutputMaterial", 338, 163, "")
    link(shader.outputs[0], output.inputs[0])
    return material


def geometry(data, i, name):
    pos = data[f"p{i}"] @ XFORM
    normal = data[f"n{i}"] @ XFORM
    faces = data[f"q{i}"]
    mesh = bpy.data.meshes.new(name)
    origin = pos.mean(0, dtype=np.float64)
    mesh.vertices.add(len(pos))
    mesh.vertices.foreach_set("co", (pos - origin).astype("f").ravel())
    mesh.loops.add(faces.size)
    mesh.loops.foreach_set("vertex_index", faces.ravel())
    mesh.polygons.add(len(faces))
    mesh.polygons.foreach_set("loop_start", np.arange(len(faces), dtype="i") * 4)
    mesh.polygons.foreach_set("use_smooth", np.ones(len(faces), dtype=bool))
    mesh.update(calc_edges=True)
    if mesh.validate():
        raise ValueError(f"Invalid geometry in {name}")
    mesh.normals_split_custom_set_from_vertices(normal)
    pigment = data[f"b{i}"]
    rgba = np.column_stack([pigment, np.ones(len(pigment))]).astype("f")
    for layer, colors in [("Portrait", data[f"c{i}"]), ("Pigment", rgba)]:
        attr = mesh.color_attributes.new(name=layer, type="FLOAT_COLOR", domain="POINT")
        attr.data.foreach_set("color", colors.ravel())
    mesh.color_attributes.active_color_index = 0
    mesh.color_attributes.render_color_index = 0
    return mesh, origin, pigment.mean(0)


def scene_setup(scene, data, model):
    root = bpy.data.objects.new("White Dragon", None)
    root.empty_display_type = "PLAIN_AXES"
    root.empty_display_size = 0.04
    root["Design"] = str(data["credit"])
    root["Reference"] = str(data["source"])
    model.objects.link(root)
    groups = {}
    for parent, labels in COLLECTIONS.items():
        col = bpy.data.collections.new(parent)
        model.children.link(col)
        for group in labels:
            if group == parent:
                groups[group] = col
            else:
                sub = bpy.data.collections.new(group)
                col.children.link(sub)
                groups[group] = sub

    materials = {}
    specs = data["parts"].tolist()
    for i, (name, group, kind) in enumerate(specs):
        mesh, origin, average = geometry(data, i, name)
        obj = bpy.data.objects.new(name, mesh)
        if kind not in materials:
            materials[kind] = color_material(kind, average)
        mesh.materials.append(materials[kind])
        obj.location = origin
        obj.parent = root
        groups[group].objects.link(obj)
    print(f"Loaded {len(specs)} mesh objects")
    setup_cameras(scene, float(data["unit"]), float(data["ground"]))


def setup_cameras(scene, scale, ground):
    studio = bpy.data.collections.new("Cameras")
    scene.collection.children.link(studio)
    for name, angle, tilt, height, y, z in [
        ("Full figure", 12, 1, 4800, 2200, -648),
        ("Portrait", 22, 3, 1240, 554, 0),
        ("Face detail", 0, 1, 703, 593, 140),
        ("Front", 0, 0, 4750, 2200, 0),
        ("Profile", 90, 0, 4750, 2200, -161),
        ("Back", 180, 0, 4750, 2200, 0),
        ("Three-quarter", 42, 4, 4750, 2200, -385),
    ]:
        a, b = radians(angle), radians(tilt)
        target = Vector((0.016 if name == "Portrait" else 0, -z * scale, (ground - y) * scale))
        front = Vector((sin(a) * cos(b), -cos(a) * cos(b), sin(b)))
        cam = bpy.data.cameras.new(name)
        cam.type = "ORTHO"
        cam.ortho_scale = scale * height
        cam.clip_start = 0.01
        cam.clip_end = 10
        cam.display_size = 0.025
        view = bpy.data.objects.new(name, cam)
        studio.objects.link(view)
        view.location = target + front * 1.4
        view.rotation_euler = (-front).to_track_quat("-Z", "Y").to_euler()
        if name == "Full figure":
            scene.camera = view


def configure(scene):
    scene.name = "White Dragon"
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 12
    scene.cycles.max_bounces = 1
    scene.cycles.use_denoising = False
    scene.cycles.use_adaptive_sampling = False
    scene.view_settings.view_transform = "Standard"
    scene.render.resolution_x = 1600
    scene.render.resolution_y = 2048
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = "//renders/Blender.png"
    scene.render.film_transparent = False
    scene.world = bpy.data.worlds.new("Lilac")
    scene.world.node_tree.nodes["Background"].inputs[0].default_value = (0.079, 0.059, 0.146, 1)
    scene.unit_settings.system = "METRIC"
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type != "VIEW_3D":
                continue
            space = area.spaces.active
            space.overlay.show_overlays = False
            space.clip_start = 0.001
            space.clip_end = 20
            shading = space.shading
            shading.type = "SOLID"
            shading.light = "FLAT"
            shading.color_type = "VERTEX"
            shading.show_object_outline = True
            shading.object_outline_color = (0.075, 0.043, 0.10)
            shading.show_specular_highlight = False
            shading.background_type = "VIEWPORT"
            shading.background_color = (0.106, 0.085, 0.151)
            view = space.region_3d
            view.view_perspective = "ORTHO"
            view.view_location = Vector((0, 0.18, 0.8))
            view.view_rotation = scene.camera.rotation_euler.to_quaternion()
            view.view_distance = 1.76
    bpy.context.view_layer.update()


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.preferences.filepaths.save_version = 0
    bpy.context.preferences.filepaths.file_preview_type = "NONE"
    scene = bpy.context.scene
    model = bpy.data.collections.new("GPT · White Dragon")
    scene.collection.children.link(model)
    with np.load(QUADS, allow_pickle=False) as data:
        scene_setup(scene, data, model)
    configure(scene)
    bpy.ops.wm.save_as_mainfile(filepath=str(MODEL), compress=True)


if __name__ == "__main__":
    main()
