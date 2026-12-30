"""Check the saved Blender project, static glTF and animated glTF."""

import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils.bvhtree import BVHTree

sys.path.insert(0, str(Path(__file__).resolve().parent))

from model_paths import IDLE_GLB, MODEL, STATIC_GLB


def measure(quad):
    result = {}
    for obj in bpy.context.scene.objects:
        if obj.type != "MESH":
            continue
        mesh = obj.data
        count = len(mesh.vertices)
        assert len(mesh.loops) == len(mesh.polygons) * (4 if quad else 3), obj.name
        pos = np.empty((count, 3), "f")
        mesh.vertices.foreach_get("co", pos.ravel())
        matrix = np.asarray(obj.matrix_world)
        pos = pos @ matrix[:3, :3].T + matrix[:3, 3]
        assert np.isfinite(pos).all(), obj.name
        assert np.isfinite(matrix).all() and np.linalg.det(matrix[:3, :3]) > 0, obj.name
        assert len(mesh.materials) > 0 and len(mesh.color_attributes) > 0, obj.name
        # The importer converts COLOR_0 to 8-bit sRGB. Compare each painted point in that space.
        attr = mesh.color_attributes["Portrait"] if quad else mesh.color_attributes[0]
        rgba = np.empty((len(attr.data), 4), "f")
        attr.data.foreach_get("color_srgb", rgba.ravel())
        assert np.isfinite(rgba).all() and np.allclose(rgba[:, 3], 1), obj.name
        if attr.domain == "POINT":
            colors = rgba
        else:
            indices = np.empty(len(mesh.loops), "i")
            mesh.loops.foreach_get("vertex_index", indices)
            colors = np.zeros((count, 4), "f")
            colors[indices] = rgba
        result[obj.name] = (
            count,
            len(mesh.polygons) * (2 if quad else 1),
            pos,
            colors,
        )
    return result


def check_eyelids(painted):
    """Test visible eye geometry on the imported mesh, including intermediate poses."""

    def clearance(obj, head, skin):
        transform = head.matrix_world.inverted() @ obj.matrix_world
        for vertex in obj.data.vertices:
            point = transform @ vertex.co
            hit, normal, _, _ = skin.find_nearest(point)
            yield (point - hit).dot(normal)

    scene = bpy.context.scene
    for frame in (0, 49, 53, 57, 178, 186, 197, 355):
        scene.frame_set(frame)
        graph = bpy.context.evaluated_depsgraph_get()
        head = painted["Head"].evaluated_get(graph)
        skin = BVHTree.FromObject(head, graph)
        for side in "LR":
            lash = painted[f"Upper lash · {side}"].evaluated_get(graph)
            eye = painted[f"Iris and sclera · {side}"].evaluated_get(graph)
            assert min(clearance(lash, head, skin)) > 0, (frame, side, "lash inside skin")
            iris = list(clearance(eye, head, skin))
            if frame == 0:
                assert min(iris) > 0, (frame, side, "open eye")
            elif frame in (53, 186, 355):
                assert max(iris) < 0, (frame, side, "exposed eye")
            else:
                assert min(iris) < 0 < max(iris), (frame, side, "partial blink")


def check_animation(expected):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.fps = 60
    bpy.ops.import_scene.gltf(filepath=str(IDLE_GLB))
    assert tuple(bpy.data.actions["Idle"].frame_range) == (0, 480)
    # The importer creates empties for animated morphs and a helper for the rig.
    painted = {o.data.name: o for o in scene.objects if o.type == "MESH" and o.data.color_attributes}
    assert painted.keys() == expected.keys()
    for name, obj in painted.items():
        assert (len(obj.data.vertices), len(obj.data.polygons)) == expected[name][:2], name

    def pose(frame):
        scene.frame_set(frame)
        graph = bpy.context.evaluated_depsgraph_get()
        result = {}
        for name in (
            "Head",
            "Crest curl",
            "Wing membrane · L",
            "Wing membrane · R",
            "Tail core",
            "Lining · R",
        ):
            obj = painted[name].evaluated_get(graph)
            pos = np.empty((len(obj.data.vertices), 3), "f")
            obj.data.vertices.foreach_get("co", pos.ravel())
            m = np.asarray(obj.matrix_world)
            result[name] = pos @ m[:3, :3].T + m[:3, 3]
        return result

    blink = [painted[f"Iris and sclera · {side}"].data.shape_keys.key_blocks["Blink"] for side in "LR"]
    smile = painted["Upper lip"].data.shape_keys.key_blocks["Smile"]
    start = pose(0)
    pose(186)
    assert min(k.value for k in [*blink, smile]) > 0.99
    spread = pose(288)
    end = pose(480)
    assert max(k.value for k in [*blink, smile]) == 0
    for name, rest in start.items():
        np.testing.assert_allclose(end[name], rest, atol=1e-6, err_msg=name)
        if name == "Lining · R":
            np.testing.assert_allclose(spread[name], rest, atol=1e-6, err_msg=name)
        else:
            assert np.linalg.norm(spread[name] - rest, axis=1).max() > 0.01, name
    check_eyelids(painted)
    print("Idle: mesh motion, facial expressions, eyelid coverage, foot contact and loop closure verified")


def main():
    bpy.ops.wm.open_mainfile(filepath=str(MODEL), load_ui=False)
    assert bpy.context.scene.camera.name == "Full figure"
    assert set(bpy.data.cameras.keys()) == {
        "Full figure",
        "Portrait",
        "Face detail",
        "Front",
        "Profile",
        "Back",
        "Three-quarter",
    }
    for group in ["Hands", "Wings", "Tail", "Skirt", "Shoes", "Back hair"]:
        assert bpy.data.collections[group].objects, group
    assert all(
        i.packed_file or i.type not in {"IMAGE", "MULTILAYER"} or i.source == "GENERATED"
        for i in bpy.data.images
    )
    expected = measure(True)
    low = np.min([entry[2].min(0) for entry in expected.values()], axis=0)
    high = np.max([entry[2].max(0) for entry in expected.values()], axis=0)
    assert abs(low[2]) < 1e-5 and high[2] > 1.5, (low, high)
    assert low[0] < -0.52 and high[0] > 0.52, (low, high)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(STATIC_GLB))
    actual = measure(False)
    assert expected and expected.keys() == actual.keys(), set(expected) ^ set(actual)
    for name, entry in expected.items():
        candidate = actual[name]
        assert entry[:2] == candidate[:2], name
        np.testing.assert_allclose(entry[2], candidate[2], atol=1e-6, err_msg=name)
        np.testing.assert_allclose(entry[3], candidate[3], atol=0.56 / 255, err_msg=name)
    v, t = map(sum, zip(*(r[:2] for r in actual.values()), strict=True))
    print(f"Blender and glTF match: {len(actual)} objects, {v} points, {t} triangles, positions and colors")
    check_animation(expected)


if __name__ == "__main__":
    main()
