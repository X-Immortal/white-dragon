"""Open the saved project, then independently import and check the corresponding glTF."""

from pathlib import Path

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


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


def main():
    bpy.ops.wm.open_mainfile(filepath=str(ROOT / "WhiteDragon.blend"), load_ui=False)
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
    bpy.ops.import_scene.gltf(filepath=str(ROOT / "WhiteDragon.glb"))
    actual = measure(False)
    assert expected and expected.keys() == actual.keys(), set(expected) ^ set(actual)
    for name, entry in expected.items():
        candidate = actual[name]
        assert entry[:2] == candidate[:2], name
        np.testing.assert_allclose(entry[2], candidate[2], atol=1e-6, err_msg=name)
        np.testing.assert_allclose(entry[3], candidate[3], atol=0.56 / 255, err_msg=name)
    v, t = map(sum, zip(*(r[:2] for r in actual.values()), strict=True))
    print(f"Blender and glTF match: {len(actual)} objects, {v} points, {t} triangles, positions and colors")


if __name__ == "__main__":
    main()
