"""Write the painted figure as a standalone glTF file and retain quad topology for Blender."""

import json
import struct
from functools import partial
from pathlib import Path

import numpy as np

from mesh import GROUND, Finish, Sculpture
from model_paths import QUADS, STATIC_GLB
from rendering.character import UNIT

CREDIT = "Character design by ZipZipPipe / GPT white dragon. Fan-made full-body model."
SOURCE = "https://www.bilibili.com/opus/1238613841710940181"


def linear(c):
    return np.where(c < 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def accessor(gltf, body: bytearray, arr: np.ndarray, position=False, normalized=False, *, data=False):
    """Append one aligned array. Animation samplers and bind matrices have no GPU buffer target."""
    arr = np.ascontiguousarray(arr)
    body.extend(b"\0" * (-len(body) % 4))
    view = {"buffer": 0, "byteOffset": len(body), "byteLength": arr.nbytes}
    if not data:
        view["target"] = 34963 if arr.ndim == 1 else 34962
    body.extend(arr.tobytes())
    info = {
        "bufferView": len(gltf["bufferViews"]),
        "componentType": {"f": 5126, "H": 5123, "B": 5121}[arr.dtype.char],
        "type": {1: "SCALAR", 3: "VEC3", 4: "VEC4", 16: "MAT4"}[arr.size // len(arr)],
        "count": len(arr),
    }
    if normalized:
        info["normalized"] = True
    if position:
        info.update(min=np.atleast_1d(arr.min(0)).tolist(), max=np.atleast_1d(arr.max(0)).tolist())
    gltf["bufferViews"].append(view)
    gltf["accessors"].append(info)
    return len(gltf["accessors"]) - 1


def write_glb(path: Path, gltf, body: bytearray):
    body.extend(b"\0" * (-len(body) % 4))
    gltf["buffers"] = [{"byteLength": len(body)}]
    header = json.dumps(gltf, separators=(",", ":"), ensure_ascii=False).encode("utf8")
    header += b" " * (-len(header) % 4)
    with path.open("wb") as file:
        file.write(struct.pack("<4sIII4s", b"glTF", 2, 28 + len(header) + len(body), len(header), b"JSON"))
        file.write(header)
        file.write(struct.pack("<I4s", len(body), b"BIN\0"))
        file.write(body)


def serialize(model: Sculpture, paint):
    gltf = {
        "asset": {
            "version": "2.0",
            "generator": "White Dragon",
            "copyright": CREDIT,
            "extras": {"reference": SOURCE},
        },
        "scene": 0,
        "scenes": [{"name": "White Dragon", "nodes": []}],
        "nodes": [],
        "materials": [],
        "meshes": [],
        "accessors": [],
        "bufferViews": [],
        "extensionsUsed": ["KHR_materials_unlit"],
    }
    body = bytearray()
    buffers = {}
    for f in Finish:
        gltf["materials"].append(
            {
                "name": f.name.title(),
                "doubleSided": True,
                "pbrMetallicRoughness": {"metallicFactor": 0.0, "roughnessFactor": 0.73},
                "extensions": {"KHR_materials_unlit": {}},
            }
        )

    add = partial(accessor, gltf, body)
    groups = {}
    specs = []
    seen = {}
    offset = 0
    for i, p in enumerate(model.parts):
        count = len(p.vertices)
        if count > 65535:
            raise ValueError(f"{p.name} exceeds the 16-bit index range")
        if p.group not in groups:
            index = groups[p.group] = len(gltf["nodes"])
            gltf["nodes"].append({"name": p.group, "children": []})
            gltf["scenes"][0]["nodes"].append(index)
        position = p.vertices.copy()
        position[:, 1] = GROUND - position[:, 1]
        position *= UNIT
        normals = p.normals.copy()
        normals[:, 1] *= -1
        color = linear(paint[offset : offset + count])
        if not np.all(np.isfinite(position)) or not np.isfinite(color).all():
            raise ValueError(f"Invalid coordinates or pigment on {p.name}")
        if not np.allclose(np.linalg.norm(normals, axis=1), 1, atol=0.0001):
            raise ValueError(f"Invalid normal on {p.name}")
        offset += count
        # Color has a fourth component to keep every attribute aligned to four bytes.
        rgba = np.column_stack([color, np.ones(count)])
        attributes = {
            "POSITION": add(position, True),
            "NORMAL": add(normals),
            "COLOR_0": add(np.rint(rgba * 65535).astype("<u2"), normalized=True),
        }
        indices = add(p.triangles()[:, ::-1].ravel().astype("<u2"))
        key = p.name
        seen[key] = seen.get(key, 0) + 1
        name = key if seen[key] == 1 else f"{key} {seen[key]}"
        gltf["meshes"].append(
            {
                "name": name,
                "primitives": [
                    {"attributes": attributes, "indices": indices, "material": int(p.finish) - 1}
                ],
            }
        )
        gltf["nodes"][groups[p.group]]["children"].append(len(gltf["nodes"]))
        gltf["nodes"].append({"name": name, "mesh": i})

        specs.append([name, p.group, p.finish.name.title()])
        buffers[f"p{i}"] = position
        buffers[f"q{i}"] = p.quads[:, ::-1]
        buffers[f"n{i}"] = normals
        buffers[f"c{i}"] = rgba.astype("f")
        buffers[f"b{i}"] = linear(p.colors).astype("f")
    write_glb(STATIC_GLB, gltf, body)
    np.savez(
        QUADS,
        parts=specs,
        unit=UNIT,
        ground=GROUND,
        credit=CREDIT,
        source=SOURCE,
        **buffers,
    )
