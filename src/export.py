"""Write the painted study as a standalone glTF file and retain quad topology for Blender."""

import json
import struct
from pathlib import Path

import numpy as np

from mesh import Finish, Sculpture

UNIT = 0.00036
GROUND = 1344
CREDIT = "Character design by ZipZipPipe / GPT white dragon. Fan-made 3D portrait."
SOURCE = "https://www.bilibili.com/opus/1238613841710940181"


def linear(c):
    return np.where(c < 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def serialize(model: Sculpture, paint, root: Path):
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

    def accessor(arr, position=False, normalized=False):
        arr = np.ascontiguousarray(arr)
        body.extend(b"\0" * (-len(body) % 4))
        index = len(gltf["accessors"])
        gltf["bufferViews"].append(
            {
                "buffer": 0,
                "byteOffset": len(body),
                "byteLength": arr.nbytes,
                "target": 34963 if arr.ndim == 1 else 34962,
            }
        )
        body.extend(arr.tobytes())
        info = {
            "bufferView": index,
            "componentType": 5126 if arr.dtype == np.float32 else 5123,
            "type": "SCALAR" if arr.ndim == 1 else "VEC" + str(arr.shape[1]),
            "count": len(arr),
        }
        if normalized:
            info["normalized"] = True
        if position:
            info.update(min=arr.min(0).tolist(), max=arr.max(0).tolist())
        gltf["accessors"].append(info)
        return index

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
            "POSITION": accessor(position, True),
            "NORMAL": accessor(normals),
            "COLOR_0": accessor(np.rint(rgba * 65535).astype("<u2"), normalized=True),
        }
        indices = accessor(p.triangles()[:, ::-1].ravel().astype("<u2"))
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
    body.extend(b"\0" * (-len(body) % 4))
    gltf["buffers"] = [{"byteLength": len(body)}]
    header = json.dumps(gltf, separators=(",", ":"), ensure_ascii=False).encode("utf8")
    header += b" " * (-len(header) % 4)
    with (root / "WhiteDragon.glb").open("wb") as file:
        file.write(struct.pack("<4sIII4s", b"glTF", 2, 28 + len(header) + len(body), len(header), b"JSON"))
        file.write(header)
        file.write(struct.pack("<I4s", len(body), b"BIN\0"))
        file.write(body)
    np.savez(
        root / "work" / "sculpture.npz",
        parts=specs,
        unit=UNIT,
        ground=GROUND,
        credit=CREDIT,
        source=SOURCE,
        **buffers,
    )
