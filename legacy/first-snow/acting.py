"""Eye contact, tracking a falling crystal, and wordless facial acting."""

import bpy
import look
import numpy as np
from exposures import FACE
from performance import TIMES
from rigging import keys, skin
from studio import BASIS, metric

from export import UNIT, linear
from expression import face_shapes, lid_color, lid_curves
from face import eye_height, lens, lower, skin_depth, upper
from mesh import bell, mix, rgb, smooth, xyz


def signals(side):
    blink = FACE["lidL" if side > 0 else "lidR"] / 100
    lift = FACE["browL" if side > 0 else "browR"] / 100
    smile = FACE["cheek"] / 100
    # Fade gaze displacement while the lens is tucked under the upper lid.
    free = smooth(0.42, 0.06, blink)
    u = free * FACE["gazeX"] / 100
    v = free * FACE["gazeY"] / 100
    return {
        "Blink": blink,
        "Smile": smile,
        "Lift": lift,
        **lid_curves(blink, smile),
        "LookLeft": u.clip(0, 1.46),
        "LookRight": (-u).clip(0, 1),
        "LookDown": v.clip(0, 1),
        "LookUp": (-v).clip(0, 1),
    }


def lips():
    keys = ("Part", "Smile", "Laugh", "Breathe", "Purse")
    values = {key: FACE[key.lower()] / 100 for key in keys}
    if (sum(values.values()) > 1.00001).any():
        raise ValueError("Mouth blend exceeds the range of the lip shapes")
    return values


def morph(obj, shapes, values, label):
    if not shapes:
        return
    basis = obj.shape_key_add(name="Basis", from_mix=False)
    base = np.empty((len(basis.data), 3), "f")
    basis.data.foreach_get("co", base.ravel())
    for name, offset in shapes.items():
        if not np.any(offset):
            continue
        block = obj.shape_key_add(name=name, from_mix=False)
        if name == "LookLeft":
            block.slider_max = 1.5
        block.data.foreach_set("co", (base + offset @ BASIS * UNIT).astype("f").ravel())
        keys(
            obj.data.shape_keys,
            block.path_from_id("value"),
            values[name],
            np.arange(1, len(TIMES) + 1),
            label,
        )


def open_eyes(points):
    x, y, z = points.T
    u = abs(x)
    dy = 0.126 * (y - eye_height(u, 599, np.sign(x))) * smooth(178, 129, u)
    ground = np.clip(x, -155, 155)
    return xyz(x, y + dy, z + skin_depth(ground, y + dy) - skin_depth(ground, y))


def gaze(points, side):
    x, y, z = points.T
    u = abs(x)
    h = y - eye_height(u, 0, side)
    delta = 7.5 * smooth(1.6, 13, h - upper(u)) * smooth(1.6, 12, lower(u) - h)
    for name, sign in [("LookUp", -1), ("LookDown", 1)]:
        dy = sign * delta
        yield name, xyz(0, dy, lens(u, h + dy, side) - z)


class Face:
    def __init__(self, scene):
        self.eyes = {k: signals(k) for k in (-1, 1)}
        self.mouth = lips()
        for o in list(scene.objects):
            if o.name.startswith(("Upper lip", "Lower lip glint")):
                bpy.data.objects.remove(o, do_unlink=True)

    def __call__(self, obj, group, points):
        if group not in {"Eyes", "Eyelids", "Face"} or obj.name.startswith("Blush"):
            return
        shapes = face_shapes(group, obj.name, points)
        x, y, z = points.T
        if obj.name == "Head":
            mask, paint = lid_color(points)
            for key in ("Portrait", "Pigment"):
                c = mix(look.read(obj.data, key), linear(paint), mask)
                look.attr(obj.data, key, c)
            shapes["Jaw"] = xyz(0, 4.9 * smooth(731, 787, y) * smooth(50, 123, z), 0)
            vals = {
                "Blink": 0.5 * (self.eyes[1]["Blink"] + self.eyes[-1]["Blink"]),
                "Jaw": self.mouth["Laugh"] + 0.72 * self.mouth["Part"] + 0.45 * self.mouth["Breathe"],
            }
            morph(obj, shapes, vals, "Face")
            return
        side = int(np.sign(x.mean()))
        if obj.name.startswith("Brow"):
            h = y - 7.34 * smooth(141, 65, abs(x)) - 3.5
            shapes["Lift"] = xyz(0, h - y, skin_depth(x, h) - skin_depth(x, y))
        else:
            # The sclera and both lash lines follow the same surface transform.
            if group == "Eyes":
                shapes.update(gaze(points, side))
            target = open_eyes(points)
            for name in ["Blink", "LookLeft", "LookRight", "LookUp", "LookDown"]:
                if name not in shapes:
                    continue
                dst = open_eyes(points + shapes[name])
                if name == "Blink":
                    happy = open_eyes(points + shapes[name] + shapes["SmileBlink"])
                    shapes["SmileBlink"] = happy - dst
                shapes[name] = dst - target
            coords = metric(target) - np.array(obj.location)
            obj.data.vertices.foreach_set("co", coords.astype("f").ravel())
        morph(obj, shapes, self.eyes[side], "Eyes")


def mouth_surface(width, opening, arc, roundness, slant):
    u = np.linspace(-1.0, 1.0, 61)[None, :]
    v = np.array(
        [
            -0.12,
            0,
            0.019,
            0.038,
            0.045,
            0.135,
            0.16,
            0.19,
            0.46,
            0.594,
            0.642,
            0.734,
            0.94,
            0.995,
            1.0,
            1.07,
        ]
    )[:, None]
    envelope = (1.001 - u**2) ** roundness
    x = width * u
    seam = 718.3 - arc * (u * u + 0.08) + u * slant - 0.65 * np.sin(4.4 * u) * arc * 0.07
    gap = opening * envelope
    line = 1.66 - 0.89 * bell(u, 0, 0.39) + 0.28 * abs(u)
    y = (
        seam
        + gap * (v - 0.381)
        + line * (smooth(-0.065, 0.014, v) + 0.33 * smooth(0.975, 1.06, v) - 0.78) * np.sqrt(envelope)
    )
    z = skin_depth(x, y) + 1.38 + 0.51 * abs(v - 0.5) * envelope
    # Overlapping enamel and lip colours on a single curved mesh prevent
    # gaps on the oblique camera, including the transition through zero aperture.
    samples = [
        "ad676b",
        "663446",
        "4b2432",
        "402637",
        "bc8d8c",
        "f2dcda",
        "e9cfcf",
        "4f2939",
        "522737",
        "613241",
        "b26470",
        "c87984",
        "c16a76",
        "aa5662",
        "843d4c",
        "d88f95",
    ]
    c = np.array([rgb(i) for i in samples])[:, None, :]
    tint = mix(c, "74414b", smooth(0.53, 0.966, abs(u)))
    return xyz(x, y, z), linear(tint)


def mouth(arm, face):
    rest, paint = mouth_surface(22, 0.04, -0.6, 0.86, -0.29)
    choices = {
        "Part": (27, 19, -1.8, 0.69, -0.34),
        "Smile": (40, 0.035, 9.4, 0.82, -1.018),
        "Laugh": (44, 24, 10.46, 0.89, -1.84),
        "Breathe": (18, 13, -0.35, 0.65, 0.21),
        "Purse": (11, 8.63, 0.1, 0.66, 0.17),
    }
    shapes = {n: (mouth_surface(*p)[0] - rest).reshape(-1, 3) for n, p in choices.items()}
    bind_mouth(arm, face, rest, paint, shapes)


def bind_mouth(arm, face, rest, paint, shapes):
    mesh = bpy.data.meshes.new("Smile")
    grid = np.arange(rest.size // 3).reshape(rest.shape[:2])
    quads = np.stack([grid[:-1, :-1], grid[1:, :-1], grid[1:, 1:], grid[:-1, 1:]], -1).reshape(-1, 4)
    mesh.from_pydata(metric(rest).reshape(-1, 3).tolist(), [], quads.tolist(), shade_flat=False)
    mesh.update()
    look.attr(mesh, "Portrait", paint.reshape(-1, 3))
    mesh.materials.append(look.character("Smile"))
    obj = bpy.data.objects.new("Smile", mesh)
    bpy.data.collections["Face"].objects.link(obj)
    obj.visible_shadow = False
    skin(obj, arm, {"Head": 1})
    morph(obj, shapes, face.mouth, "Mouth")
    return obj
