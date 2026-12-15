"""Facial shape keys fitted to the existing skin, painted iris and individual strokes."""

import numpy as np

from face import OUTER_CORNER, eye_height, lens, lower, skin_depth, upper
from mesh import Array, bell, mix, smooth, xyz

# Correct the lash depth while it rounds the steep outer eye socket.
LID_POSES = (0.0, 0.13, 0.24, 0.34, 0.44, 0.56, 0.69, 1.0)


def lid_curves(blink: Array, smile: Array) -> dict[str, Array]:
    corrections = {
        f"Lid{i}": np.interp(blink, [a, b, c], [0, 1, 0])
        for i, (a, b, c) in enumerate(zip(LID_POSES, LID_POSES[1:], LID_POSES[2:]))
    }
    # A smile lifts the lower rim as the eyes close. Only apply the difference
    # from a relaxed blink, leaving the open eyes and the gaze independent.
    weights = {"Blink": blink, **corrections}
    return {**corrections, **{f"Smile{k}": smile * w for k, w in weights.items()}}


def lid_volume(x: Array, y: Array) -> Array:
    u = abs(x)
    h = y - eye_height(u, 0, np.sign(x))
    lens_area = smooth(41, 65, u) * smooth(160, 134, u) * smooth(644, 629, h)
    return 4.6 * bell(u, 99, 43) * bell(h, 601, 21) * lens_area


def lid_color(vertices: Array) -> tuple[Array, Array]:
    # Remove the static occlusion baked into the skin beneath the painted eyeball.
    x, y, z = vertices.T
    u = abs(x)
    h = y - eye_height(u, 0, np.sign(x))
    mask = smooth(41, 64, u) * smooth(170, 151, u) * (z > 0)
    mask *= smooth(-28, -12, h - upper(u)) * smooth(-17, -4, np.maximum(604, lower(u)) - h)
    shadow = 0.21 * bell(h, 566, 18) + 0.115 * bell(h, 626 - 0.003 * (u - 94) ** 2, 10.5)
    color = mix("f9dddb", "de9099", shadow)
    color = mix(color, "ffefe6", 0.33 * bell(u, 97, 29) * bell(h, 596, 14))
    return mask, color


def lid_depth(x: Array, y: Array, t: float) -> Array:
    # The outer lashes extend freely past the temple.
    tail = np.maximum(abs(x) - OUTER_CORNER, 0)
    base = skin_depth(np.clip(x, -OUTER_CORNER, OUTER_CORNER), y)
    return base + t * lid_volume(x, y) - tail * (1.65 - 0.024 * tail)


def bend_lid(vertices: Array, height: Array, offset: Array | float) -> dict[str, Array]:
    x, y, z = vertices.T
    near = z - lid_depth(x, y, 0)
    u = abs(x)
    tip = x + np.sign(x) * (3.5 * smooth(76, 47, u) - 9 * smooth(134, 180, u))
    target = xyz(tip, height, lid_depth(tip, height, 1) + offset) - vertices
    shapes = {"Blink": target}
    for i, t in enumerate(LID_POSES[1:-1]):
        delta = np.zeros_like(vertices)
        depth = lid_depth(x + t * target[:, 0], y + t * target[:, 1], t) + (1 - t) * near + t * offset
        delta[:, 2] = depth - (z + t * target[:, 2])
        shapes[f"Lid{i}"] = delta
    return shapes


def cover_iris(v: Array, side: int, closure: Array) -> dict[str, Array]:
    x, y, z = v.T
    u = abs(x)
    top = eye_height(u, upper(u), side)
    bottom = eye_height(u, lower(u), side)
    # Track the opening between the moving rims. The painted iris keeps its
    # vertical extent and rolls under the skin outside that opening.
    depth = z - skin_depth(x, y)
    volume = lid_volume(x, y)

    def displacement(t):
        upper_edge = top + t * (closure - 0.3 - top)
        lower_edge = bottom + t * (closure - 4.2 - bottom)
        inside = np.minimum(y - upper_edge, lower_edge - y)
        return volume * t + np.clip(0.55 * inside, -9.0, depth) - depth

    blink = displacement(1)
    shapes = {"Blink": xyz(0, 0, blink)}
    for i, t in enumerate(LID_POSES[1:-1]):
        shapes[f"Lid{i}"] = xyz(0, 0, displacement(t) - blink * t)
    return shapes


def gaze_shapes(v: Array, side: int) -> dict[str, Array]:
    x, y, z = v.T
    u = abs(x)
    shapes = {}
    for name, direction in (("LookLeft", 1), ("LookRight", -1)):
        # Fade the horizontal travel into the two fixed tear ducts.
        amount = smooth(50, 73, u) * smooth(155, 121, u)
        dst = x + direction * 7.8 * amount
        src_y = y - eye_height(u, 0, side)
        h = (src_y - upper(u)) / np.maximum(lower(u) - upper(u), 0.01)
        b = abs(dst)
        dst_y = upper(b) + h * (lower(b) - upper(b))
        shapes[name] = np.column_stack((dst - x, eye_height(b, dst_y, side) - y, lens(b, dst_y, side) - z))
    return shapes


def blink_shapes(group: str, name: str, v: Array, side: int, smiling: bool) -> dict[str, Array]:
    x, y, _ = v.T
    u = abs(x)
    # Continue the arc through the outer tip, reversing the curve for a smile.
    t = (u - 48) / 128
    arc = 4 * t * (1 - t)
    seam = 612.4 - 11.7 * arc - 5 * t if smiling else 600 + 10.5 * arc - 7 * t
    closed = eye_height(u, seam, side)
    if group == "Eyes":
        return cover_iris(v, side, closed)
    if name.startswith("Double eyelid"):
        return bend_lid(v, closed - 0.5, 0.18 - 1.8 * smooth(64, 48, u))
    if name.startswith(("Lower", "Outer lower")):
        return bend_lid(v, closed - 2.4, -1.35)
    if name.startswith(("Wing", "Inner lash")):
        return bend_lid(v, closed, 0.3)
    if name.startswith(("Lash tip", "Outer lash")):
        # Preserve the thickness of each eight-point stroke while rotating the tips.
        progress = (u - u.min()) / np.ptp(u)
        across = y - np.repeat(y.reshape(-1, 8).mean(axis=1), 8)
        curl = (-1 if smiling else 1) * 10.2 * progress**1.86
        return bend_lid(v, closed - 0.75 + curl + 0.83 * across, 1.18)

    top = eye_height(u, upper(u), side)
    thickness = smooth(48, 93, u) * smooth(176, 143, u)
    width, lift = (0.64, 4.28) if smiling else (0.54, 3.68)
    return bend_lid(v, closed + width * (y - top) + lift * thickness, 1.5)


def face_shapes(group: str, name: str, vertices: Array) -> dict[str, Array]:
    if group not in {"Eyes", "Eyelids", "Face"} or name.startswith("Blush"):
        return {}
    v = vertices
    x, y, z = v.T
    u = abs(x)
    if name == "Head":
        delta = np.zeros_like(vertices)
        delta[:, 2] = lid_volume(x, y) * (z > 0)
        return {"Blink": delta}
    if group == "Face":
        # Lift the corners of the closed mouth along the curved cheek.
        dst = x * 1.82
        h = y - 6.4 * (u / 24.5) ** 1.75 + 0.65
        return {"Smile": np.column_stack((dst - x, h - y, skin_depth(dst, h) - skin_depth(x, y)))}

    side = int(np.sign(x.mean()))
    if name.startswith("Brow"):
        h = y - 3.52 * smooth(148, 62, u)
        return {"Smile": xyz(0, h - y, skin_depth(x, h) - skin_depth(x, y))}
    shapes = blink_shapes(group, name, v, side, smiling=False)
    smile = blink_shapes(group, name, v, side, smiling=True)
    shapes.update({f"Smile{k}": target - shapes[k] for k, target in smile.items()})
    if group == "Eyes":
        shapes.update(gaze_shapes(v, side))
    return shapes
