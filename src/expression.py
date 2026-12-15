"""Facial shape keys fitted to the existing skin, painted iris and individual strokes."""

import numpy as np

from face import INNER_CORNER, OUTER_CORNER, eye_height, lens, lower, skin_depth, upper
from mesh import Array, smooth

# Correct the lash depth while it rounds the steep outer eye socket.
LID_POSES = (0.0, 0.12, 0.25, 0.44, 0.68, 1.0)


def lid_curves(blink: Array) -> dict[str, Array]:
    return {
        f"Lid{i}": np.interp(blink, [a, b, c], [0, 1, 0])
        for i, (a, b, c) in enumerate(zip(LID_POSES, LID_POSES[1:], LID_POSES[2:]))
    }


def bend_lid(vertices: Array, target: Array) -> dict[str, Array]:
    x, y, z = vertices.T
    h = y + target[:, 1]
    near = z - skin_depth(x, y)
    far = z + target[:, 2] - skin_depth(x, h)
    shapes = {"Blink": target}
    for i, t in enumerate(LID_POSES[1:-1]):
        delta = np.zeros_like(vertices)
        depth = skin_depth(x, y + t * target[:, 1]) + (1 - t) * near + t * far
        delta[:, 2] = depth - (z + t * target[:, 2])
        shapes[f"Lid{i}"] = delta
    return shapes


def eye_shapes(v: Array, side: int, closure: Array) -> dict[str, Array]:
    x, y, z = v.T
    u = abs(x)
    top = eye_height(u, upper(u), side)
    bottom = eye_height(u, lower(u), side)
    # Each row passes under the skin as the lid reaches it. This occludes the
    # painted pupil without squeezing it vertically during the blink.
    progress = np.where(
        y < closure,
        (y - top) / np.maximum(closure - top, 0.01),
        (bottom - y) / np.maximum(bottom - closure, 0.01),
    )
    depth = z - skin_depth(x, y)
    blink = np.zeros_like(v)
    blink[:, 2] = -np.minimum(24, np.maximum(depth + 0.48, depth / np.clip(progress, 0.02, 1)))
    shapes = {"Blink": blink}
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


def face_shapes(group: str, name: str, vertices: Array) -> dict[str, Array]:
    if group not in {"Eyes", "Eyelids", "Face"} or name == "Head" or name.startswith("Blush"):
        return {}
    v = vertices
    x, y, z = v.T
    u = abs(x)
    if group == "Face":
        # Lift the corners of the closed mouth along the curved cheek.
        dst = x * 1.82
        h = y - 6.4 * (u / 24.5) ** 1.75 + 0.65
        return {"Smile": np.column_stack((dst - x, h - y, skin_depth(dst, h) - skin_depth(x, y)))}

    side = int(np.sign(x.mean()))
    t = np.clip((u - INNER_CORNER) / (OUTER_CORNER - INNER_CORNER), 0, 1)
    arch = 4 * t * (1 - t)
    line = upper(INNER_CORNER) * (1 - t) + upper(OUTER_CORNER) * t
    closed = eye_height(u, line + 21.5 * arch, side)
    if group == "Eyes":
        return eye_shapes(v, side, closed)

    def follow(h):
        return np.column_stack((x * 0, h - y, skin_depth(x, h) - skin_depth(x, y)))

    if name.startswith("Brow"):
        return {"Smile": follow(y - 3.52 * smooth(148, 62, u))}
    if name.startswith("Double eyelid"):
        return bend_lid(v, follow(y + 17 * arch))
    if name.startswith(("Lower", "Outer lower")):
        delta = follow(closed + 1.3)
        delta[:, 2] -= 3.8
        return {"Blink": delta}

    top = eye_height(u, upper(u), side)
    if name.startswith("Wing"):
        h = closed + (y - top) * 0.07 - 1
    else:
        h = closed + 2.5 * arch + (y - top) * (1 - 0.38 * arch)
    depth = skin_depth(x, h) + 1.72
    target = np.column_stack((x * 0, h - y, depth - z))
    return bend_lid(v, target * smooth(173, 153, u)[:, None])
