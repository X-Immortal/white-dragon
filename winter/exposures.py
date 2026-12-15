"""One row per film frame. Angles in degrees, expression weights in percent."""

from pathlib import Path

import numpy as np
from movement import FPS, LENGTH

FRAMES = np.arange(1, FPS * LENGTH + 1)


def read(name: str):
    path = Path(__file__).with_name("poses") / f"{name}.csv"
    rows = np.genfromtxt(path, delimiter=",", names=True)
    if not np.array_equal(rows["frame"], FRAMES) or not np.isfinite(rows.view(float)).all():
        raise ValueError(f"Expected one complete pose for each frame in {path}")
    return rows


FACE = read("expression")
ARM = read("arm")
FINGERS = read("fingers")
HEAD = np.column_stack([FACE[k] for k in ("pitch", "turn", "tilt")])
CHEST = np.column_stack([FACE[k] for k in ("lean", "twist", "sway")])
