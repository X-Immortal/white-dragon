"""Eyes lead each change of attention. Timings are in seconds at 60 fps."""

import numpy as np
from movement import curve
from performance import TIMES

from expression import lid_curves
from mesh import smooth


def glance(t):
    # Pitch, yaw and tilt. Leave the cheek close to the index for one breath.
    return curve(
        t,
        (0, 1, -6, -5.5),
        (0.72, 2.3, -4.5, -6.3),
        (1.37, -1.5, -3, -4.2),
        (1.92, -0.3, -3, 0.6),
        (2.51, 3.7, -2, -2.2),
        (2.94, 5.1, -5.5, -7.9),
        (3.33, 5.5, -4.9, -7.4),
        (3.79, 5.8, -4.3, -7),
        (4.17, 8, 1.7, 1.4),
        (4.70, 4, 4.3, -2.4),
        (5.48, -1.6, -2.4, -13.7),
        (5.94, -1.1, 1, -11),
        (6.61, 5.3, 12, -4.9),
        (7.35, 6.4, 10, 0.2),
        (7.87, 5.8, 9, 3.3),
        (8.28, 9.7, 4.7, 0.8),
        (8.77, 5, 1, -1.8),
        (9.43, -1, -6.6, -2.5),
        (10, 1, -6, -5.5),
    )


def changes(*beats):
    times, *channels = np.array(beats, float).T
    i = np.clip(np.searchsorted(times, TIMES), 1, len(times) - 1)
    weight = smooth(times[i - 1], times[i], TIMES)
    return tuple(channel[i - 1] + (channel[i] - channel[i - 1]) * weight for channel in channels)


def expression(face):
    # Eyes find the next focus before the head starts to turn.
    x, y = changes(
        (0, -0.15, 0.12),
        (0.65, -0.15, 0.12),
        (0.88, -0.28, -0.07),
        (1.34, -0.27, -0.06),
        (1.65, 0.03, -0.12),
        (2.1, 0.03, -0.12),
        (2.31, -0.6, -0.6),
        (3.02, -0.54, -0.47),
        (3.25, -0.3, -0.31),
        (3.65, -0.21, -0.34),
        (3.93, 0.72, 0.64),
        (4.66, 1.03, 0.78),
        (5.14, 1.17, 0.15),
        (5.48, 1.21, -0.05),
        (5.88, 1.15, 0.06),
        (6.15, -0.12, 0.06),
        (6.6, -0.1, 0.08),
        (6.86, 0.9, 0.46),
        (7.46, 0.94, 0.57),
        (7.98, 0.73, 0.5),
        (8.64, 0.98, -0.23),
        (9.04, 1.12, -0.49),
        (9.37, -0.09, -0.1),
        (9.95, -0.15, 0.12),
    )
    blink, cheek, brow = changes(
        (0, 0.08, 0.13, 0.18),
        (1.16, 0.02, 0.32, 0.34),
        (1.49, 0.05, 0.27, 0.52),
        (1.58, 1, 0.31, 0.55),
        (1.75, 0, 0.27, 0.52),
        (2.42, 0.03, 0.15, 0.59),
        (3.25, 0.13, 0.13, 0.47),
        (3.68, 0.09, 0.17, 0.49),
        (3.8, 1, 0.25, 0.57),
        (3.95, 0, 0.26, 0.62),
        (4.81, 0, 0.08, 0.71),
        (5.48, 0.035, 0.53, 0.31),
        (6.02, 0.07, 0.67, 0.24),
        (6.59, 0.02, 0.57, 0.33),
        (6.97, 0.12, 0.58, 0.2),
        (7.75, 0.08, 0.22, 0.14),
        (7.94, 0.14, 0.17, 0.15),
        (8.14, 1, 0.14, 0.14),
        (8.59, 1, 0.49, 0.12),
        (8.93, 0, 0.61, 0.23),
        (9.36, 0, 0.68, 0.25),
        (9.95, 0.08, 0.13, 0.18),
    )
    visible = smooth(0.42, 0.06, blink)
    for side, eye in face.eyes.items():
        eye.update(
            Blink=blink,
            Smile=cheek,
            Lift=brow * (1 + 0.17 * side),
            LookLeft=visible * x.clip(0),
            LookRight=visible * (-x).clip(0),
            LookDown=visible * y.clip(0),
            LookUp=visible * (-y).clip(0),
            **lid_curves(blink, cheek),
        )
    keys = ("Smile", "Part", "Breathe", "Purse")
    values = changes(
        (0, 0.36, 0, 0, 0),
        (0.86, 0.5, 0, 0, 0),
        (1.34, 0.32, 0.14, 0, 0),
        (1.89, 0.26, 0.19, 0, 0),
        (2.72, 0.1, 0.07, 0, 0),
        (3.23, 0.17, 0, 0, 0),
        (3.66, 0.31, 0, 0, 0),
        (4.05, 0.07, 0.28, 0, 0),
        (4.57, 0.22, 0.18, 0, 0),
        (5.25, 0.78, 0, 0, 0),
        (5.8, 0.78, 0, 0, 0),
        (6.4, 0.69, 0.12, 0, 0),
        (7.16, 0.52, 0.11, 0, 0),
        (7.6, 0.14, 0.11, 0.55, 0),
        (7.96, 0, 0, 0.1, 0.89),
        (8.29, 0, 0, 0, 1),
        (8.58, 0.21, 0.19, 0, 0),
        (9.17, 0.83, 0, 0, 0),
        (9.95, 0.36, 0, 0, 0),
    )
    face.mouth.update(zip(keys, values, strict=True))
    face.mouth["Laugh"] = np.zeros_like(TIMES)
