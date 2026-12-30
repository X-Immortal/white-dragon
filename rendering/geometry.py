"""Interpolation and surface coordinates for the figure and the star whale."""

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

Knots = Sequence[Sequence[float]] | NDArray[np.floating]


def smooth(a, b, t):
    v = np.clip((t - a) / (b - a), 0, 1)
    return v * v * (3 - 2 * v)


def profile(rows: Knots, y):
    """Interpolate the cross-section at a specified height without overshoot."""
    k = np.asarray(rows, dtype=float)
    x, v = k[:, 0], k[:, 1:]
    dx = np.diff(x)[:, None]
    m = np.diff(v, axis=0) / dx
    m0, m1 = m[:-1], m[1:]
    den = (2 * dx[1:] + dx[:-1]) * m1 + (dx[1:] + 2 * dx[:-1]) * m0
    tangent = np.where(m0 * m1 > 0, 3 * (dx[1:] + dx[:-1]) * m0 * m1 / np.where(den == 0, 1, den), 0)
    slope = np.vstack([m[0], tangent, m[-1]])
    q = np.clip(y, x[0], x[-1])
    i = np.clip(np.searchsorted(x, q) - 1, 0, len(x) - 2)
    f = (np.asarray(q - x[i])[..., None]) / dx[i]
    return (
        v[i]
        + f * f * (3 - 2 * f) * (v[i + 1] - v[i])
        + dx[i] * f * (1 - f) * ((1 - f) * slope[i] - f * slope[i + 1])
    )


def xyz(x, y, z):
    return np.stack(np.broadcast_arrays(x, y, z), axis=-1)
