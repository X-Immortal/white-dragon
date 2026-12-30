"""Silk appliqué sampled on the folds of the skirt and water sleeves."""

import numpy as np

from mesh import Finish, Sculpture, angles, mix, samples, unit


def brocade(model: Sculpture, cloth: np.ndarray, spacing: float):
    # Parameterize the repeating motif by distance along the hem, including its flutes.
    row = len(cloth) - 8
    line = cloth[row]
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    count = max(1, round(arc[-1] / spacing))
    centers = (np.arange(count)[:, None, None] + 0.5) * arc[-1] / count
    n = unit(np.cross(np.gradient(cloth, axis=1), np.gradient(cloth, axis=0)))

    def drape(x, y):
        j = np.interp(x, arc, np.arange(len(arc)))
        i = row + y
        base_i = np.floor(i).astype(int)
        base_j = np.minimum(np.floor(j).astype(int), len(arc) - 2)
        u = (j - base_j)[..., None]
        v = (i - base_i)[..., None]

        def at(layer):
            a, b = base_i, base_j
            return ((1 - u) * layer[a, b] + u * layer[a, b + 1]) * (1 - v) + (
                (1 - u) * layer[a + 1, b] + u * layer[a + 1, b + 1]
            ) * v

        return at(cloth) + 1.8 * at(n)

    t = samples(11)[None, ...]
    u = samples(4).T[None, ...]
    for side in (-1, 1):
        x = centers + side * (16 + 43 * t)
        leaf = (0.06 + 0.94 * np.sin(t * np.pi)) * (2 * u - 1)
        y = 1.25 * np.sin(t * np.pi * 1.6) + 0.72 * leaf
        path = drape(x, y)
        col = mix("c3acd9", "e2d4ed", u)
        model.surface("Scroll stitch", path, col, Finish.THREAD, reverse=side > 0)

    angle = angles(20)[..., None]
    taper = 1 / (abs(np.sin(angle)) + abs(np.cos(angle)))
    radial = 0.55 + 0.45 * u
    x = centers + np.cos(angle) * taper * radial * 17
    y = np.sin(angle) * taper * radial * 2.1
    model.surface("Lozenge", drape(x, y), "b19ac8", Finish.THREAD, closed=True)
