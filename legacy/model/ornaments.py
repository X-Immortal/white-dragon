"""Pearl knot, filigree settings, faceted stones and thread tassel."""

import numpy as np
from numpy import cos, pi, sin

from mesh import Finish, Sculpture, angles, mix, smooth, spline, xyz

IDENTITY = np.eye(3)


def hoop(model, name, center, rx, ry, radius, color, basis=IDENTITY, finish=Finish.SILVER):
    a = angles(48).T
    b = angles(10)
    local = xyz(cos(a) * (rx + radius * cos(b)), sin(a) * (ry + radius * cos(b)), radius * sin(b))
    model.surface(name, center + local @ basis, color, finish, loop=True, closed=True, reverse=True)


def stone(model, name, center, scale, basis=IDENTITY, tint="8b69d0", count=10):
    a = angles(count)
    rings = np.array([[0.03, -0.82], [0.94, -0.15], [1, 0], [0.94, 0.14], [0.55, 0.79], [0.05, 0.94]])
    w, d = rings.T[:, :, None]
    t = a + np.array([0, 0, 0, 0, pi / (count * 2), pi / (count * 2)])[:, None] + pi / 2
    local = xyz(sin(t) * w, -cos(t) * w, d) * scale
    pigment = mix(tint, "fff9ff", 0.14 + 0.23 * sin(3 * t) + 0.48 * cos(1.5 * t + 4 * d) ** 2 + 0.15 * d)
    model.surface(name, center + local @ basis, pigment, Finish.CRYSTAL, loop=True)


def weave(model, center, basis, scale=(1, 1, 1), steps=45, segments=28):
    # Alternating depth at each crossing keeps the six curved bands woven in space.
    for i in range(6):
        phi = i * pi / 3
        u = np.array(
            [
                [-25, 16, 1],
                [-30, -1, 7],
                [-33, -24, 17],
                [-31, -41, 18],
                [-24, -52, 16],
                [-13, -58, 12],
                [-1, -58, 8],
                [11, -51, 3],
                [18, -40, -1],
            ]
        )
        c = spline(u, np.linspace(0, 1, steps))
        path = xyz(
            (c[:, 0] * cos(phi) - c[:, 1] * sin(phi)) * 1.19,
            c[:, 1] * cos(phi) + c[:, 0] * sin(phi),
            c[:, 2],
        )
        tangent = np.gradient(path, axis=0)
        across = np.cross(tangent, [0, 0, 1])
        across /= np.linalg.norm(across, axis=1, keepdims=True)
        a = angles(segments)
        ring = path[:, None, :] + across[:, None, :] * (sin(a) * 10.7)[..., None] + xyz(0, 0, cos(a) * 7.1)
        pigment = mix("fffdfe", "a18eaf", 0.16 * (1 - cos(a)))
        pigment = mix(pigment, "39253f", smooth(0.75, 0.97, abs(sin(a))))
        model.surface("Ivory weave", center + (ring * scale) @ basis, pigment, Finish.THREAD, loop=True)


def pin(model: Sculpture):
    model.group = "Pearl knot"
    angle = np.radians(53)
    basis = np.array([[cos(angle), 0, -sin(angle)], [0, 1, 0], [sin(angle), 0, cos(angle)]])
    center = np.array([276, 497, -55])
    model.sphere(
        "Barrette", center - basis[2] * 31, (62, 54, 35), "887699", Finish.ENAMEL, basis=basis, n=48, m=27
    )
    model.sphere(
        "Knot ground", center - basis[2] * 5, (63, 57, 12), "554068", Finish.SILVER, basis=basis, n=48, m=25
    )
    weave(model, center, basis)
    hoop(model, "Pearl bezel", center + basis[2] * 19, 18, 18, 3.4, "655073", basis)
    model.sphere(
        "Pearl",
        center + basis[2] * 20,
        (16.7, 16.7, 13.3),
        "f9effe",
        Finish.CRYSTAL,
        basis=basis,
        n=30,
        m=19,
    )
    model.sphere(
        "Gleam",
        center + [-1, -6, 0] + basis[2] * 31,
        (5, 6, 3),
        "ffffff",
        Finish.INK,
        basis=basis,
        n=14,
        m=9,
    )

    tassel(model, center, basis)


def tassel(model: Sculpture, anchor, basis):
    model.group = "Tassel"
    start = len(model.parts)
    model.stroke(
        "Chain",
        [(1, 50, -7, 3.5), (5, 92, -8, 2.4), (7, 134, -9, 2.2), (9, 173, -10, 2.2)],
        "655477",
        Finish.SILVER,
    )
    hoop(model, "Suspension", np.array([3, 77, -8]), 8, 12, 2.6, "beabc9", basis)
    for i, (y, r) in enumerate([(93, 6), (107, 8), (124, 9), (141, 7), (155, 5)]):
        model.sphere(
            "Amethyst bead",
            (5 + i, y, -8 - i * 0.5),
            (r, r * 1.11, r),
            "a888db" if i % 2 == 0 else "ffefff",
            Finish.CRYSTAL,
            n=16,
            m=10,
        )
    bead = np.array([10, 175, -10])
    hoop(model, "Drop", bead, 16, 19, 3.8, "9a85ae", basis)
    stone(model, "Amethyst", bead + basis[2] * 3, (11.8, 14, 10), basis)
    model.stroke(
        "Ribbon loop",
        [
            (9, 200, -10, 3.3),
            (16, 225, -25, 4),
            (26, 249, -37, 3.8),
            (30, 259, -33, 4),
            (27, 265, -23, 3.5),
            (15, 260, -11, 3),
        ],
        "f8f4ff",
        Finish.SILK,
        n=10,
    )
    model.sweep(
        "Thread bundle",
        [
            (10, 192, -10, 3),
            (10, 209, -10, 8),
            (10, 255, -9, 12),
            (10, 298, -8, 17),
            (10, 308, -8, 16),
            (10, 310, -8, 0.6),
        ],
        "f6f0ff",
        Finish.SILK,
        n=24,
    )
    model.sphere("Ferrule", (10, 206, -10), (11, 7.3, 11), "917ab2", Finish.SILVER)
    for i in range(12):
        a = 2 * pi * i / 12
        model.stroke(
            "Silk thread",
            [
                (10 + 7 * sin(a), 207, -10 + 7 * cos(a), 1.8),
                (10 + 10 * sin(a), 243, -9 + 10 * cos(a), 2.5),
                (10 + 14 * sin(a), 283, -8 + 14 * cos(a), 3.4),
                (10 + 16 * sin(a), 304 + 4 * sin(a * 3), -8 + 16 * cos(a), 4.2),
                (10 + 15 * sin(a), 309 + 4 * sin(a * 3), -8 + 15 * cos(a), 0.1),
            ],
            "fffaff" if i % 2 else "dfd7f8",
            Finish.SILK,
            n=8,
            steps=4,
        )
    for part in model.parts[start:]:
        part.vertices += anchor
