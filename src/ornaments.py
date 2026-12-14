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


def pin(model: Sculpture):
    model.group = "Pearl knot"
    angle = np.radians(51)
    basis = np.array([[cos(angle), 0, -sin(angle)], [0, 1, 0], [sin(angle), 0, cos(angle)]])
    center = np.array([276, 486, 102])
    model.sphere(
        "Barrette", center - basis[2] * 25, (67, 59, 29), "51405d", Finish.ENAMEL, basis=basis, n=48, m=27
    )
    model.sphere(
        "Knot ground", center - basis[2] * 5, (63, 57, 12), "554068", Finish.SILVER, basis=basis, n=48, m=25
    )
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
        c = spline(u, np.linspace(0, 1, 45))
        path = xyz(
            (c[:, 0] * cos(phi) - c[:, 1] * sin(phi)) * 1.19,
            c[:, 1] * cos(phi) + c[:, 0] * sin(phi),
            c[:, 2],
        )
        tangent = np.gradient(path, axis=0)
        across = np.cross(tangent, [0, 0, 1])
        across /= np.linalg.norm(across, axis=1, keepdims=True)
        a = angles(28)
        ring = path[:, None, :] + across[:, None, :] * (sin(a) * 10.7)[..., None] + xyz(0, 0, cos(a) * 7.1)
        pigment = mix("fffdfe", "a18eaf", 0.16 * (1 - cos(a)))
        pigment = mix(pigment, "39253f", smooth(0.75, 0.97, abs(sin(a))))
        model.surface("Ivory weave", center + ring @ basis, pigment, Finish.THREAD, loop=True)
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

    model.group = "Tassel"
    model.stroke(
        "Chain",
        [(277, 536, 95, 3.5), (281, 578, 94, 2.4), (283, 620, 93, 2.2), (285, 659, 92, 2.2)],
        "655477",
        Finish.SILVER,
    )
    hoop(model, "Suspension", np.array([279, 563, 94]), 8, 12, 2.6, "beabc9", basis)
    for i, (y, r) in enumerate([(579, 6), (593, 8), (610, 9), (627, 7), (641, 5)]):
        model.sphere(
            "Amethyst bead",
            (281 + i, y, 94 - i * 0.5),
            (r, r * 1.11, r),
            "a888db" if i % 2 == 0 else "ffefff",
            Finish.CRYSTAL,
            n=16,
            m=10,
        )
    bead = np.array([286, 661, 92])
    hoop(model, "Drop", bead, 16, 19, 3.8, "9a85ae", basis)
    stone(model, "Amethyst", bead + basis[2] * 3, (11.8, 14, 10), basis)
    model.stroke(
        "Ribbon loop",
        [
            (285, 686, 92, 3.3),
            (292, 711, 73, 4),
            (304, 740, 52, 3.8),
            (307, 754, 56, 4),
            (304, 759, 74, 3.5),
            (290, 753, 91, 3),
        ],
        "f8f4ff",
        Finish.SILK,
        n=10,
    )
    model.sweep(
        "Thread bundle",
        [
            (286, 678, 92, 3),
            (286, 695, 92, 8),
            (286, 741, 93, 12),
            (286, 784, 94, 17),
            (286, 794, 94, 16),
            (286, 796, 94, 0.6),
        ],
        "f6f0ff",
        Finish.SILK,
        n=24,
    )
    model.sphere("Ferrule", (286, 692, 92), (11, 7.3, 11), "917ab2", Finish.SILVER)
    for i in range(12):
        a = 2 * pi * i / 12
        model.stroke(
            "Silk thread",
            [
                (286 + 7 * sin(a), 693, 92 + 7 * cos(a), 1.8),
                (286 + 10 * sin(a), 729, 93 + 10 * cos(a), 2.5),
                (286 + 14 * sin(a), 769, 94 + 14 * cos(a), 3.4),
                (286 + 16 * sin(a), 790 + 4 * sin(a * 3), 94 + 16 * cos(a), 4.2),
                (286 + 15 * sin(a), 795 + 4 * sin(a * 3), 94 + 15 * cos(a), 0.1),
            ],
            "fffaff" if i % 2 else "dfd7f8",
            Finish.SILK,
            n=8,
            steps=4,
        )
