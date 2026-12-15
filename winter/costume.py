"""Winter sleeves, fur edging and a silk lining for the market sequence."""

import binding
import bpy
import look
import numpy as np
from numpy import cos, pi, sin
from studio import collection, metric, vertices

from arms import arm
from export import linear
from mesh import Finish, Sculpture, angles, bell, mix, samples, smooth, unit
from sleeves import border


def pelt(model, height, scale, seed):
    """An undulating core and sloping, overlapping locks along the two edges."""
    rng = np.random.default_rng(seed)

    def section(a, b, f):
        w = 1.0 + 0.11 * sin(8 * a + 1.6 * b) + 0.055 * cos(17 * a - 3 * b) + 0.03 * sin(34 * a - 2 * b)
        h = height - 12 * scale * cos(a) + scale * (31 * sin(b) * w + f)
        d = scale * (25 + 25 * cos(b) * w) + 7
        return arm(a, h, d)

    a = angles(112)
    b = np.linspace(-1.88, 1.99, 27)[:, None]
    shade = 0.14 + 0.29 * smooth(-0.14, 1.78, b) + 0.13 * cos(10 * a + b * 2) ** 4
    cloud = section(a, b, 0)
    model.surface("Ermine", cloud, mix("fffaff", "adb0d2", shade), Finish.SILK, loop=True)
    # Each patch is a rounded wedge. The point leans across the next clump.
    for row in range(3):
        count = 65 if scale > 0.8 else 49

        def random(count=count):
            return rng.uniform(-1, 1, (count, 1, 1))

        u = np.linspace(-1, 1, 6)[None, None, :]
        v = samples(7)[None, ...]
        a0 = angles(count).T[:, :, None] + random() * 0.048 + row * 0.239
        b0 = -1.32 + row * 0.65 + random() * 0.35
        length = 1.28 + 0.43 * random()
        a = (
            a0
            + 0.135 * v
            + 0.09 * random() * v
            + u * (1.06 + 0.21 * random()) * 2 * pi / count * (1 - 0.995 * v**2.4)
        )
        b = b0 + length * v
        down = section(a, b, (4 + row * 3.5 + random() * 4) * (v**1.9))
        # Offset along the outward normal of the sleeve ring.
        outward = unit(arm(a, height, 12) - arm(a, height, 0))
        thickness = scale * (0.46 + 0.42 * random()) * (0.25 + 9.5 * (1 - u**2) * sin(pi * 0.82 * v))
        down += thickness[..., None] * outward
        tint = 0.095 + 0.12 * random() + 0.19 * v + 0.15 * abs(u) ** 3 + 0.075 * row
        model.surface("Tufts", down, mix("fffcff", "abafcf", tint), Finish.SILK)


def sleeve(model):
    model.group = "Winter"
    a = angles(140)
    t = samples(167)
    # Overlap the fur on the inside, including on the high side of the arm.
    h = 1066 + 851 * t
    crease = sin(6 * a + 0.029 * h) + 0.47 * sin(12 * a - 0.023 * h)
    r = 15 + 4.7 * sin(pi * t) + crease * (1 + 2.5 * sin(pi * t))
    r += 12 * bell(h, 1440 + 24 * cos(a), 71) + 7 * bell(h, 1823 + 9 * sin(4 * a), 34)
    r -= 7 * bell(h, 1905, 37)
    shade = 0.39 + 0.068 * sin(8 * a - 0.008 * h) - 0.15 * crease + 0.22 * bell(h, 1404, 43)
    # A silver quatrefoil lattice embroidered on indigo twill.
    u = 4 * a + 0.004 * h
    v = (h - 1465) * 0.0384
    lattice = bell(abs(sin(u)) + 0.81 * abs(sin(v)), 0.8, 0.067)
    petal = bell((cos(2 * u) + cos(2 * v)) ** 2 + 0.64 * sin(u * 2) ** 2, 0.8, 0.19)
    thread = (0.4 * lattice + 0.17 * petal) * smooth(1460, 1661, h)
    velvet = mix("514770", "151429", np.clip(shade, 0, 1))
    color = mix(velvet, "cdd0ec", thread)
    model.surface("Winter sleeve", arm(a, h, r), color, Finish.SILK, loop=True)
    for i in (152, 154, 160):
        border(model, "Filigree", arm(a, h[i], r[i] + 1.2)[0], 1.8, "dbdafa", Finish.SILVER, True)
    pelt(model, 1082, 1.16, 7081)
    pelt(model, 1872, 0.68, 3185)
    model.reflect(0)


def pattern(obj, group, points):
    """Bring the original open sleeves and the neckline into the same palette."""
    x, y, z = points.T
    mesh = obj.data
    if group == "Arms":
        # Taper the hidden end inside the bracelet before bending the wrist.
        p = np.column_stack((abs(x), 600 - y, z))
        axis = binding.HAND[:, 1]
        delta = p - binding.WRIST
        s = delta @ axis
        k = smooth(-22, 38, s)
        inset = delta - (s[:, None] * axis)
        p -= k[:, None] * (inset * 0.51 + axis * 37)
        q = p * [1, -1, 1] + [0, 600, 0]
        q[:, 0] *= np.sign(x)
        mesh.vertices.foreach_set("co", (metric(q) - np.array(obj.location)).astype("f").ravel())
    if group in {"Arms", "Torso"}:
        w = smooth(847, 876, y)
        scroll = bell(cos(0.113 * x - 0.024 * y) + cos(0.081 * z + 0.097 * y), 0.0, 0.28)
        satin = mix("f4f3ff", "9d99c3", 0.25 + 0.19 * sin(0.06 * x + 0.014 * y) ** 2 + 0.22 * scroll)
        c = mix(look.read(mesh), linear(satin), w)
    elif group == "Sleeves":
        if obj.name.startswith(("Pale seam", "Turned hem", "Cuff piping", "Thread", "Frill")):
            return
        c = look.read(mesh) * [0.103, 0.093, 0.171]
    else:
        return
    look.attr(mesh, "Portrait", c)
    look.attr(mesh, "Pigment", c)


def prepare(scene):
    for obj in list(scene.objects):
        if obj.type != "MESH":
            continue
        group = obj.users_collection[0].name
        if group == "Armlets" or (
            group == "Sleeves" and obj.name.startswith(("Inner cuff", "Turned edge", "Thread ·"))
        ):
            bpy.data.objects.remove(obj, do_unlink=True)
        elif group in {"Arms", "Torso", "Sleeves"}:
            pattern(obj, group, vertices(obj))
    model = Sculpture()
    sleeve(model)
    garb = collection("Winter")
    for part in model.parts:
        mesh = bpy.data.meshes.new(part.name)
        mesh.from_pydata(metric(part.vertices).tolist(), [], part.quads[:, ::-1].tolist(), shade_flat=False)
        mesh.update()
        color = linear(part.colors)
        look.attr(mesh, "Portrait", color)
        look.attr(mesh, "Pigment", color)
        kind = part.finish.name.title()
        mesh.materials.append(next(m for m in bpy.data.materials if m.name.endswith(" · " + kind)))
        garb.objects.link(bpy.data.objects.new(part.name, mesh))
