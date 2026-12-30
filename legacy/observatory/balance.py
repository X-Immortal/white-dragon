"""Spine, leg IK and reverse foot pivots for the fitted observatory costume."""

from dataclasses import dataclass

import bpy
import numpy as np
import rigging
from mathutils import Matrix, Vector
from stance import LOWER_BODY

from mesh import smooth


@dataclass(frozen=True)
class Leg:
    hip: Vector
    knee: Vector
    ankle: Vector
    heel: Vector
    ball: Vector
    toe: Vector


# Millimetres in the settled, mirrored sculpture. The foot pivots are the
# ground contacts of the heel and rolled sole, not the tips of the shoes.
LEGS = {
    "L": Leg(
        Vector((41, -37, 878)),
        Vector((52, -108, 560)),
        Vector((54, -117, 143)),
        Vector((57, -96, 0)),
        Vector((38, -219.4, 0)),
        Vector((35.3, -235.9, 2.1)),
    ),
    "R": Leg(
        Vector((-69, -7, 882)),
        Vector((-62, -19, 565)),
        Vector((-58, 4, 143)),
        Vector((-65, 24, 0)),
        Vector((-30.4, -100.2, 0)),
        Vector((-24.1, -116.4, 2.1)),
    ),
}
PELVIS = (LEGS["L"].hip + LEGS["R"].hip) / 2
UP = Vector((0, 0, 1))
PENDANTS = {
    "SashFall.L": (Vector((86, -101, 938)), 0.54),
    "SashFall.R": (Vector((-92, -98, 899)), 0.82),
    "SashSide.R": (Vector((-120, -75, 921)), 0.76),
}


def skeleton(arm):
    bpy.context.view_layer.objects.active = arm
    arm.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    bones = arm.data.edit_bones
    groups = {}

    def add(name, parent, start, end, group):
        b = bones.new(name)
        b.head = Vector(start) * 0.001
        b.tail = Vector(end) * 0.001
        b.parent = bones[parent]
        b.use_deform = group not in {"Mechanism", "Foot controls"}
        groups[name] = group
        return b

    waist = Vector((-9, -14, 924))
    add("Hips", "Root", PELVIS, waist, "Body")
    add("Spine", "Hips", waist, bones["Chest"].head * 1000, "Body")
    bones["Chest"].parent = bones["Spine"]
    bones["Tail.1"].parent = bones["Hips"]
    neck = Vector((0, 0, 1264))
    add("Neck", "Chest", neck, bones["Head"].head * 1000, "Body")
    bones["Head"].parent = bones["Neck"]

    floor = Vector((PELVIS.x, PELVIS.y, 0))
    add("Floor", "Root", floor, floor + 36 * UP, "Mechanism")
    add("TrainBack", "Floor", floor, floor + 225 * UP, "Skirt")

    for side, leg in LEGS.items():

        def joint(label, parent, head, tail, group="Legs", side=side):
            return add(f"{label}.{side}", parent, head, tail, group)

        thigh = joint("Thigh", "Hips", leg.hip, leg.knee)
        shin = joint("Shin", thigh.name, leg.knee, leg.ankle)
        foot = joint("Foot", shin.name, leg.ankle, leg.toe)
        shin.use_connect = foot.use_connect = True

        # Match the pole to the slight bend already present in each leg.
        axis = (leg.ankle - leg.hip).normalized()
        bend = leg.knee - leg.hip
        pole = (bend - axis * bend.dot(axis)).normalized()
        normal = pole.cross(axis).normalized()
        thigh.align_roll(normal)
        shin.align_roll(normal)
        point = leg.knee + 275 * pole
        joint("KneePole", "Root", point, point + 42 * UP, "Foot controls")
        step = joint("FootIK", "Root", leg.heel, leg.ball, "Foot controls")
        step.align_roll(UP)
        axis = (leg.heel - leg.ball) * 0.3
        roll = joint("ToeRoll", step.name, leg.toe, leg.toe + axis, "Foot controls")
        ball = joint("BallPivot", step.name, leg.ball, leg.ball + axis, "Mechanism")
        tip = joint("ToePivot", ball.name, leg.toe, leg.toe + axis, "Mechanism")
        for pivot in (roll, ball, tip):
            pivot.align_roll(UP)
        joint("AnkleTarget", tip.name, leg.ankle, leg.toe, "Mechanism")

        bridge = joint("KneeFollower", "Root", leg.knee, leg.knee - 50 * UP, "Mechanism")
        joint("Drape", bridge.name, leg.knee, leg.knee - 140 * UP, "Skirt")
        anchor = joint("HemFollower", "Floor", leg.heel, leg.heel + 42 * UP, "Mechanism")
        joint("Hem", anchor.name, leg.heel, leg.heel + 130 * UP, "Skirt")

    for name, (pivot, _) in PENDANTS.items():
        thigh = bones["Thigh." + name[-1]]
        b = add(name, "Hips", pivot, pivot + 61 * (thigh.tail - thigh.head).normalized(), "Skirt")
        b.roll = thigh.roll

    bpy.ops.object.mode_set(mode="OBJECT")
    for name, group in groups.items():
        collection = arm.data.collections.get(group) or arm.data.collections.new(group)
        collection.assign(arm.data.bones[name])
    arm.data.collections["Mechanism"].is_visible = False


def plant_feet(arm):
    bones = arm.pose.bones
    for side, leg in LEGS.items():
        # Roll over the ball until the upturned tip reaches the floor.
        # The second pivot takes only the remaining angle, keeping the sole rigid.
        ball = bones["BallPivot." + side]
        for pivot in (ball, bones["ToePivot." + side]):
            rock = pivot.constraints.new("COPY_ROTATION")
            rock.target, rock.subtarget = arm, "ToeRoll." + side
            rock.owner_space = rock.target_space = "POSE"
        limit = ball.constraints.new("LIMIT_ROTATION")
        limit.owner_space = "LOCAL"
        limit.use_limit_x = True
        rise = leg.toe - leg.ball
        limit.max_x = np.arctan2(rise.z, rise.xy.length)
        ik = bones["Shin." + side].constraints.new("IK")
        ik.target = ik.pole_target = arm
        ik.subtarget = "AnkleTarget." + side
        ik.pole_subtarget = "KneePole." + side
        ik.chain_count = 2
        ik.use_stretch = False
        turn = bones["Foot." + side].constraints.new("COPY_ROTATION")
        turn.target = arm
        turn.subtarget = ik.subtarget
        turn.owner_space = turn.target_space = "POSE"

        follower = bones["KneeFollower." + side].constraints.new("COPY_LOCATION")
        follower.target, follower.subtarget = arm, "Shin." + side
        follow_step = bones["HemFollower." + side].constraints.new("COPY_LOCATION")
        follow_step.target, follow_step.subtarget = arm, "FootIK." + side
        follow_step.use_z = False
        follow_step.influence = 0.95

    for name, (_, amount) in PENDANTS.items():
        follow = arm.pose.bones[name].constraints.new("COPY_ROTATION")
        follow.target, follow.subtarget = arm, "Thigh." + name[-1]
        follow.owner_space = follow.target_space = "LOCAL"
        follow.mix_mode = "BEFORE"
        if name == "SashFall.L":
            follow.use_x = follow.use_y = False
        follow.influence = amount

    floor = arm.pose.bones["Floor"].constraints.new("COPY_LOCATION")
    floor.target, floor.subtarget = arm, "Hips"
    floor.use_z = False


def bind(ob, arm, weights):
    ob.parent_type = "OBJECT"
    ob.parent_bone = ""
    ob.matrix_parent_inverse = Matrix.Identity(4)
    ob.vertex_groups.clear()
    if mod := ob.modifiers.get("Deform"):
        ob.modifiers.remove(mod)
    weights = {key: w for key, w in weights.items() if np.any(w > 0)}
    rigging.skin(ob, arm, weights, units=1600)
    if len(weights) > 1:
        ob.modifiers.move(len(ob.modifiers) - 1, 0)


def leg_skin(group, side, points):
    _, y, z = points.T
    leg = LEGS[side]
    if group == "Legs":
        # Let the kneecap roll over a larger arc than the inside crease.
        front = smooth(leg.knee.y + 28, leg.knee.y - 22, y)
        width = 62 + 24 * front
        thigh = smooth(leg.knee.z - width, leg.knee.z + width, z)
        foot = smooth(leg.ankle.z + 52, leg.ankle.z - 45, z)
        hip = smooth(leg.hip.z - 128, leg.hip.z - 16, z)
        return {
            "Hips": hip,
            "Thigh." + side: thigh - hip,
            "Shin." + side: 1 - thigh - foot,
            "Foot." + side: foot,
        }
    if group == "Garter":
        return {"Thigh." + side: 1}
    if group == "Anklets":
        return {("Foot." if z.max() < 168 else "Shin.") + side: 1}
    return {"Foot." + side: 1}


def skirt_skin(points):
    x, y, z = points.T
    # Let each knee take its own part of the front panel. The side folds
    # return to the train, whose footprint stays level under the pelvis.
    radius = np.hypot(x + 12, y + 18)
    u = (x + 12) / radius
    left = smooth(-0.55, 0.54, u)
    # Below the knee the centre panel belongs to the covered foot. The
    # exposed foot comes through the slit without dragging the centre seam.
    shoe = smooth(0.38, 0.76, u)
    depth = -(y + 18) / radius
    front = smooth(-0.82, 0.53, depth)
    lap = np.clip((890 - z) / 330, 0, 1)
    lap += 0.49 * lap * (1 - lap) * left
    foot = np.clip((560 - z) / 407, 0, 1)
    back = smooth(864, 35, z)
    gather = 0.63 * (lap - foot)
    fold = front * (lap - foot) + (1 - front) * gather
    rear = (1 - front) * (1 - gather)
    hem = left + smooth(535, 360, z) * smooth(0.46, 0.63, depth) * (shoe - left)
    return {
        "Hips": front * (1 - lap) + rear * (1 - back),
        "TrainBack": rear * back,
        "Drape.L": fold * left,
        "Drape.R": fold * (1 - left),
        "Hem.L": front * foot * hem,
        "Hem.R": front * foot * (1 - hem),
    }


def pendants(points):
    x, y, z = points.T
    # Ease the long chain forward from its clasp. Keep each ferrule and
    # tassel rigid. The two long silver cords bridge different supports.
    y -= smooth(942, 873, z) * smooth(-40, -77, x) * (6 + 18 * smooth(870, 700, z))
    if x.mean() > 0:
        return {"SashFall.L": 1}
    if x.mean() < -115:
        if z.max() > 885:
            drop = smooth(889, 864, z)
            return {"Hips": 1 - drop, "SashSide.R": drop}
        return {"SashSide.R": 1}
    if np.ptp(z) > 80 and z.max() > 955:
        drop = smooth(930, 883, z)
        return {"Hips": 1 - drop, "SashFall.R": drop}
    return {"Hips" if z.mean() > 890 else "SashFall.R": 1}


def split_neck(ob, height):
    # The throat and arm are one continuous mesh. Leave the shoulder
    # blend and all the forearm twist groups intact.
    chest = ob.vertex_groups["Chest"]
    neck = ob.vertex_groups.new(name="Neck")
    for i in np.flatnonzero(height > 1262):
        v = ob.data.vertices[i]
        old = next((g.weight for g in v.groups if g.group == chest.index), 0)
        if old:
            w = old * smooth(1262, 1312, height[i])
            neck.add([int(i)], w, "REPLACE")
            chest.add([int(i)], old - w, "REPLACE")


def bodice(height):
    hip = smooth(992, 922, height)
    chest = smooth(954, 1120, height)
    neck = smooth(1262, 1312, height)
    return {"Hips": hip, "Spine": 1 - hip - chest, "Chest": chest - neck, "Neck": neck}


def comb_ends(points):
    # Lay the lower curls over the first bend of the tail. The inner layer
    # travels farther than the outer wisps as the hips turn under the chest.
    x, y, z = points.T
    amount = smooth(1100, 809, z) * smooth(124, -12, x)
    amount *= smooth(55, 155, y) * smooth(339, 235, y)
    y += (93 - 0.52 * (y - 165)) * amount
    z += 16 * amount


def set_points(ob, points):
    ob.data.vertices.foreach_set("co", (points * 0.001 - ob.location).astype("f").ravel())
    ob.data.update()


def skin(scene, arm):
    knots = [
        np.asarray(ob.location) * 1000
        for ob in bpy.data.collections["Hem knots"].objects
        if ob.name.startswith("Knot ground")
    ]
    for ob in scene.objects:
        if ob.type != "MESH":
            continue
        group = ob.users_collection[0].name
        if group == "Tail":
            if g := ob.vertex_groups.get("Root"):
                g.name = "Hips"
            continue
        if group not in LOWER_BODY and group not in {"Arms", "Back hair", "Underlayer"}:
            continue

        # Work in rest coordinates, before the original action turns the actor.
        vertices = ob.data.vertices
        local = np.empty((len(vertices), 3), "f")
        vertices.foreach_get("co", local.ravel())
        points = (local + np.asarray(ob.location)) * 1000
        height = points[:, 2]
        if group in {"Back hair", "Underlayer"}:
            if height.min() < 1100:
                comb_ends(points)
                set_points(ob, points)
            continue
        if group == "Arms":
            split_neck(ob, height)
            continue
        if group in {"Anklets", "Legs", "Garter", "Shoes", "Shoe ornaments"}:
            side = "L" if points[:, 0].mean() > 0 else "R"
            if group == "Legs" and height.max() > 800:
                # Tuck the covered tops of the thighs inside the hip lining.
                hip = np.array(LEGS[side].hip[:2])
                taper = smooth(739, 861, height)[:, None]
                points[:, :2] += 0.46 * taper * (hip - points[:, :2])
            weights = leg_skin(group, side, points)
        elif group == "Girdle pendants":
            weights = pendants(points)
        elif group == "Skirt":
            weights = skirt_skin(points)
        elif group == "Hem knots":
            # Reduce shear across the embroidery but let the edges turn with the fold.
            center = points.mean(axis=0)
            knot = min(knots, key=lambda p: np.linalg.norm(p - center))
            weights = skirt_skin(knot + 0.35 * (points - knot))
        elif group == "Sash":
            weights = {"Hips": 1}
        else:
            weights = bodice(height)
        if group in {"Legs", "Girdle pendants"}:
            set_points(ob, points)
        bind(ob, arm, weights)


def handles(arm):
    """Keep the controls selectable above the silhouette without adding stage geometry."""
    pose = arm.pose.bones

    def outline(name, points, palette, *, local=False):
        bone = pose[name]
        verts = np.array(points, float) * 0.001
        if not local:
            verts = verts @ np.array(bone.bone.matrix_local.to_3x3())
        mesh = bpy.data.meshes.new("Handle · " + name)
        mesh.from_pydata(verts.tolist(), [(i, (i + 1) % len(verts)) for i in range(len(verts))], [])
        bone.custom_shape = bpy.data.objects.new(mesh.name, mesh)
        bone.use_custom_shape_bone_size = False
        bone.bone.color.palette = palette
        bone.lock_scale = (True,) * 3

    angle = np.arange(32) * (np.pi / 16)
    for name, radius in (("Hips", 159), ("Spine", 129), ("Chest", 142), ("Neck", 71)):
        outline(
            name,
            np.column_stack((radius * np.cos(angle), radius * 0.90 * np.sin(angle), 0 * angle)),
            "THEME09",
        )
        if name != "Hips":
            pose[name].lock_location = (True,) * 3

    for side, color in (("L", "THEME04"), ("R", "THEME02")):
        outline(
            "FootIK." + side,
            [
                (-33, -17, 9),
                (33, -17, 9),
                (46, 86, 9),
                (34, 137, 9),
                (0, 169, 9),
                (-34, 137, 9),
                (-46, 86, 9),
            ],
            color,
            local=True,
        )
        outline(
            "ToeRoll." + side,
            [
                (-52, 0, 4),
                (-52, 0, 22),
                (0, 0, 51),
                (52, 0, 22),
                (52, 0, 4),
            ],
            color,
            local=True,
        )
        roll = pose["ToeRoll." + side]
        roll.rotation_mode = "XYZ"
        roll.lock_location = (True,) * 3
        roll.lock_rotation = False, True, True
        pole = "KneePole." + side
        outline(pole, [(0, 0, 27), (27, 0, 0), (0, 0, -27), (-27, 0, 0)], color)
        pose[pole].lock_rotation = (True,) * 3

    arm.data.collections["Legs"].is_visible = False


def build(scene, arm):
    skeleton(arm)
    plant_feet(arm)
    skin(scene, arm)
    handles(arm)
