"""Bind the quad sculpture to an editable Blender armature and bake the performance."""

import binding
import bpy
import look
import numpy as np
from mathutils import Matrix
from studio import collection, metric, vertices

from export import UNIT

TO_Z = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)
EYE = metric([0.0, 600.0, 0.0])


def to_world(p):
    return EYE + TO_Z @ p * UNIT


def armature(joints):
    arm = bpy.data.armatures.new("White Dragon")
    ob = bpy.data.objects.new("White Dragon · Performance", arm)
    collection("Acting").objects.link(ob)
    ob.show_in_front = True
    arm.display_type = "STICK"
    bpy.context.view_layer.objects.active = ob
    ob.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    for name, j in joints.items():
        b = arm.edit_bones.new(name)
        b.head = to_world(j.head)
        b.tail = to_world(j.tip)
    for name, j in joints.items():
        if j.parent:
            b = arm.edit_bones[name]
            b.parent = arm.edit_bones[j.parent]
            if (b.parent.tail - b.head).length < 0.00001:
                b.use_connect = True
    bpy.ops.object.mode_set(mode="OBJECT")
    for name, bone in arm.bones.items():
        group = name.split(".")[0]
        if group in binding.DIGITS:
            label = "Fingers"
        elif group in ["Crest", "Hair", "Bangs", "Lock", "Pendant", "Tassel", "Ends", "Ear"]:
            label = "Hair and jewellery"
        elif group in ["Wing", "Fan", "Elbow", "Tail"]:
            label = "Wings and tail"
        elif group in ["Sleeve", "Train", "Charm", "CharmSilk", "Chain", "Fringe"]:
            label = "Sleeves"
        else:
            label = "Body"
        col = arm.collections.get(label) or arm.collections.new(label)
        col.assign(bone)
    return ob


def keys(owner, path, values, frames, group, index=0):
    a = owner.animation_data_create()
    if not a.action:
        a.action = bpy.data.actions.new("First snow · " + owner.name)
    curve = a.action.fcurve_ensure_for_datablock(owner, path, index=index, group_name=group)
    points = curve.keyframe_points
    points.add(len(values))
    points.foreach_set("co", np.column_stack((frames, values)).astype("f").ravel())
    interpolation = bpy.types.Keyframe.bl_rna.properties["interpolation"].enum_items["LINEAR"].value
    points.foreach_set("interpolation", np.full(len(points), interpolation, dtype="i"))
    curve.update()


def animate(arm, frames):
    for name, bone in arm.pose.bones.items():
        bone.rotation_mode = "QUATERNION"
        inv = np.array(bone.bone.matrix_local.to_3x3()).T @ TO_Z
        qs = []
        for rotations in frames:
            q = Matrix(inv @ rotations[name] @ inv.T).to_quaternion()
            if qs and q.dot(qs[-1]) < 0:
                q.negate()
            qs.append(q)
        samples = np.asarray(qs)
        for i, values in enumerate(samples.T):
            if np.ptp(values) < 1e-7:
                bone.rotation_quaternion[i] = float(values[0])
                continue
            keys(
                arm,
                bone.path_from_id("rotation_quaternion"),
                values,
                np.arange(1, len(values) + 1),
                name,
                i,
            )


def skin(obj, arm, weights, *, units=200):
    if len(weights) == 1:
        # Bone parenting keeps the many rigid beads and chain links cheap to edit.
        parent = next(iter(weights))
        bone = arm.data.bones[parent]
        obj.parent = arm
        obj.parent_type = "BONE"
        obj.parent_bone = parent
        m = bone.matrix_local.copy()
        m.translation = bone.tail_local
        obj.matrix_parent_inverse = m.inverted()
        return
    obj.parent = arm
    # Round cumulative weights so the joint contributions still sum to one.
    cumulative = np.cumsum(list(weights.values()), axis=0)
    if not np.allclose(cumulative[-1], 1.0):
        raise ValueError(f"Unbalanced bone weights on {obj.name}")
    boundaries = np.rint(cumulative * units).astype("i")
    for joint, levels in zip(weights, np.diff(boundaries, axis=0, prepend=0)):
        selection = np.flatnonzero(levels)
        if not len(selection):
            continue
        g = obj.vertex_groups.new(name=joint)
        order = selection[np.argsort(levels[selection])]
        for indices in np.split(order, np.flatnonzero(np.diff(levels[order])) + 1):
            g.add(indices.tolist(), levels[indices[0]] / units, "REPLACE")
    deform = obj.modifiers.new("Deform", "ARMATURE")
    deform.object = arm
    deform.use_deform_preserve_volume = True


def bind(scene, joints, facial=None, *, weights=binding.weights):
    pieces = [o for o in scene.objects if o.type == "MESH"]
    arm = armature(joints)
    paints = {}
    ink = {}
    for obj in pieces:
        group = obj.users_collection[0].name
        points = vertices(obj)
        look.paint(obj, group, points, paints)
        if facial:
            facial(obj, group, points)
        hand_edges = None
        if group == "Hands" and obj.name.startswith("Hand"):
            hand_edges = np.empty((len(obj.data.edges), 2), "i")
            obj.data.edges.foreach_get("vertices", hand_edges.ravel())
        influence = weights(group, points, hand_edges)
        skin(obj, arm, influence, units=1600 if hand_edges is not None else 200)
        look.outline(obj, group, ink)
    return arm
