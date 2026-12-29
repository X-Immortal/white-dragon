"""Check posed cloth, hands, hair ornaments, wings and tail in the saved Blender scene."""

import sys
from functools import cached_property
from itertools import product
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector
from mathutils.bvhtree import BVHTree

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / folder) for folder in ("observatory", "winter", "src")]

import studio
from portrait import COIL


class Surface:
    def __init__(self, obj, graph):
        pose = obj.evaluated_get(graph)
        self.mesh = pose.data
        self.skin_vertices = len(obj.data.vertices) if obj.modifiers.get("Line weight") else None
        matrix = np.asarray(pose.matrix_world)
        self.rotation, self.location = matrix[:3, :3], matrix[:3, 3]
        bounds = np.asarray(pose.bound_box) @ self.rotation.T + self.location
        self.low, self.high = bounds.min(axis=0), bounds.max(axis=0)

    @cached_property
    def points(self):
        vertices = np.empty((len(self.mesh.vertices), 3), "f")
        self.mesh.vertices.foreach_get("co", vertices.ravel())
        return vertices @ self.rotation.T + self.location

    @cached_property
    def tree(self):
        self.faces = np.empty((len(self.mesh.loop_triangles), 3), "i")
        self.mesh.loop_triangles.foreach_get("vertices", self.faces.ravel())
        return BVHTree.FromPolygons(self.points.tolist(), self.faces.tolist(), all_triangles=True)

    def overlaps(self, other):
        if (self.low > other.high).any() or (self.high < other.low).any():
            return []
        hits = self.tree.overlap(other.tree)
        if self is other:
            # The solidify modifier adds an ink shell outside the actual skin.
            # Exclude it from finger-to-finger tests, keeping it for the cloth.
            return [
                (i, j)
                for i, j in hits
                if i < j
                and (
                    not self.skin_vertices
                    or max(self.faces[i].max(), self.faces[j].max()) < self.skin_vertices
                )
                and set(self.faces[i]).isdisjoint(self.faces[j])
            ]
        return hits


def edge_length(points):
    return np.linalg.norm(points - np.roll(points, 1, axis=0), axis=1).sum()


def check(frame, pairs, arm, sleeves=(), *, posture=None):
    if posture is None:
        bpy.context.scene.frame_set(frame)
    graph = bpy.context.evaluated_depsgraph_get()
    surfaces = {}
    for a, b in pairs:
        for obj in (a, b):
            if obj not in surfaces:
                surfaces[obj] = Surface(obj, graph)
        surface = surfaces[a]
        hits = surface.overlaps(surfaces[b])
        if hits and a.name == "Head":
            # Check lashes and lips against the skin under the inverted outline.
            hits = [(i, j) for i, j in hits if surface.faces[i].max() < len(a.data.vertices)]
        if not hits:
            continue
        if a.name == "Open train" and b.users_collection[0].name == "Tail":
            # The first section of the tail emerges through the back of the skirt.
            root = arm.pose.bones["Hips"]
            matrix = np.asarray(arm.matrix_world @ root.matrix @ root.bone.matrix_local.inverted())
            spine = studio.metric(np.asarray(COIL[:2])[:, :3] * [-1, 1, 1])
            start, end = spine @ matrix[:3, :3].T + matrix[:3, 3]
            centers = surface.points[surface.faces[[i for i, _ in hits]]].mean(axis=1)
            if np.all(np.linalg.norm(centers - start, axis=1) < np.linalg.norm(end - start)):
                continue
        label = posture or f"Frame {frame}"
        raise ValueError(f"{label}: {a.name} touches {b.name}")

    # The lip must stay close to the arm all the way around, even as
    # the shoulder rolls. The back of the clasp rests on the satin.
    for panel, rim, opening, rest in sleeves:
        side = panel.name[-1]
        skin = surfaces[bpy.data.objects["Neck to wrist · " + side]]
        silk = surfaces[panel]
        # Follow the same stitches through the arm bend, including both lips and the hem.
        edge = silk.points[opening]
        ratio = edge_length(edge) / edge_length(rest)
        if abs(ratio - 1) > 0.035:
            raise ValueError(f"Frame {frame}: {panel.name} edge length changed by {ratio - 1:+.1%}")
        if side == "L" and frame in (201, 329, 481):
            lift = edge[:, 2].min() - rest[:, 2].min()
            if lift < 0.15:
                raise ValueError(f"Frame {frame}: {panel.name} hem rose only {lift * 100:.1f} cm")
        clasp = surfaces[bpy.data.objects["Armlet fastener · " + side]]
        if any(skin.tree.find_nearest(p, 0.0012)[0] is None for p in silk.points[rim]):
            raise ValueError(f"Frame {frame}: {panel.name} lifts off the arm")
        if not any(silk.tree.find_nearest(p, 0.001)[0] is not None for p in clasp.points):
            raise ValueError(f"Frame {frame}: loose fastening on {panel.name}")
        # At ease and after settling, at least one fold should hang
        # within 45 mm of the skirt at knee height.
        if frame in (82, 579):
            skirt = surfaces[bpy.data.objects["Open train"]]
            knee = silk.points[np.abs(silk.points[:, 2] - 0.50) < 0.03]
            if not any(skirt.tree.find_nearest(p, 0.045)[0] is not None for p in knee):
                raise ValueError(f"Frame {frame}: {panel.name} flares away from the skirt")
        tassel = arm.pose.bones["Fringe." + side]
        if tassel.tail.z >= tassel.head.z:
            raise ValueError(f"Frame {frame}: {tassel.name} points upwards")


def objects(*names):
    meshes = [obj for name in names for obj in bpy.data.collections[name].objects if obj.type == "MESH"]
    if not meshes:
        raise ValueError(f"Missing meshes in {names}")
    return meshes


def check_sleeve(obj, graph):
    # One continuous panel, open only at the armlet and along the hem.
    bm = bmesh.new()
    try:
        bm.from_mesh(obj.data)
        bm.verts.ensure_lookup_table()
        if any(not (e.is_boundary or e.is_contiguous) for e in bm.edges):
            raise ValueError(f"{obj.name}: loose or inconsistent seam")
        boundaries = {e for e in bm.edges if e.is_boundary}
        seen = set()
        stack = [bm.verts[0]] if bm.verts else []
        while stack:
            vertex = stack.pop()
            if vertex in seen:
                continue
            seen.add(vertex)
            stack.extend(e.other_vert(vertex) for e in vertex.link_edges)
        if len(seen) != len(bm.verts):
            raise ValueError(f"{obj.name}: disconnected panel")
        openings = []
        while boundaries:
            edge = boundaries.pop()
            first, vertex = edge.verts
            loop = [first.index]
            while vertex != first:
                loop.append(vertex.index)
                following = [e for e in vertex.link_edges if e in boundaries]
                if len(following) != 1:
                    raise ValueError(f"{obj.name}: split edge at {vertex.index}")
                edge = following[0]
                boundaries.remove(edge)
                vertex = edge.other_vert(vertex)
            openings.append(loop)
        if len(openings) != 2:
            raise ValueError(f"{obj.name}: expected two openings, got {len(openings)}")
        if any(len(vertex.groups) > 4 for vertex in obj.data.vertices):
            raise ValueError(f"{obj.name}: more than four joint weights on a stitch")
        band, edge = sorted(openings, key=len)
        return obj, band, edge, Surface(obj, graph).points[edge]
    finally:
        bm.free()


def forearm_radii(obj, matrix):
    # Bone-local Y runs from elbow to wrist. Compare the same skin vertices in both poses.
    points = np.empty((len(obj.data.vertices), 3), "f")
    obj.data.vertices.foreach_get("co", points.ravel())
    local = np.asarray(matrix.inverted() @ obj.matrix_world)
    x, y, z = (points @ local[:3, :3].T + local[:3, 3]).T
    return y, np.hypot(x, z)


def check_forearms(frame, arm):
    graph = bpy.context.evaluated_depsgraph_get()
    for side in ("L", "R"):
        obj = bpy.data.objects["Neck to wrist · " + side]
        bone = arm.pose.bones["Forearm." + side]
        y, rest = forearm_radii(obj, arm.matrix_world @ bone.bone.matrix_local)
        _, posed = forearm_radii(obj.evaluated_get(graph), arm.matrix_world @ bone.matrix)
        # Exclude the bending joints at either end of the shaft.
        middle = np.flatnonzero((y > 0.25 * bone.length) & (y < 0.75 * bone.length))
        if np.any(posed[middle] < 0.95 * rest[middle]):
            raise ValueError(f"Frame {frame}: {bone.name} collapses under twist")


def check_profiles(scene, arm):
    # A front view can hide the corner of a smile cutting through the cheek.
    pair = (bpy.data.objects["Head"], bpy.data.objects["Smile"])
    turn = pair[1].data.shape_keys.key_blocks["Profile"]
    camera = scene.camera
    original = camera.matrix_world.copy()
    try:
        for frame in (201, 307, 329, 350, 451, 481):
            scene.frame_set(frame)
            across = (arm.matrix_world @ arm.pose.bones["Head"].matrix).col[0].xyz.normalized()
            for side in (-1, 1):
                camera.rotation_euler = (side * across).to_track_quat("Z", "Y").to_euler()
                check(frame, [pair], arm)
                if abs(turn.value - side) > 0.0001:
                    raise ValueError(f"Frame {frame}: expected profile {side}, got {turn.value}")
    finally:
        camera.matrix_world = original


def check_footwork(arm):
    """Pose the lower controls independently of the baked hand performance."""
    pose = arm.pose.bones
    shoes = objects("Shoes")
    legs = objects("Legs")
    wrap = bpy.data.objects["Open train"]
    pairs = [
        (wrap, wrap),
        *((leg, leg) for leg in legs),
        *product(legs, objects("Silk", "Torso")),
        *product(objects("Back hair", "Underlayer"), objects("Tail")),
        *product(
            objects("Skirt"),
            legs + shoes + objects("Shoe ornaments", "Anklets", "Garter", "Girdle pendants"),
        ),
    ]
    for ob in legs + objects("Skirt", "Hem knots"):
        if any(len(v.groups) > 4 for v in ob.data.vertices):
            raise ValueError(f"{ob.name}: more than four weights per vertex")

    def place(name, offset, angles):
        bone = pose[name]
        axes = bone.bone.matrix_local.to_3x3()
        rotation = Euler(np.radians(angles)).to_matrix()
        location = axes.inverted() @ Vector(offset) * 0.001
        bone.matrix_basis = Matrix.Translation(location) @ (axes.inverted() @ rotation @ axes).to_4x4()

    controls = ("Hips", "Spine", "Chest", "FootIK.L", "FootIK.R", "ToeRoll.R")
    original = {name: pose[name].matrix_basis.copy() for name in controls}
    try:
        for name, shift, tilt, foot, roll in (
            ("Bow", (10, 63, -76), (11, 0, 2), None, 0),
            ("Crouch", (0, 73, -130), (5, 0, 1), None, 0),
            ("Heel rise", (32, -63, -34), (0, 3, 1), None, 18),
            ("Right step", (30, -73, -34), (2, 4, 11), ("R", (-16, -243, 34), (11, 0, -13)), 0),
            ("Left step", (-38, -73, -54), (3, -3, -9), ("L", (16, -140, 37), (5, 0, 8)), 0),
            ("Turn", (25, -48, -24), (0, 0, 21), ("R", (8, -70, 5), (0, 0, 39)), 0),
        ):
            for control in controls:
                pose[control].matrix_basis = Matrix.Identity(4)
            place("Hips", shift, tilt)
            if name == "Bow":
                place("Spine", (0, 0, 0), (18, -6, 5))
                place("Chest", (0, 0, 0), (12, 2, 2))
            elif name == "Turn":
                place("Spine", (0, 0, 0), (0, -4, 16))
                place("Chest", (0, 0, 0), (2, 0, 14))
            if foot:
                side, position, turn = foot
                place("FootIK." + side, position, turn)
            pose["ToeRoll.R"].rotation_euler.x = np.radians(roll)
            bpy.context.view_layer.update()
            graph = bpy.context.evaluated_depsgraph_get()
            for side in ("L", "R"):
                ankle = pose["Foot." + side].head
                if (ankle - pose["AnkleTarget." + side].head).length > 0.0002:
                    raise ValueError(f"{name}: {side} ankle missed its target")
                hip = pose["Thigh." + side].head
                bend = pose["Shin." + side].head - hip
                axis = (ankle - hip).normalized()
                if (bend - axis * bend.dot(axis)).dot(pose["KneePole." + side].head - hip) <= 0:
                    raise ValueError(f"{name}: {side} knee bent away from its pole")
            for shoe in shoes:
                if not shoe.name.startswith(("Heel", "Outsole")):
                    continue
                floor = Surface(shoe, graph).points[:, 2].min()
                side = shoe.parent_bone[-1]
                raised = (foot and side == foot[0]) or (
                    roll and side == "R" and shoe.name.startswith("Heel")
                )
                if (raised and floor < 0.002) or (not raised and abs(floor) > 0.0005):
                    raise ValueError(f"{name}: {shoe.name} is {floor * 1000:.2f} mm from floor")
            check(82, pairs, arm, posture=name)
            print(f"Checked {name}", flush=True)
    finally:
        for control, matrix in original.items():
            pose[control].matrix_basis = matrix
        bpy.context.view_layer.update()


def verify(scene):
    sleeves = objects("Sleeves", "Sleeve knots")
    panels = [o for o in sleeves if o.name.startswith("Water sleeve.")]
    if len(panels) != 2:
        raise ValueError("Expected one sleeve panel on each arm")
    scene.frame_set(82)
    graph = bpy.context.evaluated_depsgraph_get()
    seams = [check_sleeve(panel, graph) for panel in panels]
    skirt = objects("Skirt")
    locks = objects("Fringe", "Back hair", "Underlayer")
    hair = locks + objects("Hair")
    lashes = [o for o in objects("Eyelids") if o.name.startswith(("Upper lash", "Wing"))]
    head = bpy.data.objects["Head"]
    ribbons = [o for o in objects("Pearl knot") if o.name.startswith("Ivory weave")]
    hands = objects("Hands")
    bracelets = objects("Bracelets")
    # The band sits on the wrist. Only the loose links must clear the palm.
    charms = [o for o in bracelets if o.parent_bone.startswith("Charm")]
    pendants = objects("Sleeve pendants", "Girdle pendants")
    pairs = [
        *((o, o) for o in panels + hands),
        tuple(panels),
        *product(
            [o for o in hands if o.vertex_groups.get("Wrist.L")],
            [o for o in hands if o.vertex_groups.get("Wrist.R")],
        ),
        *product(hands + bracelets, hair + objects("Face", "Torso", "Bodice embroidery") + skirt),
        *product(objects("Arms"), skirt + objects("Sash", "Girdle pendants")),
        *product(sleeves, objects("Arms", "Hands", "Silk", "Torso", "Sash") + skirt),
        *product(sleeves, bracelets + pendants),
        *product(objects("Sleeve pendants"), objects("Arms", "Silk", "Torso", "Bodice embroidery")),
        *product(hands + bracelets, pendants),
        *product(hands, charms),
        *product(hands, objects("Silk", "Sash")),
        *product(objects("Tassel"), hair + objects("Ears")),
        *product(objects("Ears"), locks),
        *product(lashes, locks),
        *((o, o) for o in lashes if o.name.startswith("Wing")),
        *((head, o) for o in [*lashes, bpy.data.objects["Smile"]]),
        *product(ribbons, hair),
        *product(objects("Parting"), objects("Horns")),
        *product(skirt + sleeves + objects("Back hair", "Underlayer"), objects("Tail")),
        *product(objects("Wings"), sleeves + objects("Arms", "Hands", "Tail")),
        *product(locks, sleeves + objects("Arms", "Wings", "Silk")),
    ]
    arm = next(o for o in scene.objects if o.type == "ARMATURE")
    check_footwork(arm)
    check_profiles(scene, arm)
    keyframes = {scene.frame_start, scene.frame_end, *(marker.frame for marker in scene.timeline_markers)}
    frames = range(scene.frame_start, scene.frame_end + 1) if "--all" in sys.argv else sorted(keyframes)
    for frame in frames:
        check(frame, pairs, arm, seams)
        check_forearms(frame, arm)
        if frame % 50 == 0:
            print(f"Checked frame {frame}", flush=True)
    print(f"Checked {len(frames)} poses")


if __name__ == "__main__":
    scene = bpy.context.scene
    start = scene.frame_current
    try:
        verify(scene)
    finally:
        scene.frame_set(start)
