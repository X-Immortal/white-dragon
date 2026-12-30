"""Check the White Dragon rig and costume in the active Blender scene."""

import sys
from functools import cached_property
from itertools import product

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector
from mathutils.bvhtree import BVHTree

# Tail opening on the back of the skirt in armature rest space, in metres.
TAIL_ROOT = (0.0, 0.06192, 0.88308)
TAIL_OPENING_RADIUS = 0.10322


def source_name(item: bpy.types.ID) -> str:
    # Each action scene overrides the same character. Blender numbers local copies.
    return item.override_library.reference.name if item.override_library else item.name


class Character:
    def __init__(self, scene: bpy.types.Scene):
        rigs = [
            obj
            for obj in scene.objects
            if obj.type == "ARMATURE" and "Hips" in obj.pose.bones and "FootIK.L" in obj.pose.bones
        ]
        if len(rigs) != 1:
            raise ValueError(f"{scene.name}: expected one White Dragon rig, found {len(rigs)}")
        self.arm = rigs[0]
        self.parts = {
            source_name(obj): obj for obj in scene.objects if obj.parent == self.arm and obj.type == "MESH"
        }
        self.collections = {source_name(c): c for c in scene.collection.children_recursive}

    def objects(self, *names: str) -> list[bpy.types.Object]:
        meshes = []
        for name in names:
            collection = self.collections.get(name)
            if collection is None:
                raise ValueError(f"Missing character collection {name}")
            group = [o for o in collection.objects if o.parent == self.arm and o.type == "MESH"]
            if not group:
                raise ValueError(f"Missing character meshes in {name}")
            meshes.extend(group)
        return meshes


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


def check_contacts(character: Character, pairs, label: str):
    graph = bpy.context.evaluated_depsgraph_get()
    surfaces = {}
    for a, b in pairs:
        for obj in (a, b):
            if obj not in surfaces:
                surfaces[obj] = Surface(obj, graph)
        surface = surfaces[a]
        hits = surface.overlaps(surfaces[b])
        if not hits:
            continue
        # Check lashes and lips against the skin under the inverted outline.
        if a == character.parts["Head"] and all(
            surface.faces[i].max() >= len(a.data.vertices) for i, _ in hits
        ):
            continue
        if a == character.parts["Open train"] and b.name in character.collections["Tail"].objects:
            # The train has an opening around the first tail segment. Test in the
            # rig's rest coordinates so the opening follows the pelvis.
            arm = character.arm
            hips = arm.pose.bones["Hips"]
            to_rest = np.asarray(hips.bone.matrix_local @ (arm.matrix_world @ hips.matrix).inverted())
            centers = surface.points[surface.faces[[i for i, _ in hits]]].mean(axis=1)
            rest = centers @ to_rest[:3, :3].T + to_rest[:3, 3]
            if np.all(np.linalg.norm(rest - TAIL_ROOT, axis=1) < TAIL_OPENING_RADIUS):
                continue
        raise ValueError(f"{label}: {a.name} touches {b.name}")
    return surfaces


def check_sleeves(character: Character, frame: int, seams, surfaces):
    # The lip must stay close to the arm all the way around, even as
    # the shoulder rolls. The back of the clasp rests on the satin.
    for panel, rim, opening, rest in seams:
        side = source_name(panel)[-1]
        skin = surfaces[character.parts["Neck to wrist · " + side]]
        silk = surfaces[panel]
        # Follow the same stitches through the arm bend, including both lips and the hem.
        edge = silk.points[opening]
        ratio = edge_length(edge) / edge_length(rest)
        if abs(ratio - 1) > 0.035:
            raise ValueError(f"Frame {frame}: {panel.name} edge length changed by {ratio - 1:+.1%}")
        clasp = surfaces[character.parts["Armlet fastener · " + side]]
        if any(skin.tree.find_nearest(p, 0.0012)[0] is None for p in silk.points[rim]):
            raise ValueError(f"Frame {frame}: {panel.name} lifts off the arm")
        if not any(silk.tree.find_nearest(p, 0.001)[0] is not None for p in clasp.points):
            raise ValueError(f"Frame {frame}: loose fastening on {panel.name}")
        tassel = character.arm.pose.bones["Fringe." + side]
        if tassel.tail.z >= tassel.head.z:
            raise ValueError(f"Frame {frame}: {tassel.name} points upwards")


def check_observatory_sleeves(character: Character, frame: int, beat: str, seams, surfaces):
    for panel, _, opening, rest in seams:
        edge = surfaces[panel].points[opening]
        if source_name(panel) == "Water sleeve.L" and beat in {"Consider", "Guiding star", "Exhale"}:
            lift = edge[:, 2].min() - rest[:, 2].min()
            if lift < 0.15:
                raise ValueError(f"Frame {frame}: {panel.name} hem rose only {lift * 100:.1f} cm")
        if beat in {"At ease", "Settle"}:
            # At knee height a resting sleeve should hang close to the skirt.
            skirt = surfaces[character.parts["Open train"]]
            knee = edge[np.abs(edge[:, 2] - 0.50) < 0.03]
            if not any(skirt.tree.find_nearest(p, 0.045)[0] is not None for p in knee):
                raise ValueError(f"Frame {frame}: {panel.name} flares away from the skirt")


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


def check_forearms(frame: int, character: Character):
    arm = character.arm
    graph = bpy.context.evaluated_depsgraph_get()
    for side in ("L", "R"):
        obj = character.parts["Neck to wrist · " + side]
        bone = arm.pose.bones["Forearm." + side]
        y, rest = forearm_radii(obj, arm.matrix_world @ bone.bone.matrix_local)
        _, posed = forearm_radii(obj.evaluated_get(graph), arm.matrix_world @ bone.matrix)
        # Exclude the bending joints at either end of the shaft.
        middle = np.flatnonzero((y > 0.25 * bone.length) & (y < 0.75 * bone.length))
        if np.any(posed[middle] < 0.95 * rest[middle]):
            raise ValueError(f"Frame {frame}: {bone.name} collapses under twist")


def check_profiles(scene: bpy.types.Scene, character: Character, markers: dict[str, int]):
    arm = character.arm
    # A front view can hide the corner of a smile cutting through the cheek.
    pair = (character.parts["Head"], character.parts["Smile"])
    turn = pair[1].data.shape_keys.key_blocks["Profile"]
    camera = scene.camera
    original = camera.rotation_euler.copy()
    try:
        star, exhale = markers["Guiding star"], markers["Exhale"]
        for frame in (markers["Consider"], star - 22, star, star + 21, exhale - 30, exhale):
            if not scene.frame_start <= frame <= scene.frame_end:
                continue
            scene.frame_set(frame)
            across = (arm.matrix_world @ arm.pose.bones["Head"].matrix).col[0].xyz.normalized()
            for side in (-1, 1):
                camera.rotation_euler = (side * across).to_track_quat("Z", "Y").to_euler()
                bpy.context.view_layer.update()
                check_contacts(character, [pair], f"Frame {frame}")
                if abs(turn.value - side) > 0.0001:
                    raise ValueError(f"Frame {frame}: expected profile {side}, got {turn.value}")
    finally:
        camera.rotation_euler = original


def check_footwork(character: Character):
    """Pose the lower controls independently of the baked hand performance."""
    pose = character.arm.pose.bones
    objects = character.objects
    shoes = objects("Shoes")
    legs = objects("Legs")
    wrap = character.parts["Open train"]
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
            check_contacts(character, pairs, name)
            print(f"Checked {name}", flush=True)
    finally:
        for control, matrix in original.items():
            pose[control].matrix_basis = matrix
        bpy.context.view_layer.update()


def collision_pairs(character: Character, panels):
    objects = character.objects
    sleeves = objects("Sleeves", "Sleeve knots")
    skirt = objects("Skirt")
    locks = objects("Fringe", "Back hair", "Underlayer")
    hair = locks + objects("Hair")
    lashes = [o for o in objects("Eyelids") if o.name.startswith(("Upper lash", "Wing"))]
    head = character.parts["Head"]
    ribbons = [o for o in objects("Pearl knot") if o.name.startswith("Ivory weave")]
    hands = objects("Hands")
    bracelets = objects("Bracelets")
    # The band sits on the wrist. Only the loose links must clear the palm.
    charms = [o for o in bracelets if o.parent_bone.startswith("Charm")]
    pendants = objects("Sleeve pendants", "Girdle pendants")
    return [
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
        *((head, o) for o in [*lashes, character.parts["Smile"]]),
        *product(ribbons, hair),
        *product(objects("Parting"), objects("Horns")),
        *product(skirt + sleeves + objects("Back hair", "Underlayer"), objects("Tail")),
        *product(objects("Wings"), sleeves + objects("Arms", "Hands", "Tail")),
        *product(locks, sleeves + objects("Arms", "Wings", "Silk")),
    ]


def check_pose(character: Character, frame: int, pairs, seams, beat: str | None):
    surfaces = check_contacts(character, pairs, f"Frame {frame}")
    check_forearms(frame, character)
    check_sleeves(character, frame, seams, surfaces)
    if beat:
        check_observatory_sleeves(character, frame, beat, seams, surfaces)


def verify(scene: bpy.types.Scene, all_frames: bool = False):
    character = Character(scene)
    markers = {m.name: m.frame for m in scene.timeline_markers}
    beats = ("At ease", "Consider", "Guiding star", "Exhale", "Settle")
    missing = [name for name in beats if name not in markers]
    animation = character.arm.animation_data
    action = animation.action if animation else None
    if missing and action and action.name == "Consider and lift the star":
        raise ValueError(f"{scene.name}: missing Observatory markers {', '.join(missing)}")
    observatory = not missing
    reference = markers["At ease"] if observatory else scene.frame_start
    print(f"Checking {scene.name} with sleeve reference frame {reference}", flush=True)
    scene.frame_set(reference)
    graph = bpy.context.evaluated_depsgraph_get()
    panels = [o for o in character.objects("Sleeves") if source_name(o).startswith("Water sleeve.")]
    if sorted(map(source_name, panels)) != ["Water sleeve.L", "Water sleeve.R"]:
        raise ValueError("Expected one sleeve panel on each arm")
    seams = [check_sleeve(panel, graph) for panel in panels]
    pairs = collision_pairs(character, panels)

    if observatory or (not action and scene.frame_start == scene.frame_end):
        check_footwork(character)
    if observatory:
        check_profiles(scene, character, markers)

    marked = {frame for frame in markers.values() if scene.frame_start <= frame <= scene.frame_end}
    if all_frames:
        frames = range(scene.frame_start, scene.frame_end + 1)
    else:
        frames = sorted({scene.frame_start, scene.frame_end, *marked})
    sleeve_beats = {markers[name]: name for name in beats} if observatory else {}
    for index, frame in enumerate(frames, 1):
        scene.frame_set(frame)
        check_pose(character, frame, pairs, seams, sleeve_beats.get(frame))
        if all_frames and index % 25 == 0:
            print(f"Checked frame {frame} ({index}/{len(frames)})", flush=True)
    print(f"Checked {len(frames)} poses" if len(frames) > 1 else "Checked 1 pose")


if __name__ == "__main__":
    scene = bpy.context.scene
    start = scene.frame_current
    subframe = scene.frame_subframe
    try:
        verify(scene, "--all" in sys.argv)
    finally:
        scene.frame_set(start, subframe=subframe)
