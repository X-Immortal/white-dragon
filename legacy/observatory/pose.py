"""Stage the gesture from the shoulders to the raised palm and the fall of the silk."""

import numpy as np
from attention import glance
from binding import DIGITS, ELBOW, FLIP, HAND, SIDES, UP, WRIST, Joint
from hands import section_axes
from mathutils import Matrix, Quaternion
from movement import LOWER, UPPER, axes, between, curve, rot, swing
from performance import TIMES, damped, pendulum, secondary, transforms
from stance import BRACELET_SHIFT, ELBOW_SHIFT, HIP, MM, WRIST_SHIFT

from mesh import smooth, unit

SLEEVE_ORIGIN = ELBOW + ELBOW_SHIFT
CUFF_OFFSET = 0.57 * LOWER
TWIST_STEPS = 8
THUMB_AXES = [section_axes(np.array(DIGITS["Thumb"]), i, True)[0] for i in (1, 2)]
HAND_SIZE = 1.105
HEAD_SIZE = 1.097
PIN_SHIFT = np.array([-4, -12, 43])
# Set the clasp on the outer edge, where the tassel can hang past the palm.
BRACELET = axes(FLIP @ LOWER, [0, 0, 1])
TURN = BRACELET @ rot(y=108) @ BRACELET.T


def add_controls(joints):
    for name, j in joints.items():
        part = name.split(".")[0]
        if part in DIGITS or part == "Wrist":
            pivot = WRIST if name.endswith(".L") else FLIP @ WRIST
            j.head = pivot + HAND_SIZE * (j.head - pivot)
            j.tip = pivot + HAND_SIZE * (j.tip - pivot)
        if part in {"Ear", "Bangs", "Lock", "Pendant", "Tassel", "Crest"}:
            j.head = j.head * HEAD_SIZE
            j.tip = j.tip * HEAD_SIZE
        if name.startswith("Tail.") or name in ("Pendant", "Tassel"):
            j.head = FLIP @ j.head
            j.tip = FLIP @ j.tip
        if name.startswith("Tail."):
            j.head += HIP / MM
            j.tip += HIP / MM
        if name in ("Pendant", "Tassel"):
            j.head = j.head + PIN_SHIFT
            j.tip = j.tip + PIN_SHIFT
    # The nape turns with the head above the two wing roots. Only the
    # exposed ends continue past the last bend of the heavy underlayer.
    joints["Nape"] = Joint("Chest", joints["Head"].head.copy(), np.array([0, -527, -346]))
    joints["Curl"] = Joint("Ends", np.array([0, -1250, -519]), np.array([0, -1770, -634]))
    for name in ("Charm.R", "CharmSilk.R"):
        j = joints[name]
        pivot = FLIP @ WRIST
        j.head = pivot + TURN @ (j.head - pivot)
        j.tip = pivot + TURN @ (j.tip - pivot)
    for side, mirror in SIDES:
        pivot = joints["Wing." + side].head.copy()
        joints["Mantle." + side] = Joint("Chest", pivot, pivot + [0, -483, -314])
        # The short locks swing from the temples. The collar and wing
        # support the long curls, leaving their lower sections free.
        depth = 84 if side == "L" else -174
        joints["Wisp." + side] = Joint(
            "Head", mirror @ [221, 120, depth] * HEAD_SIZE, mirror @ [427, -78, depth] * HEAD_SIZE
        )
        joints["LockTip." + side] = Joint(
            "Chest", mirror @ [185, -139, 142] * HEAD_SIZE, mirror @ [204, -393, 211] * HEAD_SIZE
        )
        pivot = mirror @ [488, -745, -308] * HEAD_SIZE
        joints["SideWave." + side] = Joint("Chest", mirror @ [286, -166, -147] * HEAD_SIZE, pivot)
        joints["WaveTip." + side] = Joint(
            "SideWave." + side, pivot, mirror @ [592, -1330, -326] * HEAD_SIZE
        )
        elbow = mirror @ ELBOW_SHIFT
        wrist = mirror @ WRIST_SHIFT
        joints["Arm." + side].tip += elbow
        for name in ("Forearm", "Radius"):
            j = joints[name + "." + side]
            j.head += elbow
            j.tip += wrist
        forearm = joints["Forearm." + side]
        step = (forearm.tip - forearm.head) / TWIST_STEPS
        for i in range(1, TWIST_STEPS):
            start = forearm.head + i * step
            joints[f"Twist.{i}.{side}"] = Joint("Forearm." + side, start, start + step)
        for name, j in joints.items():
            if not name.endswith("." + side):
                continue
            part = name.split(".")[0]
            if part in DIGITS or part == "Wrist":
                j.head += wrist
                j.tip += wrist
            if part in {"Charm", "CharmSilk"}:
                j.head += mirror @ BRACELET_SHIFT
                j.tip += mirror @ BRACELET_SHIFT
        sleeve = joints["Sleeve." + side]
        train = joints["Train." + side]
        sleeve.head += elbow
        train.tip += elbow
        if side == "L":
            # A fixed-length link runs from the back fold to the front of the bell.
            sleeve.tip = sleeve.head + np.array([0, -142, -84]) / MM
            train.head = sleeve.head + np.array([54, -213, 98]) / MM
            joints["Gather.L"] = Joint("Sleeve.L", sleeve.tip, train.head)
            train.parent = "Gather.L"
            crease = sleeve.head + np.array([0, 0, -44]) / MM
            joints["Pleat.L"] = Joint("Sleeve.L", crease, crease - 260 * UP)
        else:
            sleeve.tip = train.head = sleeve.head + np.array([0, -210, 0]) / MM

        pivot = mirror @ (SLEEVE_ORIGIN + CUFF_OFFSET if side == "L" else SLEEVE_ORIGIN)
        joints["Cuff." + side] = Joint("Forearm." + side, pivot, pivot - UP * 144)
    # A pivot below the elbow lets the gathered silk rise and move forward.
    pivot = SLEEVE_ORIGIN + np.array([0, -364, 242]) / MM
    joints["Fold.L"] = Joint("Sleeve.L", pivot, pivot + UP * 128)


def pose_arm(f, side, clavicle, elbow, reach, direction, normal, roll):
    # Send roll down the radius. Only the residual flexion belongs to the
    # wrist. The bracelet and thumb then turn together inside a loose cuff.
    mirror = FLIP if side == "R" else np.eye(3)
    arm = swing(mirror @ UPPER, elbow)
    forearm = swing(arm @ mirror @ LOWER, reach) @ arm
    hand = mirror @ axes(mirror @ direction, mirror @ normal) @ rot(y=roll) @ HAND.T @ mirror
    radius = swing(hand @ mirror @ LOWER, reach) @ hand
    f["Clavicle." + side] = clavicle
    f["Arm." + side] = clavicle.T @ arm
    f["Forearm." + side] = arm.T @ forearm
    f["Radius." + side] = forearm.T @ radius
    f["Wrist." + side] = radius.T @ hand
    # Keep adjacent skin influences close in angle even with the palm turned fully up.
    twist = Matrix(f["Radius." + side]).to_quaternion()
    for i in range(1, TWIST_STEPS):
        f[f"Twist.{i}.{side}"] = np.array(Quaternion().slerp(twist, i / TWIST_STEPS).to_matrix())


def pose_fingers(f, side, fingers):
    basis = FLIP @ HAND if side == "R" else HAND
    for name, (base, bend, spread) in zip(DIGITS, fingers, strict=True):
        thumb = name == "Thumb"
        f[f"{name}.1.{side}"] = basis @ rot(base, 8 if thumb else 0, spread) @ basis.T
        # The thumb pad faces across the palm. Follow its two sculpted flexion axes.
        for i, angle in enumerate((bend, 0.52 * bend), 2):
            if thumb:
                flex = np.array(Quaternion(THUMB_AXES[i - 2], np.deg2rad(angle)).to_matrix())
            else:
                flex = rot(x=angle)
            f[f"{name}.{i}.{side}"] = basis @ flex @ basis.T


def rest_hand(f, t):
    # The free arm hangs from the shoulder. A small backswing follows the
    # turn of the ribs, then the hand follows the elbow on the way down.
    reach = between(t, 1.62, 3.12, 3.95, 5.31)
    offer = between(t, 4.23, 5.53, 6.58, 8.32)
    release = between(t, 7.83, 8.56, 8.85, 9.69)
    shift = reach - 0.54 * offer + 0.76 * release
    follow = curve(
        t,
        (0, 0, 0, 0),
        (1.58, 0, 0, 0),
        (2.90, -12, 8, -8),
        (3.54, -8, 6, -6),
        (4.89, 13, -4, 6),
        (5.75, 9, -2, 5),
        (6.95, 5, 0, 3),
        (7.91, 3, 2, 1),
        (8.77, -10, 6, -6),
        (9.47, 3, -1, 1),
        (10, 0, 0, 0),
    )
    forward, out, turn = follow
    pose_arm(
        f,
        "R",
        rot(y=5 - 2 * shift, z=5.5 + shift),
        [-53 - 1.5 * shift, -180, -19 - 2 * shift],
        [-34 - 0.4 * out - 6 * offer, -184, 48 + 0.25 * forward],
        [-12 + 0.14 * out, -100, 10 + 0.23 * forward],
        [90, 0, -54 + turn],
        -2 + turn,
    )
    fingers = []
    for i, (base, bend, spread) in enumerate(
        ((5, 13, 4), (8, 18, 0), (14, 22, -1), (19, 28, -4), (7, 15, -13))
    ):
        at = t - 0.036 * i
        flex = between(at, 2, 2.97, 3.76, 4.94) - between(at, 4.94, 5.8, 6.64, 7.79)
        curl = 3 * flex + 4 * between(at, 7.94, 8.83, 8.97, 9.79)
        fingers.append((base + curl, bend + curl, spread))
    pose_fingers(f, "R", fingers)


def lift(f, t):
    # Shoulder and elbow anticipate the wrist. Each reach vector starts at
    # the elbow, so the forearm follows an arc of constant length.
    yaw, shrug, x, forward, dx, dy, dz = curve(
        t,
        (0, -5, -6, 46, -7, 14, -184, 89),
        (0.74, -4.5, -6.5, 46, -8, 15, -184, 87),
        (1.38, -5, -5.5, 48, -2, 15, -180, 93),
        (1.72, -8, -3, 58, 24, 22, -135, 151),
        (1.96, -11, -2, 64, 52, 7, -64, 184),
        (2.12, -12, -1, 64, 67, -13, -12, 197),
        (2.51, -10, 2, 71, 80, -59, 111, 148),
        (2.87, -5, 5, 64, 78, -82, 166, 69),
        (3.11, -4, 9, 54, 78, -91, 174, 48.5),
        (3.39, -4, 9, 54, 78, -91, 174, 48.5),
        (3.64, -4, 9, 54, 78, -91, 174, 48.5),
        (3.80, -4.2, 8.6, 55, 78, -90, 173, 51),
        (3.99, -5, 5, 64, 85, -65, 152, 107),
        (4.40, -10, 0, 69, 77, -23, 96, 171),
        (4.78, -10, -1, 58, 78, 10, 82, 177),
        (5.15, -9, 0, 48, 85, 34, 115, 156),
        (5.48, -8, 1, 41, 89, 39, 129, 145),
        (5.98, -8, 0, 44, 88, 34, 123, 153),
        (6.78, -9, 1, 50, 91, 9, 140, 137),
        (7.54, -11, 2, 49, 92, -14, 146, 133),
        (7.99, -12, 2, 48, 92, 3, 148, 131),
        (8.32, -11, 1, 57, 89, 29, 132, 145),
        (8.67, -10, -1, 66, 71, 37, 59, 186),
        (9.04, -9, -2, 59, 45, 24, -59, 187),
        (9.31, -7, -4, 54, 12, 22, -153, 133),
        (9.64, -4.5, -6.5, 46, -7, 15, -184, 85),
        (10, -5, -6, 46, -7, 14, -184, 89),
    )
    palm = curve(
        t,
        (0, 5, -100, 18, -85, 0, -67),
        (0.88, 6, -100, 17, -85, 0, -68),
        (1.43, 5, -98, 18, -86, 0, -65),
        (1.70, 10, -79, 45, -91, -3, -39),
        (1.93, -19, -45, 82, -87, -7, -52),
        (2.24, -61, 18, 74, -81, -24, -58),
        (2.60, -71, 83, 17, -76, -32, -58),
        (2.95, -62, 87, -55, -63, -60, -50),
        (3.12, -64, 94, -72, -60, -71, -38),
        (3.52, -64, 94, -72, -60, -71, -38),
        (3.72, -64, 94, -72, -60, -71, -38),
        (3.83, -62, 87, -52, -65, -59, -48),
        (3.99, -66, 73, -23, -78, -35, -46),
        (4.28, -41, 47, 61, -79, 2, -42),
        (4.65, -4, 15, 103, -69, 63, -2),
        (5.10, 52, 9, 82, -49, 89, 14),
        (5.48, 66, 13, 68, -42, 92, 14),
        (6.04, 59, 8, 74, -44, 88, 10),
        (6.84, 32, 17, 90, -41, 88, -8),
        (7.64, 19, 23, 93, -23, 98, -15),
        (8.13, 49, 17, 82, -13, 96, 0),
        (8.41, 61, 2, 76, -37, 87, 4),
        (8.68, 33, 6, 94, -85, 49, -18),
        (9.03, 26, -28, 94, -75, 39, 10),
        (9.32, 12, -78, 49, -90, 5, -27),
        (9.71, 6, -100, 17, -85, 0, -66),
        (10, 5, -100, 18, -85, 0, -67),
    )
    roll = curve(
        t,
        (0, 3),
        (1.4, 3),
        (1.86, 12),
        (2.36, -9),
        (2.84, -20),
        (3.4, -28),
        (3.85, -27),
        (4.36, -7),
        (4.84, 1),
        (5.43, 8),
        (6.5, 3),
        (8.18, 8),
        (8.52, -8),
        (8.86, -7),
        (9.18, 8),
        (9.65, 3),
    )[0]
    pose_arm(
        f,
        "L",
        rot(y=yaw, z=shrug),
        [x, -180 + 1.7 * (shrug + 4), forward],
        [dx, dy, dz],
        palm[:3],
        palm[3:],
        roll,
    )
    rest = np.array([(4, 12, 5), (7, 18, 0), (13, 23, -1), (20, 29, -5), (6, 14, -12)])
    muse = np.array([(17, 12, 6), (39, 57, 1), (44, 61, -1), (49, 64, -4), (11, 15, -9)])
    open_hand = np.array([(10, 9, 6), (13, 9, 0), (17, 14, -1), (23, 17, -5), (8, 10, -4)])
    # Let the index lead by a few frames. The little finger opens last.
    fingers = []
    for i, delay in enumerate((0, 0.043, 0.089, 0.12, 0.057)):
        touch = between(t, 1.84 + delay, 2.85 + delay, 3.79 + delay, 4.75 + delay)
        offer = between(t, 4.16 + delay, 5.26 + delay, 8.28 + delay, 9.24 + delay)
        curl = between(t, 3.76 + delay, 4.36 + delay, 4.57 + delay, 5.15 + delay)
        release = between(t, 7.73 + delay, 8.14 + delay, 8.24 + delay, 8.62 + delay)
        hand = rest[i] + touch * (muse[i] - rest[i]) + offer * (open_hand[i] - rest[i])
        hand = hand + np.array([9, 12, -3]) * curl - np.array([7, 5, -3]) * release
        fingers.append(hand)
    pose_fingers(f, "L", fingers)


def sleeve_tassel(frames, joints):
    # The closing arm brings the cuff under the chain. Slide the link
    # towards the bodice, leaving the tassel free to swing from its end.
    chain = joints["Chain.L"]
    axis = chain.tip - chain.head
    for f in frames:
        upper = f["Chest"] @ f["Clavicle.L"] @ f["Arm.L"]
        lower = upper @ f["Forearm.L"]
        reach = unit(lower @ LOWER)
        lift = smooth(-0.19, 0.45, reach[1])
        tuck = smooth(0.44, 0.8, reach[1]) * smooth(0.1, -0.27, reach[0])
        direction = unit(upper @ f["Chain.L"] @ axis)
        direction += lift * np.array([-0.08, -0.14, -0.12]) + tuck * np.array([-0.78, 0.12, -0.08])
        f["Chain.L"] = upper.T @ swing(axis, direction)


def wrist_tassel(frames, joints):
    # Let both links swing against the back of the hand as the wrist flexes.
    poses = [transforms(f, joints, ["Wrist.R"]) for f in frames]
    radius = np.array([p["Radius.R"] for p in poses])
    back = np.array([p["Wrist.R"][:3, :3] for p in poses]) @ (FLIP @ -HAND[:, 2])
    supports = (radius @ [*joints["Charm.R"].head, 1])[:, :3]
    parent = radius[:, :3, :3]
    for name, damping, limit in (("Charm.R", 8.3, 0.13), ("CharmSilk.R", 6.7, -0.08)):
        link = joints[name]
        line = link.tip - link.head
        stops = [(normal, limit) for normal in back]
        motion = pendulum(supports, np.linalg.norm(line), damping, stops)
        turns = np.array([swing(line, direction) for direction in motion])
        for f, m in zip(frames, parent.transpose(0, 2, 1) @ turns, strict=True):
            f[name] = m
        supports = supports + turns @ line
        parent = turns


def hair_motion(frames, head_angles):
    # Leave the short fringe closest to the head. On the outer wave
    # the second bend carries the motion below the wing a little later.
    def lag(frequency, drag):
        return np.array(list(damped(head_angles, frequency, drag))) - head_angles

    fringe = lag(21, 0.51)
    locks = lag(14, 0.46)
    tips = lag(10, 0.42)
    ends = lag(7.5, 0.49)
    wisps = lag(5.8, 0.53)
    for i, f in enumerate(frames):
        lean, yaw, bank = head_angles[i]
        pitch, turn, tilt = locks[i]
        dip, sweep, roll = tips[i]
        curl, trail, sway = ends[i]
        f["Nape"] = rot(
            0.16 * (lean + pitch),
            0.34 * yaw + 0.4 * turn,
            0.26 * (bank + tilt) - 0.12 * turn,
        )
        bow, flick, twist = wisps[i] - ends[i]
        f["Curl"] = rot(0.24 * bow, 0, -0.84 * flick + 0.56 * twist)
        f["Bangs"] = rot(0.32 * fringe[i, 0], 0, 0.96 * fringe[i, 1] - 0.57 * fringe[i, 2]) @ f["Bangs"]
        f["Crest"] = rot(0.76 * pitch, 0, -1.24 * turn + 0.74 * tilt) @ f["Crest"]
        f["Hair"] = rot(0.16 * dip, 0.09 * yaw, -0.21 * sweep + 0.13 * roll) @ f["Hair"]
        f["Ends"] = rot(0.19 * curl, 0, 0.69 * (sweep - trail) + 0.41 * (sway - roll)) @ f["Ends"]
        for side, k in (("L", 1), ("R", -1)):
            # The outside of the mantle slides over the inner locks. Only
            # the inward turn of the spar carries through to this layer.
            fold = np.degrees(np.arcsin(-f["Wing." + side][2, 0]))
            f["Mantle." + side] = rot(y=0.42 * fold)
            # The knot on her right takes up some of the slack.
            free = 1 if k == 1 else 0.78
            f["Wisp." + side] = rot(0.5 * pitch, 0.8 * turn, 0.74 * tilt + k * 0.54 * pitch)
            name = "Lock." + side
            f[name] = rot(0.37 * pitch, 0, free * (0.83 * turn + 0.36 * tilt)) @ f[name]
            f["LockTip." + side] = rot(0.52 * dip, 0, free * (1.26 * sweep + 0.76 * roll + k * 0.34 * dip))
            f["SideWave." + side] = rot(
                0.11 * dip,
                0,
                -0.33 * sweep + 0.19 * roll + k * (0.11 * dip + 0.45 * np.sin(2.4 * TIMES[i])),
            )
            f["WaveTip." + side] = rot(
                0.16 * curl, 0, 0.74 * (sweep - trail) + 0.45 * (sway - roll) + k * 0.13 * curl
            )


def arrange(frames, joints):
    head_angles = np.array([glance(t) for t in TIMES])
    for f, t, head in zip(frames, TIMES, head_angles, strict=True):
        rest_hand(f, t)
        lift(f, t)
        f["Root"] = rot(y=11.5)
        lean = between(t, 4.1, 5.18, 5.7, 6.65)
        resting = 1 - between(t, 1.4, 2.53, 8.81, 9.7)
        f["Head"] = rot(*head)
        for i in range(1, 6):
            key = f"Tail.{i}"
            f[key] = FLIP @ f[key] @ FLIP
        f["Chest"] = rot(
            x=-1.15 + 0.52 * np.sin(t * 1.85) + 0.9 * lean,
            y=1.3 * np.sin(t * 1.1) + 3.6 * lean + 1.1 * resting,
            z=-0.68 + 0.67 * np.cos(t * 1.85) - 0.6 * lean - 0.3 * resting,
        )
    secondary(frames, joints, nod=head_angles)
    hair_motion(frames, head_angles)
    # The pendant slides outside the long curl when she inclines her head.
    for f, t in zip(frames, TIMES, strict=True):
        parent = f["Chest"] @ f["Head"]
        turn = rot(z=-15 * between(t, 4.12, 4.78, 5.78, 6.55))
        f["Pendant"] = parent.T @ turn @ parent @ f["Pendant"]
    wrist_tassel(frames, joints)
    sleeve_tassel(frames, joints)
    for side, mirror in SIDES:
        arm = "Arm." + side
        forearm = "Forearm." + side
        lead = []
        for f in frames:
            upper = f["Chest"] @ f["Clavicle." + side] @ f[arm]
            lead.append(upper @ mirror @ (UPPER + ELBOW_SHIFT))
        inertia = np.asarray(lead) - np.array(list(damped(lead, 9.8, 0.67)))
        lag = np.array(list(damped(inertia, 9.6, 0.77)))
        for f, t, drag in zip(frames, TIMES, lag, strict=True):
            upper = f["Chest"] @ f["Clavicle." + side] @ f[arm]
            release = 1 - between(t, 1.5, 2.74, 8.28, 9.55) if side == "L" else 0
            fall = rot(
                -3.4 + 5 * release + 0.011 * drag[2] + 0.23 * np.sin(1.8 * t),
                0,
                -0.015 * drag[0] + 0.32 * np.sin(t * 1.7) + 5.5 * release,
            )
            if side == "R":
                fall = rot(x=10.8, z=-9.5) @ fall
            else:
                fall = rot(x=8.4 * release, y=12 * release, z=10.5 * release) @ fall
            f["Sleeve." + side] = upper.T @ fall
            # Each opening follows the forearm from its own cutting angle.
            # Keep the silk independent of pronation at the wrist.
            lower = upper @ f[forearm]
            direction = lower @ mirror @ LOWER
            guide = [0, 0, 1] if side == "L" else [0, -184, 68]
            f["Cuff." + side] = lower.T @ swing(guide, direction)
            if side == "L":
                flexion = -unit(upper @ UPPER) @ unit(direction)
                # Gather the inner panel as the arm returns alongside the waist.
                f["Cuff.L"] = f["Cuff.L"] @ rot(z=4.5 * release)
                f["Fold.L"] = rot(13.1 * smooth(0.31, 0.62, flexion), z=-8 * release)
                bend = smooth(0.33, 0.68, flexion)
                # The opening takes up the long panel as the forearm rises.
                rise = smooth(-0.89, 0.91, unit(direction)[1])
                f["Gather.L"] = rot(-52 * rise - bend, 12 * rise, 9 * bend)
                f["Pleat.L"] = rot(x=16 * rise)
                # Roll the hem clear of the skirt as the palm turns up.
                pitch, roll, spread = 6.5 - 8.9 * release, 30 * (1 - release), -3.5 - 7.5 * release
            else:
                pitch, roll, spread = 0, 0, 8.4
            f["Train." + side] = rot(
                pitch + 0.013 * drag[2] + 0.31 * np.sin(1.8 * t - 0.52),
                roll + 0.6 * np.sin(1.6 * t),
                spread - 0.017 * drag[0] + 0.48 * np.sin(1.95 * t - 1.1),
            )
            if side == "L":
                # The lower cloth hangs from the moving end of the link.
                f["Train.L"] = f["Gather.L"].T @ f["Train.L"]
