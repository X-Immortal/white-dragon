"""Stage the gesture from the supporting hip to the raised palm and the fall of the silk."""

import numpy as np
from attention import glance
from binding import DIGITS, ELBOW, FLIP, HAND, SIDES, UP, WRIST, Joint
from movement import LOWER, UPPER, axes, between, curve, rot, swing
from performance import TIMES, damped, pendulum, secondary, transforms
from stance import HIP, MM

from mesh import smooth, unit

CUFF_POSITION = 0.57
HAND_SIZE = 1.105
HEAD_SIZE = 1.097
PIN_SHIFT = np.array([-51, 0, 95])
FOREARM = unit(FLIP @ LOWER)
TURN = 2 * np.outer(FOREARM, FOREARM) - np.eye(3)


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
    for name in ("Charm.R", "CharmSilk.R"):
        j = joints[name]
        pivot = FLIP @ WRIST
        j.head = pivot + TURN @ (j.head - pivot)
        j.tip = pivot + TURN @ (j.tip - pivot)
    for side, mirror in SIDES:
        pivot = mirror @ (ELBOW + CUFF_POSITION * LOWER)
        joints["Cuff." + side] = Joint("Forearm." + side, pivot, pivot - UP * 144)
    # A pivot below the elbow lets the gathered silk rise and move forward.
    pivot = ELBOW + np.array([0, -364, 242]) / MM
    joints["Fold.L"] = Joint("Sleeve.L", pivot, pivot + UP * 128)


def pose_arm(f, side, clavicle, elbow, reach, direction, normal, roll):
    # Send roll down the radius; only the residual flexion belongs to the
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


def pose_fingers(f, side, fingers):
    basis = FLIP @ HAND if side == "R" else HAND
    for name, (base, bend, spread) in zip(DIGITS, fingers, strict=True):
        thumb = name == "Thumb"
        for i, angles in enumerate(
            ((base, 8 if thumb else 0, spread), (bend, 0, 0), (0.52 * bend, 0, 0)), 1
        ):
            f[f"{name}.{i}.{side}"] = basis @ rot(*angles) @ basis.T


def rest_hand(f, t):
    # Release the cloth before the other elbow lifts. On the return, the
    # index finds the edge first and the other fingers follow.
    yaw, shrug, out, forward, sweep, drop, depth = curve(
        t,
        (0, 11, 4, 83, 72, 152, -66, 94),
        (1.26, 11, 4, 83, 72, 152, -66, 94),
        (1.62, 9, 4, 89, 68, 142, -62, 111),
        (2.12, 4, 3, 108, 18, 115, -75, 146),
        (2.66, 2, 2, 112, -5, 103, -82, 149),
        (3.8, 2.5, 1.6, 111, -2, 103, -84, 150),
        (5.45, 2, 2, 112, -5, 103, -82, 149),
        (6.95, 3.5, 2.6, 109, -1, 99, -79, 150),
        (7.88, 3, 1.5, 112, -6, 102, -85, 153),
        (8.52, 4, 3, 109, 10, 108, -82, 156),
        (9.13, 10, 4, 91, 64, 140, -62, 118),
        (9.68, 11, 4, 83, 72, 152, -66, 94),
        (10, 11, 4, 83, 72, 152, -66, 94),
    )
    at_waist = between(t, 1.32, 2.62, 8.59, 9.57)
    loosen = between(t, 1.25, 1.64, 1.82, 2.36) + between(t, 8.44, 9.05, 9.28, 9.75)
    forward -= 6 * at_waist
    pose_arm(
        f,
        "R",
        rot(y=yaw, z=shrug),
        [-out, -171 + 15 * at_waist, forward],
        [sweep + 4 * at_waist, drop, depth - 13 * at_waist],
        [
            99 - 16 * at_waist,
            -20 - 46 * at_waist,
            -15 + 16 * at_waist + 11 * loosen - 5 * between(t, 5.88, 6.46, 7.07, 7.78),
        ],
        [-10 - 12 * at_waist, -43 + 27 * at_waist, -94 + 5 * at_waist],
        -10 + 3 * at_waist,
    )
    pose_fingers(
        f,
        "R",
        [
            (6 - 3 * loosen, 12 - 4 * loosen, -1),
            (9 - 4 * loosen, 16 - 4 * loosen, 0),
            (13 - 4 * loosen, 18 - 4 * loosen, 1),
            (18 - 3 * loosen, 22 - 3 * loosen, 3),
            (4, 9, -10),
        ],
    )


def lift(f, t):
    # Shoulder and elbow anticipate the wrist. Each reach vector starts at
    # the elbow, so the forearm follows an arc of constant length.
    yaw, shrug, x, forward, dx, dy, dz = curve(
        t,
        (0, -10, -4, 48, 36, 6, -92, 178),
        (1.50, -10, -4, 48, 36, 6, -92, 178),
        (1.77, -11, -3, 53, 45, 6, -83, 181),
        (2.12, -12, -1, 64, 67, -13, -12, 197),
        (2.51, -10, 2, 71, 80, -59, 111, 148),
        (2.87, -5, 5, 65, 85, -82, 165, 78),
        (3.11, -4, 6, 62, 86, -82, 174, 69),
        (3.39, -4, 6, 62, 86, -82, 174, 69),
        (3.64, -4, 6, 62, 86, -82, 174, 69),
        (3.80, -4.2, 5.85, 62, 86, -81, 173, 72),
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
        (9.04, -11, -3, 57, 50, 18, -51, 189),
        (9.42, -10, -4, 48, 36, 5, -94, 177),
        (9.7, -10, -4, 48, 36, 6, -92, 178),
        (10, -10, -4, 48, 36, 6, -92, 178),
    )
    palm = curve(
        t,
        (0, -19, -87, 64, -70, 9, -72),
        (1.59, -19, -87, 64, -70, 9, -72),
        (1.93, -28, -67, 76, -84, -11, -63),
        (2.24, -61, 18, 74, -81, -24, -58),
        (2.60, -71, 83, 17, -76, -32, -58),
        (2.95, -66, 82, -52, -65, -44, -65),
        (3.12, -68, 71, -67, -66, -45, -63),
        (3.52, -68, 71, -67, -66, -45, -63),
        (3.72, -68, 71, -67, -66, -45, -63),
        (3.83, -65, 78, -60, -67, -45, -63),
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
        (9.03, 1, -61, 88, -87, -6, -46),
        (9.38, -24, -88, 60, -67, 11, -73),
        (9.7, -19, -87, 64, -70, 9, -72),
        (10, -19, -87, 64, -70, 9, -72),
    )
    roll = curve(
        t,
        (0, 11),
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
        (9.65, 11),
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
    rest = np.array([(8, 16, 2), (12, 21, 0), (17, 26, -1), (22, 32, -5), (9, 14, -14)])
    muse = np.array([(5, 12, 7), (28, 47, 0), (38, 57, -3), (45, 60, -6), (6, 19, -4)])
    open_hand = np.array([(14, 11, 8), (16, 10, 0), (23, 17, -1), (31, 21, -7), (6, 13, 4)])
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
    # The cuff rises toward the chain when the elbow closes. The tassel
    # slips inward onto the fold instead of disappearing inside the sleeve.
    for f in frames:
        upper = f["Chest"] @ f["Clavicle.L"] @ f["Arm.L"]
        lower = upper @ f["Forearm.L"]
        rise = unit(lower @ LOWER)[1]
        lifted = smooth(-0.2, 0.64, rise)
        tucked = smooth(0.68, 0.84, rise)
        parent = upper
        for name in ("Chain.L", "Fringe.L"):
            joint = joints[name]
            axis = joint.tip - joint.head
            direction = unit(parent @ f[name] @ axis)
            moved = (
                direction + lifted * np.array([-0.73, 0.17, 0.28]) + np.array([-0.1, 0.84, -0.37]) * tucked
            )
            absolute = swing(axis, moved)
            f[name] = parent.T @ absolute
            parent = absolute


def wrist_tassel(frames, joints):
    # The bead hangs under the resting hand, clear of the little finger.
    poses = np.array([transforms(f, joints, ["Radius.R"])["Radius.R"] for f in frames])
    start = joints["Charm.R"]
    supports = (poses @ [*start.head, 1])[:, :3]
    parent = poses[:, :3, :3]
    for name, damping in (("Charm.R", 8.3), ("CharmSilk.R", 6.7)):
        link = joints[name]
        line = link.tip - link.head
        bias = np.array([-0.27, 0, 0.21]) if name == "Charm.R" else 0
        turns = np.array(
            [swing(line, unit(v + bias)) for v in pendulum(supports, np.linalg.norm(line), damping)]
        )
        for f, m in zip(frames, parent.transpose(0, 2, 1) @ turns, strict=True):
            f[name] = m
        supports = supports + turns @ line
        parent = turns


def arrange(frames, joints):
    head_angles = np.array([glance(t) for t in TIMES])
    for f, t, head in zip(frames, TIMES, head_angles, strict=True):
        rest_hand(f, t)
        lift(f, t)
        f["Root"] = rot(y=16.8)
        lean = smooth(4.1, 5.18, t) * smooth(6.65, 5.7, t)
        resting = 1 - between(t, 1.4, 2.53, 8.81, 9.7)
        f["Head"] = rot(*head)
        for i in range(1, 6):
            key = f"Tail.{i}"
            f[key] = FLIP @ f[key] @ FLIP
        f["Chest"] = rot(
            x=0.85 * np.sin(t * 1.85) + 2.1 * lean,
            y=1.65 * np.sin(t * 1.1) + 4.7 * lean + 2.4 * resting,
            z=-1.5 + 1.45 * np.cos(t * 1.85) - lean - 1.75 * resting,
        )
    secondary(frames, joints, nod=head_angles)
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
            lead.append(upper @ mirror @ UPPER)
        inertia = np.asarray(lead) - np.array(list(damped(lead, 9.8, 0.67)))
        lag = np.array(list(damped(inertia, 9.6, 0.77)))
        for f, t, drag in zip(frames, TIMES, lag, strict=True):
            upper = f["Chest"] @ f["Clavicle." + side] @ f[arm]
            release = 1 - between(t, 1.8, 2.85, 8.29, 9.29) if side == "L" else 0
            fall = rot(
                -3.4 + 5 * release + 0.014 * drag[2] + 0.6 * np.sin(1.8 * t),
                0,
                -0.022 * drag[0] + 1.1 * np.sin(t * 1.7) + 5.5 * release,
            )
            f["Sleeve." + side] = upper.T @ fall
            # The high point of the wide opening rides on the forearm without
            # following pronation of the palm. Keep its local Z along the arm.
            lower = upper @ f[forearm]
            direction = lower @ mirror @ LOWER
            f["Cuff." + side] = lower.T @ swing([0, 0, 1], direction)
            if side == "L":
                flexion = -unit(upper @ UPPER) @ unit(direction)
                f["Fold.L"] = rot(13.1 * smooth(0.31, 0.62, flexion))
            f["Train." + side] = rot(
                -2.6 * release + 0.017 * drag[2] + 0.72 * np.sin(1.8 * t - 0.52),
                1.25 * np.sin(1.6 * t),
                -0.028 * drag[0] + 1.8 * np.sin(1.95 * t - 1.1) + 5 * release,
            )
