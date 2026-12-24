"""Stage the gesture from the supporting hip to the raised palm and the fall of the silk."""

import numpy as np
from binding import DIGITS, ELBOW, FLIP, HAND, SIDES, UP, WRIST, Joint
from exposures import HEAD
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


def rest_hand(f, t):
    # Let the elbow lead the free hand across the waist. Keep the back of
    # the hand visible, with a little flex in the metacarpals and the wrist.
    shoulder = f["Clavicle.R"] = rot(z=5) @ f["Clavicle.R"]
    upper = shoulder @ f["Arm.R"]
    forearm = upper @ f["Forearm.R"]
    curl = 1 - between(t, 3.91, 5.02, 5.94, 7.62)
    target = [-150 + 6 * np.sin(t * 1.45), -198, -18 + 7 * np.sin(t * 1.7)]
    upper = swing(upper @ FLIP @ UPPER, target) @ upper
    hinge = swing(forearm @ FLIP @ LOWER, [50 + 15 * curl, -59 + 6 * np.sin(t * 1.6) - 10 * curl, 152])
    forearm = hinge @ forearm
    direction = unit([89, -49 + 5 * np.sin(t * 1.7) - 9 * curl, 30])
    across = unit(np.cross(direction, [0, 0, 1]))
    edge = unit(0.996 * across + 0.074 * np.cross(direction, across))
    hand = np.column_stack((edge, direction, np.cross(direction, edge))) @ HAND.T @ FLIP
    radius = swing(hand @ FOREARM, forearm @ FOREARM) @ hand
    f["Arm.R"] = shoulder.T @ upper
    f["Forearm.R"] = upper.T @ forearm
    f["Radius.R"] = forearm.T @ radius
    f["Wrist.R"] = radius.T @ hand
    # A relaxed cascade across the sash, led by the index finger.
    f["Thumb.1.R"] = FLIP @ HAND @ rot(19, 4, -14) @ HAND.T @ FLIP
    for finger, x, z in (("Index", 9, -11), ("Middle", 12, -10), ("Ring", 15, -9), ("Little", 19, -7)):
        for i, (bend, fan) in enumerate(
            ((x + 1.7 * curl, z), (1.04 * x + 4 * curl, -16), (0.59 * x + 3 * curl, -6)), 1
        ):
            f[f"{finger}.{i}.R"] = FLIP @ HAND @ rot(bend, 0, fan) @ HAND.T @ FLIP


def lift(f, t):
    # Directions in chest space. The elbow starts the greeting, the wrist
    # leads the release. Leave air in the crook of the elbow throughout.
    shoulder = f["Clavicle.L"]
    upper = shoulder @ f["Arm.L"]
    forearm = upper @ f["Forearm.L"]
    elbow = curve(
        t,
        (0, 82, -171, 35),
        (1.52, 76, -166, 31),
        (2.07, 107, -150, 41),
        (2.68, 96, -143, 75),
        (3.31, 99, -144, 76),
        (4.14, 92, -147, 78),
        (4.66, 66, -164, 85),
        (5.17, 47, -168, 90),
        (5.72, 46, -168, 92),
        (6.41, 66, -160, 96),
        (7.04, 62, -159, 97),
        (7.9, 56, -141, 119),
        (8.45, 59, -150, 104),
        (8.85, 83, -156, 64),
        (9.53, 82, -171, 35),
    )
    reach = curve(
        t,
        (0, 61, -64, 178),
        (1.71, 60, -66, 176),
        (2.14, 71, -21, 174),
        (2.55, -8, 132, 146),
        (2.84, 6, 138, 140),
        (3.34, 11, 140, 140),
        (3.7, -11, 137, 142),
        (4.14, 14, 130, 145),
        (4.65, 20, 122, 152),
        (5.23, 7, 138, 144),
        (5.9, 8, 135, 147),
        (6.65, 0, 131, 150),
        (7.96, -35, 126, 149),
        (8.39, -26, 101, 159),
        (8.88, 45, 10, 182),
        (9.54, 61, -64, 178),
    )
    upper = swing(upper @ UPPER, elbow) @ upper
    forearm = swing(forearm @ LOWER, reach) @ forearm
    forward = forearm @ f["Radius.L"] @ f["Wrist.L"] @ HAND
    offer = between(t, 4.03, 5.28, 5.82, 7.1)
    lifted = between(t, 1.74, 2.54, 8.29, 9.46)
    direction = (1 - offer) * forward[:, 1] + offer * unit([53, 23, 66])
    normal = (1 - offer) * forward[:, 2] + offer * unit([-0.46, 0.94, 0.19])
    # Trace a smooth arc between facing the viewer and cupping the air.
    roll = between(t, 4, 4.38, 4.85, 5.2)
    direction = (1 - roll) * direction + roll * unit(
        curve(t, (4, 20, 81, 49), (4.35, 33, 72, 57), (4.74, 62, 46, 60), (5.2, 53, 23, 66))
    )
    normal = (1 - roll) * normal + roll * unit(
        curve(t, (4, -15, -45, 88), (4.38, -82, -26, 46), (4.72, -67, 72, 2), (5.2, -46, 94, 19))
    )
    direction = unit((1 - lifted) * unit([45, -88, 73]) + lifted * direction)
    normal = unit((1 - lifted) * unit([-0.85, -0.42, 0.25]) + lifted * normal)
    palm = axes(direction, normal) @ HAND.T
    radius = swing(palm @ LOWER, forearm @ LOWER) @ palm
    f["Radius.L"] = forearm.T @ radius
    f["Wrist.L"] = radius.T @ palm
    # Close the fingers progressively, keeping the centre of the palm open.
    for digit, bend, spread in (
        ("Index", 25, -4),
        ("Middle", 14, 1),
        ("Ring", 18, 0),
        ("Little", 23, -3),
        ("Thumb", 2, -5),
    ):
        arc = 0.42 * (1 - lifted) + offer
        f[digit + ".1.L"] = f[digit + ".1.L"] @ HAND @ rot(bend * arc, z=spread * offer) @ HAND.T
        f[digit + ".2.L"] = f[digit + ".2.L"] @ HAND @ rot(0.6 * bend * arc) @ HAND.T
    f["Thumb.1.L"] = f["Thumb.1.L"] @ HAND @ rot(0, 4 * offer, 22 * offer) @ HAND.T
    f["Arm.L"] = shoulder.T @ upper
    f["Forearm.L"] = upper.T @ forearm


def sleeve_tassel(frames, joints):
    # The cuff rises toward the chain when the elbow closes. The tassel
    # slips inward onto the fold instead of disappearing inside the sleeve.
    for f in frames:
        upper = f["Chest"] @ f["Clavicle.L"] @ f["Arm.L"]
        lower = upper @ f["Forearm.L"]
        lift = smooth(-0.2, 0.64, unit(lower @ LOWER)[1])
        parent = upper
        for name in ("Chain.L", "Fringe.L"):
            joint = joints[name]
            axis = joint.tip - joint.head
            direction = unit(parent @ f[name] @ axis)
            moved = direction + lift * np.array([-0.65, 0.18, 0.23])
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
    for f, t, head in zip(frames, TIMES, HEAD, strict=True):
        rest_hand(f, t)
        lift(f, t)
        f["Root"] = rot(y=16.8)
        lean = smooth(4.1, 5.18, t) * smooth(6.65, 5.7, t)
        resting = 1 - between(t, 1.4, 2.53, 8.81, 9.7)
        f["Head"] = rot(*(head + lean * np.array([1.5, -20, -11]) + resting * np.array([-1, 5, -3])))
        for i in range(1, 6):
            key = f"Tail.{i}"
            f[key] = FLIP @ f[key] @ FLIP
        f["Chest"] = rot(
            x=0.85 * np.sin(t * 1.85) + 2.1 * lean,
            y=1.65 * np.sin(t * 1.1) + 4.7 * lean + 2.4 * resting,
            z=-1.5 + 1.45 * np.cos(t * 1.85) - lean - 1.75 * resting,
        )
    secondary(frames, joints)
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
            f["Train." + side] = rot(
                -2.6 * release + 0.017 * drag[2] + 0.72 * np.sin(1.8 * t - 0.52),
                1.25 * np.sin(1.6 * t),
                -0.028 * drag[0] + 1.8 * np.sin(1.95 * t - 1.1) + 5 * release,
            )
