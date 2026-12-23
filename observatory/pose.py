"""A relaxed waist-level hand and two cloth anchors per arm."""

import numpy as np
from binding import DIGITS, ELBOW, FLIP, HAND, SIDES, UP, WRIST, Joint
from exposures import HEAD
from movement import rot, swing
from performance import TIMES, damped, pendulum, secondary, transforms

from mesh import smooth, unit

CUFF_POSITION = 0.44
HAND_SIZE = 1.105
HEAD_SIZE = 1.097
PIN_SHIFT = np.array([-51, 0, 95])
FOREARM = unit(FLIP @ (WRIST - ELBOW))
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
        if name in ("Pendant", "Tassel"):
            j.head = j.head + PIN_SHIFT
            j.tip = j.tip + PIN_SHIFT
    for name in ("Charm.R", "CharmSilk.R"):
        j = joints[name]
        pivot = FLIP @ WRIST
        j.head = pivot + TURN @ (j.head - pivot)
        j.tip = pivot + TURN @ (j.tip - pivot)
    for side, mirror in SIDES:
        pivot = mirror @ (ELBOW + CUFF_POSITION * (WRIST - ELBOW))
        joints["Cuff." + side] = Joint("Forearm." + side, pivot, pivot - UP * 144)


def rest_hand(f, t):
    # Let the elbow lead the free hand across the waist. Keep the back of
    # the hand visible, with a little flex in the metacarpals and the wrist.
    shoulder = f["Clavicle.R"] = rot(z=10) @ f["Clavicle.R"]
    upper = shoulder @ f["Arm.R"]
    forearm = upper @ f["Forearm.R"]
    target = [-102 + 3 * np.sin(t * 2.4), -211, 3 + 3 * np.sin(t * 1.7)]
    upper = swing(upper @ [-201, -488, -56], target) @ upper
    hinge = swing(forearm @ [-270, -478, -7], [95, -64 + 3 * np.sin(2 * t), 182])
    forearm = hinge @ forearm
    direction = unit([83, -72, 14])
    across = unit(np.cross(direction, [0, 0, 1]))
    edge = unit(0.95 * across + 0.31 * np.cross(direction, across))
    hand = np.column_stack((edge, direction, np.cross(direction, edge))) @ HAND.T @ FLIP
    radius = swing(hand @ FOREARM, forearm @ FOREARM) @ hand
    f["Arm.R"] = shoulder.T @ upper
    f["Forearm.R"] = upper.T @ forearm
    f["Radius.R"] = forearm.T @ radius
    f["Wrist.R"] = radius.T @ hand
    # A relaxed cascade across the sash, led by the index finger.
    f["Thumb.1.R"] = FLIP @ HAND @ rot(23, 1, -19) @ HAND.T @ FLIP
    for finger, x, z in (("Index", 5, -13), ("Middle", 9, -14), ("Ring", 14, -15), ("Little", 16, -15)):
        for i, (bend, fan) in enumerate(((x, z), (1.12 * x, -5), (0.61 * x, -4)), 1):
            f[f"{finger}.{i}.R"] = FLIP @ HAND @ rot(bend, 0, fan) @ HAND.T @ FLIP


def lift(f, t):
    # On the way to rest, bring the palm forward so the sleeve can descend
    # from the elbow without swinging around the fingers.
    shoulder = f["Clavicle.L"]
    upper = shoulder @ f["Arm.L"]
    forearm = upper @ f["Forearm.L"]
    u = upper @ [201, -488, -56]
    v = forearm @ (WRIST - ELBOW)
    down = smooth(-50, -315, v[1])
    # After the breath, the elbow leads the descent in front of the sash.
    # The palm follows, leaving room for the train to settle beside the hip.
    elbow = max(down, smooth(8.44, 9.065, t))
    wrist = max(down, smooth(8.79, 9.38, t))
    inward = smooth(386, 178, u[0]) * smooth(170, 360, v[1])
    tucked = smooth(234, 56, u[0])
    adjust = swing(u, u + inward * np.array([-52, -17, 0]) + tucked * np.array([202, 0, 99]))
    upper = adjust @ upper
    u = adjust @ u
    v1 = v + inward * np.array([-54, 2, 33]) - tucked * np.array([110, 0, 0])
    forearm = swing(v, v1) @ forearm
    v = v1
    upper = swing(u, u + elbow * (np.array([281, -417, 141]) - u)) @ upper
    forearm = swing(v, v + wrist * (np.array([168, -188, 480]) - v)) @ forearm
    # A small curl at the fingers leaves the centre of the palm open.
    raise_fingers = smooth(206, 341, v[1]) * smooth(491, 400, v[1])
    for digit, bend in (("Index", 7), ("Middle", 9), ("Ring", 13), ("Little", 17), ("Thumb", 6)):
        f[digit + ".1.L"] = f[digit + ".1.L"] @ HAND @ rot(bend * raise_fingers) @ HAND.T
    f["Arm.L"] = shoulder.T @ upper
    f["Forearm.L"] = upper.T @ forearm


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
        f["Head"] = rot(*(head + lean * np.array([-1.4, -12, -11])))
        for i in range(1, 6):
            key = f"Tail.{i}"
            f[key] = FLIP @ f[key] @ FLIP
        f["Chest"] = rot(x=0.8 * np.sin(t * 1.85), z=0.46 * np.cos(t * 1.85))
    secondary(frames, joints)
    wrist_tassel(frames, joints)
    for side, mirror in SIDES:
        arm = "Arm." + side
        forearm = "Forearm." + side
        lead = []
        for f in frames:
            upper = f["Chest"] @ f["Clavicle." + side] @ f[arm]
            lead.append(upper @ mirror @ [201, -488, -56])
        inertia = np.asarray(lead) - np.array(list(damped(lead, 9.8, 0.67)))
        lag = np.array(list(damped(inertia, 9.6, 0.77)))
        for f, t, drag in zip(frames, TIMES, lag, strict=True):
            upper = f["Chest"] @ f["Clavicle." + side] @ f[arm]
            fall = rot(
                -3.4 + 0.014 * drag[2] + 0.6 * np.sin(1.8 * t), 0, -0.022 * drag[0] + 1.1 * np.sin(t * 1.7)
            )
            f["Sleeve." + side] = upper.T @ fall
            f["Cuff." + side] = (upper @ f[forearm]).T @ fall
            f["Train." + side] = rot(
                0.017 * drag[2] + 0.72 * np.sin(1.8 * t - 0.52),
                1.25 * np.sin(1.6 * t),
                -0.028 * drag[0] + 1.8 * np.sin(1.95 * t - 1.1),
            )
