"""Two short steps, a forward lean and the recovery in the observatory costume.

Cues use zero-based frames at 30 fps. Curve rows give frame, then millimetres
for hip travel or degrees about the character's X, Y and Z axes.
"""

from math import radians, sin

import numpy as np
from mathutils import Euler, Matrix, Quaternion, Vector
from movement import between, curve, ease
from pose import pose_fingers
from rigging import TO_Z

FPS = 30
FRAME_COUNT = 192


def rot(x=0, y=0, z=0):
    return Euler((radians(x), radians(y), radians(z))).to_quaternion()


def bump(t, t0, h):
    return max(0.0, 1.0 - ((t - t0) / h) ** 2) ** 2


def scalar(t, *rows):
    return float(curve(t, *rows)[0])


def add(q, name, x=0, y=0, z=0):
    q[name] = rot(x, y, z) @ q[name]


def in_parent(q, parent, name, rotation):
    """Apply a character-space turn to a joint below a rotating parent."""
    q[name] = parent.inverted() @ rotation @ parent @ q[name]


def sample_left_arm(q, gesture, t):
    # Reuse the fitted sleeve, elbow and finger poses from the 60 fps
    # thinking gesture. Both sides of each crease move with the arm.
    first = int(t // 2) * 2
    for name, orientation in gesture[first].items():
        q[name] = orientation.slerp(gesture[first + 2][name], (t - first) * 0.5)


def torso(f):
    # Shoulders counter the turning pelvis as the weight crosses each foot.
    return curve(
        f,
        (0, -1.7, -2, -7),
        (6, -2, -2, -7),
        (12, 2, -1, 2),
        (18, 5.2, 2, 4),
        (24, 5, 2.6, -1),
        (30, 3.4, 1.8, -8),
        (34, 4, 1, -6.5),
        (40, 2.1, -1.8, 2.5),
        (45, 1.6, -2.2, 8),
        (49, 3, -1, 7.5),
        (55, 1, 0.2, 2),
        (61, 6.3, 2, 0),
        (73, 40, 5, 3),
        (78, 46, 6.2, 5),
        (86, 42, 4, 6),
        (94, 44, 2, 8),
        (105, 38, -3.2, 12),
        (116, 39, -3.8, 13),
        (122, 35, -2, 11),
        (129, 38, -2, 10),
        (142, 10, 1, 13),
        (149, -3.8, -1.5, 15),
        (155, -1.8, -3, 17),
        (168, 1, -1, 8),
        (180, -0.65, 1, 2),
        (192, 0, 0.5, 3),
    )


def head_turn(f):
    # Read below eye level, then look back up while still leaning in.
    return curve(
        f,
        (0, 1.2, -3, -12),
        (4, 1.7, -2, -12),
        (7, 2.2, -2, -9),
        (12, 7, 1, 11),
        (16, 5.4, 2, 13),
        (24, 3.5, 0.5, 9),
        (34, 5.2, 1, 7),
        (42, 3.6, -2, 9),
        (52, 5.7, -0.6, 10),
        (57, 8.1, 1, 8),
        (68, 21, 5, 9),
        (74, 25, 7, 12),
        (82, 20, 5.8, 14),
        (88, 21, 4.8, 17),
        (94, 19.4, 4.2, 18),
        (101, 12.5, -6, 21.5),
        (106, 9.2, -10.5, 23),
        (113, 10.3, -9, 22),
        (118, 8.5, -7, 23),
        (125, 12.4, -6.2, 24),
        (131, 5, -4, 22),
        (140, -2, 1, 22),
        (149, -3.8, 4, 26),
        (155, 2.2, 4, 29),
        (162, 1.4, 2, 24),
        (170, 3.2, -1, 13),
        (181, 2, -2, 10),
        (192, 2.5, -2, 11),
    )


def hip_travel(f):
    # Transfer onto the left leg before lifting the right heel.
    return curve(
        f,
        (0, -9, -3, -3),
        (6, -11, -2, -3.4),
        (10, -15, -1, -6),
        (14, 0, -9, -15),
        (19, 36, -32, -21),
        (24, 48, -68, -14),
        (27, 44, -104, -12),
        (31, 31, -160, -24),
        (34, 17, -214, -32),
        (37, -8, -251, -24),
        (42, -38, -295, -13),
        (45, -35, -326, -17),
        (49, -16, -363, -27),
        (52, 2, -381, -19),
        (57, 24, -396, -8),
        (62, 31, -398, -16),
        (71, 45, -363, -39),
        (77, 53, -362, -47),
        (86, 48, -368, -40),
        (95, 43, -363, -44),
        (106, 31, -364, -38),
        (116, 29, -364, -39),
        (124, 23, -361, -34),
        (130, 18, -362, -42),
        (142, -10, -390, -18),
        (149, -27, -400, -9),
        (156, -32, -389, -15),
        (168, -19, -384, -9),
        (181, -14, -385, -6),
        (192, -16, -385, -7),
    )


def hips(f):
    return curve(
        f,
        (0, 0, 1, 1),
        (12, 0.1, 0.5, 1.5),
        (21, 1, -2.3, 1),
        (28, 1.5, -2.4, 4),
        (34, 1.0, 0, 7),
        (40, 0.6, 2.7, 1),
        (46, 0.5, 2, -5.5),
        (51, 1, 0, -7),
        (60, 0.5, -2.5, -4),
        (77, 19, -3.5, -5.5),
        (91, 16, -3, -6.5),
        (110, 15.5, -1, -4),
        (130, 14, -1, -3),
        (145, -0.5, 1, 3),
        (155, 0, 2, 5),
        (176, 0, 1.2, 1),
        (192, 0, 1.5, 1),
    )


def arm_swing(f):
    # Upper arms rotate past the torso. Forearms continue after each reversal.
    return curve(
        f,
        (0, 3, 0),
        (11, 2, 0.2),
        (17, -0.1, 4),
        (24, -5, 10),
        (29, -8, 12),
        (33, -8, 11.2),
        (39, 3, 2),
        (44, 16.2, -9),
        (47, 17.6, -10),
        (52, 7, -6),
        (58, -6, 5),
        (64, -4, 12),
        (72, 0, 20),
        (78, 0, 24),
        (86, 0, 23),
        (95, 0, 24),
        (105, 0, 27),
        (119, 0, 25),
        (130, 0, 26),
        (141, 0, 15),
        (149, 0, 4),
        (157, 2, -5),
        (166, 6, -2),
        (175, 2.4, 1.8),
        (185, 3, 1),
        (192, 3, 1.5),
    )


def bend(f):
    return curve(
        f,
        (0, 1, -1),
        (13, -1, 0),
        (20, -3, 3),
        (26, -8, 4),
        (32, -6, 5),
        (36, -1, 2),
        (39, 5, -3),
        (44, 5, -8.5),
        (49, 3, -7),
        (53, -4, -3),
        (58, -4, 3),
        (63, 0, 1),
        (76, 0, -11),
        (87, 0, -10),
        (99, 0, -14),
        (110, 0, -12),
        (120, 0, -14),
        (135, 0, -11),
        (145, 0, -3),
        (152, 0, -7),
        (161, -2, -5),
        (169, 3, 0.3),
        (177, 0.2, 1),
        (192, 1, -1),
    )


def plant_feet(f, q, p, offset, axes):
    # Lift the trailing heel without sliding the planted toe.
    # Each step starts on the ball of the foot and ends on the heel.
    for side, sign, peel, lift, land, length, rise in [
        ("R", -1, 15, 20.8, 33, 374, 40),
        ("L", 1, 31, 37, 49, 386, 37),
    ]:
        n = "FootIK." + side
        swing = ease(f, lift, land)
        u = max(0.0, min(1.0, (f - lift) / (land - lift)))
        arc = (4 * u * (1 - u)) ** 2
        roll = (19 if side == "R" else 16) * between(
            f, peel, lift + 0.9, lift + 1, land - 2
        )
        pitch = -4.2 * bump(f, land, 4.5)
        dx = sign * (9 * arc - 13 * swing)
        # Allow for the bevel at each end of the sole as the pivot changes.
        height = (
            rise * arc * (1.12 - 0.24 * u)
            + 0.36 * bump(f, land, 4.5)
            + 0.15 * bump(f, peel + 3, 1.6)
        )
        p[n] = Vector((dx, -length * swing, height))
        q[n] = rot(pitch, 0, sign * (5.5 * arc + 2.1 * swing))
        toe = "ToeRoll." + side
        q[toe] = axes[toe] @ rot(roll) @ axes[toe].inverted()
        pole = "KneePole." + side
        p[pole] = Vector(
            (
                0.5 * dx + 0.25 * offset[0],
                -0.52 * length * swing + 0.48 * offset[1],
                offset[2] * 0.15,
            )
        )


def collar_fingers():
    fingers = {}
    # Ease the middle and ring finger towards each other. The little
    # finger hangs in a softer arc over the edge of the palm.
    pose_fingers(
        fingers,
        "L",
        [(18, 8, 1.7), (18, 7, -2.2), (15, 7, 2.5), (13, 12, 0.4), (0, 0, 0)],
    )
    return {
        name: Matrix(TO_Z @ value @ TO_Z.T).to_quaternion()
        for name, value in fingers.items()
        if not name.startswith("Thumb")
    }


AT_COLLAR = collar_fingers()


def bracelet(f, q, radius, bones):
    # Turn the short link around the wrist before letting the longer
    # silk tassel hang clear of the inside of the forearm.
    def span(name):
        return bones[name].tail_local - bones[name].head_local

    twist = radius @ span("Radius.L").normalized()
    pin = radius @ (bones["Charm.L"].head_local - bones["Wrist.L"].head_local)
    outward = (pin - twist * pin.dot(twist)).normalized()
    tangent = outward.cross(twist)
    reach = bump(f, 63, 9) + bump(f, 146, 9)
    sweep = 0.20 * bump(f, 76, 7) - 0.11 * bump(f, 85, 7) + 0.08 * bump(f, 95, 8)
    silk = (
        Vector((0.10 + sweep, -0.08 + 0.09 * sin(f * 0.32), -1)) + 1.4 * reach * tangent
    )
    align = between(f, 56, 66, 144, 154)
    if not align:
        return
    parent = prior = radius
    for name, direction, weight in (
        (
            "Charm.L",
            tangent + 0.17 * outward + 0.53 * reach * twist,
            between(f, 56, 67, 143, 154),
        ),
        ("CharmSilk.L", silk, between(f, 60, 70, 140, 151)),
    ):
        prior = prior @ q[name]
        line = span(name)
        if weight:
            turn = (prior @ line).rotation_difference(direction)
            prior = Quaternion().slerp(turn, weight) @ prior
        # Remove axial spin without changing where the next link starts.
        local = parent.inverted() @ prior
        neutral = line.rotation_difference(local @ line)
        q[name] = local.slerp(neutral, align)
        parent = parent @ q[name]


def gather_hand(f, q, chest, upper, curl, glance, bones):
    """Bring the palm near the bodice as the elbow folds inside the sleeve."""
    press = between(f, 64, 77, 124, 141)
    draw = rot(press, -4 * press, -2 * press)
    # The cuff and the elbow turn together. The palm stays aligned with
    # the bodice as the forearm turns underneath it.
    if press:
        for name in ("Forearm.L", "Sleeve.L"):
            in_parent(q, chest.inverted() @ upper, name, draw)
    radius = upper @ q["Forearm.L"] @ q["Radius.L"]
    bracelet(f, q, radius, bones)
    local = chest.inverted() @ radius
    wrist = rot(-32 * curl, -25 * curl, 11 * curl) @ draw.inverted()
    in_parent(q, local, "Wrist.L", wrist)
    thumb = rot(10.4 * press, 10 * press, -3 * press) @ rot(
        (-0.8 + 5 * glance) * curl, 0, -3 * curl
    )
    in_parent(q, local @ q["Wrist.L"], "Thumb.1.L", thumb)
    if press:
        in_parent(q, local, "Wrist.L", rot(20 * press, -19 * press, -21 * press))


def arms(f, q, gesture, chest, lean, swing, breath, bones):
    walk = between(f, 11, 24, 48, 60)
    rest = gesture[82]
    pitch, roll, yaw = torso(f)
    rightward = bump(f, 107, 15)
    hand = scalar(
        f,
        (0, 82),
        (48, 82),
        (52, 84),
        (56, 96),
        (62, 124),
        (69, 154),
        (76, 177),
        (82, 179),
        (90, 178),
        (97, 176),
        (108, 179),
        (121, 179),
        (130, 171),
        (137, 161),
        (143, 145),
        (150, 121),
        (158, 99),
        (165, 85),
        (172, 82),
        (192, 82),
    )
    hand = np.clip(hand, 82, 179)
    sample_left_arm(q, gesture, hand)
    raised = between(f, 51, 71, 142, 163)
    curl = between(f, 55, 76, 136, 160)
    up = arm_swing(f)
    elbow = bend(f)
    for idx, (side, sgn) in enumerate((("L", 1), ("R", -1))):
        suff = "." + side
        left = side == "L"
        reach = raised if left else 0
        upper = "Arm" + suff
        clav = "Clavicle" + suff
        lower = "Forearm" + suff
        sleeve = "Sleeve" + suff
        chain = "Train" + suff
        lift = 2.6 * bump(f, 14, 7) + 1.5 * bump(f, 54, 9) + 0.8 * breath
        add(q, clav, 0.3 * swing, -sgn * (0.4 * lift - 0.7 * walk), sgn * 1.5 * swing)
        arm_pitch = up[idx] + (pitch * 0.99 + 18.5) * reach
        spread = 2.8 * walk + 2.5 * bump(f, 55, 8) + 1.4 * bump(f, 158, 15)
        if left:
            spread += (
                2.65
                + 5.2 * bump(f, 45, 11)
                + 2.8 * bump(f, 147, 16)
                + 1.9 * bump(f, 165, 13)
                - bump(f, 27, 11)
            )
            open_arm = spread + 3.5 * curl
        else:
            spread += (
                1.2
                + 4.5 * bump(f, 30, 16)
                + 2.7 * bump(f, 45, 10)
                + 3.1 * bump(f, 60, 10)
            )
            open_arm = spread + 8.8 * lean + 1.9 * bump(f, 161, 15)
        turn = yaw * 0.76 + sgn * (2 * swing) - 4 * reach
        desired = rot(arm_pitch, roll * 0.42 - sgn * open_arm, turn)
        # Match the clasp to the humerus and the sleeve opening to the elbow.
        q[upper] = (chest @ q[clav]).inverted() @ desired @ q[clav] @ q[upper]
        axis = chest @ q[clav] @ q[upper]
        flex = elbow[idx]
        elbow_rotation = rot(flex, (1.5 * swing if left else -3 * lean))
        in_parent(q, axis, lower, elbow_rotation)
        angle = flex
        if left:
            angle -= 1.15 * curl
        in_parent(q, axis, sleeve, rot(angle, 1.5 * swing if left else -2.9 * lean, 0))
        # Let the wrist reverse direction after the elbow.
        wrist_roll = -sgn * (3 * swing + 0.9 * breath)
        wrist = "Wrist" + suff
        delay = arm_swing(f - 3)[idx] - up[idx]
        add(
            q,
            wrist,
            delay * 0.45 + (-26 * curl if left else 2 * lean),
            wrist_roll - 14 * reach,
            sgn * 1.2 * breath - 15 * reach,
        )
        if left:
            gather_hand(f, q, chest, axis, curl, rightward, bones)
        sleeve_axis = axis @ q[sleeve]
        if left:
            sleeve_axis = sleeve_axis @ q["Gather.L"]
        drag = arm_swing(f - 3.5)[idx] - up[idx]
        counter = (
            -arm_pitch * 0.55
            - angle * 0.63
            + drag * 0.4
            + (
                5 * bump(f, 30, 14)
                if not left
                else -(16.0 + 0.62 * max(0, pitch - 33)) * curl
            )
        )
        in_parent(
            q,
            sleeve_axis,
            chain,
            rot(
                counter,
                -sgn * (1.7 * walk + 1.3 * lean)
                + (-6.8 * curl if left else -2.4 * lean),
                0,
            ),
        )
        # Open the index first as the fingertips approach the collar.
        for i, digit in enumerate(("Index", "Middle", "Ring", "Little")):
            amount = (1 - reach) * (
                (i + 1) * 0.75
                + 2.8 * sgn * swing
                + 2.2 * bump(f - i * 0.6, 13, 7)
                + 0.72 * breath
                + 3.2 * lean
            )
            add(q, digit + ".1" + suff, amount, 0, 0)
            if left:
                uncurl = between(f, 50 + i, 65 + i, 143 + i, 161 + i)
                gather = between(f, 57 + i, 71 + i, 135 + i, 150 + i)
                for j in (1, 2, 3):
                    key = digit + "." + str(j) + suff
                    q[key] = q[key].slerp(
                        rest[key], uncurl * (0.82 - 0.04 * rightward + 0.035 * i)
                    )
                    q[key] = q[key].slerp(
                        AT_COLLAR[key], gather * (1 - 0.045 * rightward)
                    )


def follow(f, q, p, lean, swing, breath):
    pitch, _, yaw = torso(f)
    gaze = head_turn(f)
    rightward = bump(f, 107, 15)
    for idx, (side, sgn) in enumerate((("L", 1), ("R", -1))):
        suff = "." + side
        # Ribbons, wing edges and ear tips settle at different rates.
        flap = 2.8 * lean + 2.3 * bump(f, 16, 10) + 2 * bump(f, 145, 14)
        lag = torso(f - 3.0)[0] - pitch
        wave = 1.1 * sin(0.13 * f + sgn * 0.65)
        add(
            q,
            "Wing" + suff,
            -0.09 * pitch + 0.15 * lag,
            -sgn * (flap + 0.6 * wave),
            sgn * (-1.8 * lean + 0.5 * breath),
        )
        add(
            q,
            "Elbow" + suff,
            sgn * (wave + 0.25 * lag),
            sgn * flap * 0.77,
            sgn * 2.1 * rightward,
        )
        add(
            q,
            "Fan" + suff,
            sgn * (wave + 0.21 * lag),
            sgn * 2 * breath,
            sgn * 1.6 * lean,
        )
        flick = (
            bump(f, 10 + idx, 4)
            + bump(f, 109 + idx * 2, 4)
            - 0.55 * bump(f, 115 + idx * 2, 5)
        )
        add(
            q,
            "Ear" + suff,
            sgn * 1.7 * wave,
            sgn * (7 * flick - 1.7 * lean),
            sgn * 1.2 * wave,
        )
        add(q, "Lock" + suff, -0.12 * gaze[0] + 0.15 * lag, 0.73 * swing, 1.12 * breath)
        add(q, "Wisp" + suff, 0.22 * lag, 1.8 * swing, 1.9 * wave)
        add(q, "SideWave" + suff, -0.174 * pitch, 0, -sgn * 0.7 * swing)
        add(q, "WaveTip" + suff, 0.30 * lag - 0.51 * pitch, 1.9 * swing, 1.55 * wave)
        upper = arm_swing(f)[idx]
        lag_arm = arm_swing(f - 3.5)[idx] - upper
        add(q, "Fringe" + suff, -0.53 * (upper + bend(f)[idx]) + lag_arm * 0.3, wave, 0)
    drag = torso(f - 3.5)[0] - pitch
    trail = torso(f - 6)[0] - pitch
    diff = head_turn(f - 3)[2] - gaze[2]
    # The long curls settle below the wing roots after the torso stops.
    fall = between(f, 62, 83, 124, 148) + 0.085 * bump(f, 86, 7) - 0.04 * bump(f, 96, 7)
    add(q, "Nape", 0.04 * drag - 1.6 * fall, 0.14 * gaze[1], 0.28 * (gaze[2] - yaw))
    add(
        q,
        "Hair",
        0.12 * drag - 3.85 * fall + 0.8 * breath,
        2 * swing,
        0.33 * diff + 0.7 * breath,
    )
    add(
        q,
        "Ends",
        0.16 * trail - 8.8 * fall + 0.8 * breath,
        -2.6 * swing,
        0.26 * diff + 0.67 * breath,
    )
    add(q, "Curl", 0.26 * trail - 23 * fall, -2.3 * swing, -1.2 * breath)
    add(q, "Bangs", 0.17 * drag, 0.26 * breath, 0.23 * diff)
    add(
        q,
        "Crest",
        0.56 * drag + 1.9 * breath,
        0.56 * diff,
        2.4 * sin(0.17 * f) + 3.5 * swing,
    )
    add(q, "Pendant", -0.82 * gaze[0] + 0.38 * drag, 2 * breath, 0.47 * diff)
    add(q, "Tassel", -0.23 * gaze[0] + 0.21 * trail, 2 * sin(0.32 * f), 0.34 * diff)
    for i in range(1, 6):
        pause = f - 3 * i
        echo = hips(pause)[2] - hips(f)[2]
        trail = sin(0.096 * f - 0.72 * i)
        add(
            q,
            "Tail." + str(i),
            0.79 * i * trail - 0.14 * hips(pause)[0],
            0.9 * i * sin(f * 0.086 - 0.56 * i),
            0.28 * echo - (3.55 if i == 1 else 1.5) * sin(pause * 0.104),
        )
    # Sweep the tail away from the right sleeve during the backswing.
    wind = between(f, 3, 27, 36, 69)
    add(q, "Tail.1", 6 * wind, 0, -40 * wind - 7.5 * bump(f, 31, 12))
    add(q, "Tail.2", -2 * wind, 0, 19.5 * between(f, 7, 32, 42, 69))
    add(q, "Tail.4", 5.5 * between(f, 28, 43, 48, 69), 1.7 * lean, 3 * lean)
    add(q, "Tail.5", 9 * between(f, 36, 53, 59, 77), 3 * lean, 3 * lean)
    add(q, "Pendant", 0, 0, -14 * bump(f, 146, 15))
    p["SashSide.R"] = Vector((-6, -4, 0)) * (
        bump(f, 150, 12) + 0.78 * ease(f, 164, 186)
    )


def pose_at(f, rest, gesture, axes, bones):
    q = rest.copy()
    offset = hip_travel(f)
    p = {"Hips": Vector(offset)}
    plant_feet(f, q, p, offset, axes)
    pitch, roll, yaw = torso(f)
    gaze = head_turn(f)
    lean = between(f, 57, 78, 126, 151)
    swing = bump(f, 28, 12) - bump(f, 45, 12)
    breath = sin(f * 0.077 + 1.7)
    # Carry the bend through pelvis, spine, rib cage and neck.
    chest = rot(pitch + 0.48 * breath, roll, yaw)
    pelvis = rot(*hips(f))
    q["Hips"] = pelvis
    q["Spine"] = pelvis.inverted() @ pelvis.slerp(chest, 0.51)
    q["Chest"] = (pelvis @ q["Spine"]).inverted() @ chest
    head = rot(*gaze)
    split = chest.slerp(head, 0.41)
    q["Neck"] = chest.inverted() @ split
    q["Head"] = split.inverted() @ head

    arms(f, q, gesture, chest, lean, swing, breath, bones)
    follow(f, q, p, lean, swing, breath)
    rotations = {n: axes[n].inverted() @ r @ axes[n] for n, r in q.items()}
    locations = {n: axes[n].inverted() @ v * 0.001 for n, v in p.items()}
    return rotations, locations


def motion(scene, arm):
    """Sample the existing raised arm before replacing the original action."""
    bones = arm.pose.bones
    axes = {bone.name: bone.bone.matrix_local.to_quaternion() for bone in bones}

    def read(bone):
        a = axes[bone.name]
        return a @ bone.matrix_basis.to_quaternion() @ a.inverted()

    scene.frame_set(82)
    rest = {bone.name: read(bone) for bone in bones}
    shoulder = bones["Clavicle.L"]
    chain = [shoulder, *shoulder.children_recursive]
    gesture = {}
    for index in range(82, 181, 2):
        scene.frame_set(index)
        gesture[index] = {bone.name: read(bone) for bone in chain}
    scene.frame_set(82)
    return [
        pose_at(frame, rest, gesture, axes, arm.data.bones)
        for frame in range(FRAME_COUNT)
    ]
