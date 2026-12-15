"""Bake secondary motion after the eyes, torso, arm targets and fingers have been posed."""

from math import sin

import numpy as np
from binding import HAND, LEFT, SIDES, UP, Joint
from exposures import ARM, CHEST, FINGERS, HEAD
from movement import (
    FPS,
    LENGTH,
    between,
    bump,
    catch,
    curls,
    rot,
    solve_arm,
    swing,
    wave,
)

from mesh import unit

TIMES = np.arange(FPS * LENGTH) / FPS


def damped(goal, frequency, drag):
    x = np.array(goal[0], float)
    speed = x * 0
    dt = 1 / (4 * FPS)
    for target in goal:
        for _ in range(4):
            speed += (frequency**2 * (target - x) - 2 * drag * frequency * speed) * dt
            x += speed * dt
        yield x.copy()


def pendulum(anchors, length, friction):
    # A constrained bob in drawing units. Sample the support at 120 Hz and
    # keep just the tangential velocity after projecting onto the chain.
    direction = -UP
    tip = anchors[0] + length * direction
    last = anchors[0]
    speed = np.zeros(3)
    dt = 1 / (4 * FPS)
    for anchor in anchors:
        for step in range(4):
            pivot = last + (anchor - last) * (step + 1) * 0.25
            q = tip + speed * dt - 27250 * UP * dt * dt
            direction = unit(q - pivot)
            new = pivot + length * direction
            speed = (new - tip) * (1 - dt * friction) / dt
            tip = new
        last = anchor
        yield direction


def core(i):
    t = TIMES[i]
    rotations = {"Root": LEFT, "Chest": rot(*CHEST[i]), "Head": rot(*HEAD[i])}
    for side, mirror in SIDES:
        sign = mirror[0, 0]
        right = side == "R"
        pose = 0 if right else i
        clav, u, f, r, hand = solve_arm(ARM[pose])
        armroll = 2.5 * sin(2.23 * t + 0.31)
        settle = rot(armroll - 4 * catch(t), 0, 2 + 1.8 * wave(t)) if right else LEFT

        def add(name, matrix, side=side, mirror=mirror):
            rotations[name + "." + side] = mirror @ matrix @ mirror

        add("Clavicle", settle @ clav)
        add("Arm", clav.T @ u)
        add("Forearm", u.T @ f)
        add("Radius", f.T @ r)
        add("Wrist", r.T @ hand)
        for digit, local in curls(FINGERS[pose]):
            for n, angles in enumerate(local, 1):
                add(f"{digit}.{n}", HAND @ rot(*angles) @ HAND.T)
        p = t + sign * 0.073
        ear = 6.4 * bump(p, 1.23, 0.137) + 4.37 * bump(p, 4.61, 0.21) + 4.8 * bump(p, 8.61, 0.194)
        add("Ear", rot(0, 2.2 * sin(p * 2.11), ear + 1.24 * sin(3.3 * p)))

        def fan(t):
            return 4.2 * between(t, 1.79, 2.87, 4.07, 5.12) + 2.85 * between(t, 6.55, 7.97, 8.54, 9.77)

        # Fold the wings behind her shoulders in the narrow shelter.
        add("Wing", rot(-6 + 1.5 * sin(2.42 * p), 15 + 1.65 * sin(1.89 * p), -11 + fan(p)))
        add("Elbow", rot(-3, 9 + 0.41 * fan(p - 0.13), 2.65 * sin(1.67 * p) + fan(p - 0.17)))
        add("Fan", rot(1.7 * sin(1.86 * p), 5, 3.34 * sin(1.64 * p - 0.7) + 1.48 * fan(p - 0.34)))
    for j in range(5):
        u = t - 0.22 * j
        rotations["Tail." + str(j + 1)] = rot(
            1.14 * sin(1.17 * u), 1.2 * sin(1.7 * u), 2.67 * sin(1.36 * u - 0.5)
        )
    return rotations


def secondary(frames, joints):
    nod = HEAD
    lag = np.array(list(damped(nod, 13.3, 0.57))) - nod
    drag = np.array(list(damped(nod, 8.42, 0.67))) - nod
    for i, t in enumerate(TIMES):
        a = frames[i]
        pitch, yaw, tilt = nod[i]
        swirl = sin(2.8 * t) + 0.4 * sin(5.1 * t)
        gust = between(t, 3.96, 5.08, 5.86, 8.2) + 0.32 * swirl
        a["Crest"] = rot(3 * swirl + lag[i, 0], -0.2 * yaw, 4 * sin(4.1 * t) + 0.68 * drag[i, 1] - 7 * gust)
        a["Bangs"] = rot(0.145 * lag[i, 0], 0.11 * lag[i, 1], 0.075 * lag[i, 1] + 0.64 * sin(3.08 * t))
        a["Hair"] = rot(
            5.32 + 1.57 * sin(1.8 * t) + 1.47 * gust, 0.28 * drag[i, 1], 2.3 * gust + 0.15 * drag[i, 2]
        )
        a["Ends"] = rot(
            4 + 3.36 * sin(1.8 * t - 0.88), -0.08 * yaw, 3.6 * sin(2 * t - 0.96) + 0.29 * drag[i, 1]
        )
        for side, k in (("L", 1), ("R", -1)):
            a["Lock." + side] = rot(
                -0.63 * pitch + 0.28 * lag[i, 0] + 1.56 * sin(3.7 * t + k),
                0,
                -0.63 * tilt + 0.21 * lag[i, 1] - 3.3 * gust + 1.46 * sin(3.7 * t + k),
            )

    for side, mirror in SIDES:
        raised = side == "L"
        supports = []
        shoulders = []
        for sample in frames:
            posed = transforms(sample, joints, ["Radius." + side])
            for target, joint in [(supports, "Charm."), (shoulders, "Sleeve.")]:
                j = joints[joint + side]
                target.append((posed[j.parent] @ [*j.head, 1])[:3])
        supports = np.array(supports)
        leads = np.array(shoulders)
        strain = leads - np.array(list(damped(leads, 8.5, 0.67)))
        cloth = np.array(list(damped(strain, 9.7, 0.73)))
        for i, direction in enumerate(pendulum(supports, 139, 5.8)):
            a = frames[i]
            absolute = a["Chest"] @ a["Clavicle." + side] @ a["Arm." + side]
            fore = absolute @ a["Forearm." + side] @ a["Radius." + side]
            a["Charm." + side] = fore.T @ swing(-UP, direction)
            # The longer panel takes more time to follow the elbow than the cuff.
            pull = cloth[i]
            t = TIMES[i]
            lift = wave(t) if raised else 0.0
            fold = rot(
                0.055 * pull[2] + 3 * sin(2.7 * t) + 8 * lift,
                0,
                -0.066 * pull[0] + 3.7 * sin(2.32 * t) + mirror[0, 0] * (-7 + 3.6 * lift),
            )
            a["Sleeve." + side] = absolute.T @ fold
            a["Train." + side] = rot(
                0.048 * pull[2] + 3 * sin(2.7 * t - 0.73),
                3 * sin(1.6 * t),
                -0.074 * pull[0] + 3 * sin(2.32 * t - 1.2),
            )

    supports = []
    for frame in frames:
        body = frame["Chest"]
        neck = joints["Head"].head
        origin = joints["Chest"].head
        supports.append(origin + body @ (neck - origin + frame["Head"] @ (joints["Pendant"].head - neck)))
    loose = []
    for i, direction in enumerate(pendulum(np.array(supports), 139, 4.21)):
        a = frames[i]
        tip = swing(-UP, direction)
        a["Pendant"] = (a["Chest"] @ a["Head"]).T @ tip
        loose.append(supports[i] + tip @ (joints["Tassel"].head - joints["Pendant"].head))
    for i, direction in enumerate(pendulum(np.array(loose), 101, 4.72)):
        a = frames[i]
        a["Tassel"] = (a["Chest"] @ a["Head"] @ a["Pendant"]).T @ swing(-UP, direction)


def performance(joints: dict[str, Joint]):
    frames = [core(i) for i in range(len(TIMES))]
    secondary(frames, joints)
    return frames


def transforms(frame, joints, names=None):
    world = {}

    def visit(name):
        if name not in world:
            j = joints[name]
            a = np.eye(4)
            a[:3, :3] = frame[name]
            a[:3, 3] = j.head - frame[name] @ j.head
            world[name] = visit(j.parent) @ a if j.parent else a
        return world[name]

    for name in names or joints:
        visit(name)
    return world
