"""Measure the generated observatory pose at selected frames in millimetres."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LEGACY = HERE.parent
sys.path[:0] = [
    str(HERE),
    str(LEGACY.parent),
    str(LEGACY.parent / "tools"),
    str(LEGACY / "first-snow"),
    str(LEGACY / "model"),
]

import binding
from performance import TIMES, core, transforms
from pose import add_controls, arrange
from stance import MM

from rendering.character import GROUND

SAMPLES = (1, 110, 170, 201, 250, 296, 329, 370, 413, 478, 512, 541, 579, 600)
EYE_HEIGHT = (GROUND - 600) * MM


def fmt(point):
    return " ".join(str(round(x)) for x in point)


def main():
    joints = binding.bones()
    add_controls(joints)
    frames = [core(i) for i in range(len(TIMES))]
    arrange(frames, joints)

    def report(number):
        matrices = transforms(frames[number - 1], joints)

        def position(name, tip=False):
            joint = joints[name]
            point = joint.tip if tip else joint.head
            return (matrices[name] @ [*point, 1])[:3] * MM + [0, EYE_HEIGHT, 0]

        def arm(side):
            return " / ".join(
                fmt(position(name + "." + side, name == "Middle.3"))
                for name in ("Arm", "Forearm", "Wrist", "Middle.3")
            )

        print(number, "L", arm("L"), "R", arm("R"), "Head", fmt(position("Head", True)))
        if number == 329:
            for side in ("L", "R"):
                for name in ("Arm", "Forearm", "Radius", "Wrist"):
                    basis = matrices[name + "." + side][:3, :3]
                    if name == "Wrist":
                        basis = basis @ binding.HAND
                    print(side, name, basis.round(2))
                print("fingers", *(fmt(position(name + ".3." + side, True)) for name in binding.DIGITS))
            print("Head", matrices["Head"][:3, :3].round(2))

    for frame in SAMPLES:
        report(frame)


if __name__ == "__main__":
    main()
