"""Build the head study, shaded geometry and proof views from a single set of surfaces."""

import argparse
from pathlib import Path
from time import perf_counter

from bust import bust
from export import serialize
from face import head
from hair import hair
from horns import horns
from mesh import Sculpture
from ornaments import pin
from render import Renderer

ROOT = Path(__file__).resolve().parents[1]


def sculpt():
    model = Sculpture()
    head(model)
    hair(model)
    horns(model)
    pin(model)
    bust(model)
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--passes", type=int, default=256)
    args = parser.parse_args()
    for folder in ["work", "renders"]:
        (ROOT / folder).mkdir(exist_ok=True)
    t = perf_counter()
    model = sculpt()
    artist = Renderer(model, args.passes)
    print(f"{len(model.parts)} meshes, {len(artist.packed)} vertices, {len(artist.indices)} triangles")
    serialize(model, artist.packed[:, 6:9], ROOT)
    print(f"Exported glTF and quad data in {perf_counter() - t:.1f}s")


if __name__ == "__main__":
    main()
