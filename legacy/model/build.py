"""Build the standing figure and export the same painted surfaces for Blender and glTF."""

import argparse
import sys
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from arms import arms
from bodice import bodice
from export import serialize
from face import head
from hair import hair
from horns import horns
from jewelry import jewelry
from legs import legs
from mesh import Sculpture
from model_paths import REBUILD
from ornaments import pin
from render import Renderer
from skirt import skirt
from sleeves import sleeves
from tail import tail
from wings import wings


def sculpt() -> Sculpture:
    model = Sculpture()
    head(model)
    hair(model)
    horns(model)
    pin(model)
    bodice(model)
    arms(model)
    legs(model)
    skirt(model)
    sleeves(model)
    wings(model)
    tail(model)
    jewelry(model)
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--passes", type=int, default=256)
    args = parser.parse_args()
    REBUILD.mkdir(parents=True, exist_ok=True)
    t = perf_counter()
    model = sculpt()
    artist = Renderer(model, args.passes)
    print(f"{len(model.parts)} meshes, {len(artist.packed)} vertices, {len(artist.indices)} triangles")
    serialize(model, artist.packed[:, 6:9])
    print(f"Exported glTF and quad data in {perf_counter() - t:.1f}s")


if __name__ == "__main__":
    main()
