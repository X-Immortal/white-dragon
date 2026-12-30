"""Package the model, exact reference sheet and WebGL viewer in one offline HTML file."""

import argparse
import sys
from base64 import b64encode
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from model_paths import IDLE_GLB, REBUILD
from rendering import SHADERS, VIEWER
from rendering.character import GROUND, UNIT

SHEET = ROOT.parent / "references/gpt/zipzippipe-bilibili-1238613841710940181-01.png"


def read(file):
    return file.read_text(encoding="utf8")


def main():
    options = argparse.ArgumentParser()
    options.add_argument("--sheet", type=Path, default=SHEET)
    args = options.parse_args()
    paper = args.sheet.read_bytes()
    if sha256(paper).hexdigest() != "3f03ee1ac0d747ad43970dbfbc4b446db40ec780e21da162e9a9fdfdb3e25355":
        raise ValueError("Expected ZipZipPipe's 2048 × 1152 GPT character sheet.")
    edges = read(SHADERS / "edges.glsl").replace("texture(geometry,", "atSurface(geometry,")
    script = "\n".join(read(VIEWER / name) for name in ("animation.js", "renderer.js", "controls.js"))
    script = script.replace("__UNIT__", str(UNIT)).replace("__GROUND__", str(GROUND))
    script = script.replace("__SHADE__", read(SHADERS / "shade.glsl")).replace("__EDGES__", edges)
    page = read(VIEWER / "index.html").replace("__STYLE__", read(VIEWER / "style.css"))
    page = page.replace("__SCRIPT__", script)
    page = page.replace("__GLB__", b64encode(IDLE_GLB.read_bytes()).decode("ascii"))
    page = page.replace("__SHEET__", b64encode(paper).decode("ascii"))
    (REBUILD / "WhiteDragon.html").write_text(page, encoding="utf8", newline="\n")


if __name__ == "__main__":
    main()
