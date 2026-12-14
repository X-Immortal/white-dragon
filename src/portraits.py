"""Render high-resolution likeness, face detail and matched orthographic views."""

from pathlib import Path

import numpy as np
from PIL import Image

from build import sculpt
from mesh import GROUND
from render import Renderer

OUTPUT = Path(__file__).resolve().parent.parent / "renders"


def studio(pixels, *, floor=None, footprints=()):
    """Soft backdrop and contact shadows computed in camera coordinates."""
    w, h = pixels
    u = (np.arange(w, dtype="f")[None, :] + 0.5) / w
    v = (np.arange(h, dtype="f")[:, None] + 0.5) / h
    if not footprints:
        glow = np.exp(-(((u - 0.5) / 0.56) ** 2) - ((v - 0.53) / 0.56) ** 2)
        side = np.exp(-(((u - 0.89) / 0.28) ** 2) - ((v - 0.19) / 0.66) ** 2)
        haze = np.exp(-(((u - 0.18) / 0.38) ** 2) - ((v - 0.82) / 0.54) ** 2)
        channels = [
            25 + 76 * glow + 18 * side + 34 * haze,
            24 + 58 * glow + 20 * side + 9 * haze,
            49 + 86 * glow + 44 * side + 18 * haze,
        ]
        if floor is not None:
            shadow = np.exp(-(((u - 0.48) / 0.3) ** 2) - ((v - floor) / 0.012) ** 2)
            for c in channels:
                c *= 1 - 0.53 * shadow
    else:
        y = floor
        gradient = 5 * np.cos((v - 0.23) * np.pi)
        shadow = np.zeros((h, w), dtype="f")
        for x, span in footprints:
            d = (w * u - x) / span
            shadow += 26 * np.exp(-((d / 0.82) ** 2) - ((v - y) / 0.012) ** 2)
            shadow += 39 * np.exp(-((d / 0.86) ** 4) - ((v - y) / 0.0038) ** 2)
        channels = [244 + gradient - shadow * 0.81, 242 + gradient - shadow, 249 + gradient - shadow * 0.64]
    # Subpixel dithering keeps the dark backdrop smooth on an 8-bit display.
    noise = np.random.default_rng(12).uniform(-0.5, 0.5, (h, w)).astype("f")
    return Image.fromarray(
        np.stack([np.clip(c + noise + 0.5, 0, 255).astype("uint8") for c in channels], axis=-1)
    )


def main():
    OUTPUT.mkdir(exist_ok=True)
    artist = Renderer(sculpt(), 256)
    for name, angle, pitch, center, frame, pixels, ink in [
        ("full", 12, 1, (0, 2200, -648), 4800, (2250, 3100), 2.65),
        ("portrait", 20, 3, (41, 544, 0), 1150, (1800, 1944), 2.15),
        ("face", 0, 0, (0, 572, 165), 660, (1920, 1440), 1.53),
    ]:
        bg = studio(pixels, floor=0.5 + (GROUND - center[1]) / frame if name == "full" else None)
        view = artist.image(angle, pitch, center, frame, pixels, aa=2, ink=ink, transparent=True)
        bg.paste(view, mask=view.getchannel("A"))
        bg.save(OUTPUT / f"{name}.png")
    h, height, y = 2880, 4730, 2200
    columns = [(0, 0, 2048, 718), (90, -161, 1280, 449), (180, 0, 2048, 718)]
    x, footprints = 0, []
    for _, _, w, span in columns:
        footprints.append((x + w / 2, span))
        x += w
    sheet = studio((x, h), floor=0.5 + (GROUND - y) / height, footprints=footprints)
    x = 0
    for angle, depth, w, _ in columns:
        view = artist.image(angle, 0, (0, y, depth), height, (w, h), aa=2, ink=2.8, transparent=True)
        sheet.paste(view, (x, 0), view.getchannel("A"))
        x += w
    sheet.save(OUTPUT / "three-views.png")


if __name__ == "__main__":
    main()
