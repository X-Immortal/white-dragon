"""Render high-resolution likeness, face detail and matched orthographic views."""

from pathlib import Path

import numpy as np
from PIL import Image

from build import sculpt
from render import Renderer

OUTPUT = Path(__file__).resolve().parent.parent / "renders"


def studio(pixels, *, floor=None):
    """Soft backdrop and contact shadows computed in camera coordinates."""
    w, h = pixels
    u = (np.arange(w, dtype="f")[None, :] + 0.5) / w
    v = (np.arange(h, dtype="f")[:, None] + 0.5) / h
    if floor is None:
        glow = np.exp(-(((u - 0.5) / 0.56) ** 2) - ((v - 0.53) / 0.56) ** 2)
        side = np.exp(-(((u - 0.89) / 0.28) ** 2) - ((v - 0.19) / 0.66) ** 2)
        haze = np.exp(-(((u - 0.18) / 0.38) ** 2) - ((v - 0.82) / 0.54) ** 2)
        channels = [
            25 + 76 * glow + 18 * side + 34 * haze,
            24 + 58 * glow + 20 * side + 9 * haze,
            49 + 86 * glow + 44 * side + 18 * haze,
        ]
    else:
        y = floor
        gradient = 5 * np.cos((v - 0.23) * np.pi)
        shadow = np.zeros((h, w), dtype="f")
        for x in (0.5, 1.5, 2.5):
            d = 3 * u - x
            shadow += 25 * np.exp(-((d / 0.254) ** 2) - ((v - y) / 0.014) ** 2)
            shadow += 53 * np.exp(-((d / 0.17) ** 4) - ((v - y) / 0.0038) ** 2)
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
        ("portrait", 20, 3, (41, 544, 0), 1150, (1800, 1944), 2.15),
        ("face", 0, 0, (0, 572, 165), 660, (1920, 1440), 1.53),
    ]:
        bg = studio(pixels)
        view = artist.image(angle, pitch, center, frame, pixels, aa=2, ink=ink, transparent=True)
        bg.paste(view, mask=view.getchannel("A"))
        bg.save(OUTPUT / f"{name}.png")
    w, h = 1280, 1728
    height = 1440
    y = 687
    sheet = studio((w * 3, h), floor=0.5 + (1344 - y) / height)
    for i, (angle, depth) in enumerate([(0, 0), (90, -20), (180, 0)]):
        view = artist.image(angle, 0, (0, y, depth), height, (w, h), aa=2, ink=2.15, transparent=True)
        sheet.paste(view, (w * i, 0), view.getchannel("A"))
    sheet.save(OUTPUT / "three-views.png")


if __name__ == "__main__":
    main()
