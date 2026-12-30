"""Output paths shared by the original model, its animations and the offline viewer."""

from pathlib import Path

REBUILD = Path(__file__).resolve().parents[2] / "work" / "rebuild"
STATIC_GLB = REBUILD / "WhiteDragon.glb"
IDLE_GLB = REBUILD / "WhiteDragon-Idle.glb"
QUADS = REBUILD / "sculpture.npz"
MODEL = REBUILD / "WhiteDragon.blend"
OBSERVATORY = REBUILD / "WhiteDragon-Observatory.blend"
SNOW_AUDIO = REBUILD / "first-snow" / "first-snow.wav"
