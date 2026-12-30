"""Render First Light from WhiteDragon-Idle.glb, using the original dialogue and music."""

import argparse
import subprocess
import sys
from pathlib import Path

import moderngl as gl
from PIL import Image
from sound import DURATION, MIX, ROOT, SCORE, Sound

sys.path.insert(0, str(ROOT))
sys.path.append(str(SCORE))

from acting import Acting
from actor import Actor
from choreography import behind, in_front
from dialogue import LINES
from lettering import Letters
from light import Lights
from shots import camera_at, cursor, heat, offscreen
from stage import Stage
from whale import Whale

IDLE_GLB = ROOT / "exports" / "WhiteDragon-Idle.glb"
OUTPUT = ROOT / "work" / "first-light" / "first-light.mp4"


class Film:
    def __init__(self, width=1920, aa=2, ffmpeg=("ffmpeg",), model: Path = IDLE_GLB):
        self.size = width, width * 9 // 16
        self.ctx = gl.create_standalone_context(require=430)
        self.stage = Stage(self.ctx, self.size, aa)
        self.actor = Actor(self.ctx, self.stage.scene.size, model)
        self.letters = Letters(self.ctx, LINES)
        self.lights = Lights(self.ctx)
        self.sound = Sound(ffmpeg)
        self.whale = Whale(self.ctx, self.stage.scene.size)

    def frame(self, t, subtitles=True):
        stage = self.stage
        stage.open(t)
        cam = None
        if not offscreen(t):
            self.actor.act(Acting(t, self.sound.articulation(t)))
            cam = camera_at(t, self.actor)
        beacon = cursor(t, self.actor, cam)
        behind(self.lights, cam, self.sound, t)
        self.lights.flush(stage.scene)
        if 32 <= t < 40 or t >= 64:
            self.whale.draw(stage.scene, t)
        if cam:
            xy = (3.0, 3.0) if beacon is None else (beacon[0] / 1920, 1.0 - beacon[1] / 1080)
            self.actor.draw(stage.scene, cam, heat(t), (*stage.scene.size, *xy))
        self.letters.begin(stage.scene)
        self.letters.write(t, self.lights)
        in_front(self.lights, self.actor, cam, beacon, t)
        self.lights.flush(stage.scene)
        f = stage.resolve(t)
        if subtitles:
            self.letters.begin(f)
            self.letters.caption(t)
        return f.read(components=3)

    def still(self, t, subtitles=True):
        im = Image.frombytes("RGB", self.size, self.frame(t, subtitles))
        return im.transpose(Image.Transpose.FLIP_TOP_BOTTOM)


def captions(path):
    def clock(t):
        ms = round(1000 * t)
        return f"00:{ms // 60000:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"

    with path.open("w", encoding="utf-8") as f:
        for i, cue in enumerate(LINES, 1):
            if i > 1:
                f.write("\n")
            f.write(f"{i}\n{clock(cue.start)} --> {clock(cue.end)}\n{cue.words}\n")


def export(args):
    prefix = ["wsl.exe", "--exec"] if args.wsl else []
    ffmpeg = [*prefix, "ffmpeg"]

    def native(path):
        return (
            subprocess.check_output([*prefix, "wslpath", "-u", path.as_posix()], text=True).strip()
            if args.wsl
            else str(path)
        )

    film = Film(args.width, args.aa, ffmpeg, args.model)
    print("GPU:", film.ctx.info["GL_RENDERER"], flush=True)
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    if args.still is not None:
        film.still(args.still, not args.clean).save(output)
        return
    first, last = round(args.start * args.fps), round(args.end * args.fps)
    movie = output.with_suffix(".part.mp4")
    command = [
        *ffmpeg,
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-video_size",
        f"{film.size[0]}x{film.size[1]}",
        "-framerate",
        str(args.fps),
        "-i",
        "pipe:0",
        "-ss",
        str(first / args.fps),
        "-t",
        str((last - first) / args.fps),
        "-i",
        native(MIX),
        "-map",
        "0:v",
        "-map",
        "1:a",
        "-vf",
        "vflip,scale=in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv420p",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-threads",
        "10",
        "-crf",
        str(args.crf),
        "-video_track_timescale",
        "60000",
        "-g",
        str(args.fps * 2),
        "-colorspace",
        "bt709",
        "-color_trc",
        "bt709",
        "-color_primaries",
        "bt709",
        "-c:a",
        "aac",
        "-b:a",
        "256k",
        "-movflags",
        "+faststart",
        "-metadata",
        "title=第一束光 · First Light",
        "-metadata",
        "comment=Character design by ZipZipPipe. 3D animation by Codex.",
        "-metadata:s:a:0",
        "language=zho",
        native(movie),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as proc:
        for i in range(first, last):
            proc.stdin.write(film.frame(i / args.fps, not args.clean))
            if (i + 1) % (args.fps * 2) == 0:
                print(f"{i + 1 - first}/{last - first} frames", flush=True)
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("FFmpeg failed while encoding the movie")
    movie.replace(output)
    if first == 0 and args.end == DURATION:
        # Keep a player from putting a second subtitle track over the burned-in text.
        path = output.with_suffix(".srt")
        if not args.clean:
            path = path.parent / "subtitles" / path.name
            path.parent.mkdir(exist_ok=True)
        captions(path)
    print(output, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=IDLE_GLB, help="animated WhiteDragon-Idle.glb")
    p.add_argument("--output", type=Path, default=OUTPUT)
    p.add_argument("--wsl", action="store_true", help="run FFmpeg inside WSL")
    p.add_argument("--clean", action="store_true", help="omit dialogue captions")
    p.add_argument("--width", type=int, default=1920)
    p.add_argument("--aa", type=int, choices=(1, 2, 3), default=2)
    p.add_argument("--fps", type=int, default=60)
    p.add_argument("--crf", type=int, default=16)
    p.add_argument("--start", type=float, default=0)
    p.add_argument("--end", type=float, default=DURATION)
    p.add_argument("--still", type=float)
    args = p.parse_args()
    if not args.model.is_file():
        p.error(f"Cannot read {args.model}. Use --model to select an exported WhiteDragon-Idle.glb.")
    if args.width % 32 or args.width <= 0 or args.fps <= 0:
        p.error("width must be a positive multiple of 32 and fps must be positive")
    if not 0 <= args.start < args.end <= DURATION:
        p.error("choose a range inside the 68-second film")
    if args.still is None and args.output.suffix.lower() != ".mp4":
        p.error("choose an MP4 destination for the movie")
    if args.still is not None and (
        not 0 <= args.still < DURATION or args.output.suffix.lower() not in {".png", ".jpg"}
    ):
        p.error("choose a frame in the movie and a PNG or JPG destination")
    export(args)
