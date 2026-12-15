"""Time dialogue, the score and the dragon to the same 48 kHz clock."""

import subprocess
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCORE = ROOT.parent / "first-light"
MIX = SCORE / "build" / "mix.wav"
DURATION = 68
RATE = 48000


def smooth(values, width):
    k = np.arange(-4 * width, 4 * width + 1)
    w = np.exp(-0.5 * (k / width) ** 2)
    return np.convolve(values, w / w.sum(), mode="same")


class Sound:
    def __init__(self, ffmpeg):
        # Measure the isolated voice. Music and key clicks must not move the jaw.
        raw = subprocess.check_output(
            [
                *ffmpeg,
                "-v",
                "error",
                "-i",
                "dialogue.flac",
                "-ar",
                str(RATE),
                "-ac",
                "1",
                "-f",
                "f32le",
                "-",
            ],
            cwd=SCORE,
        )
        voice = np.frombuffer(raw, dtype="<f4")
        if len(voice) != RATE * DURATION:
            raise ValueError("The voice must span the full 68 seconds")
        hop = RATE // 100
        padded = np.pad(voice, (hop, hop))
        frames = np.lib.stride_tricks.sliding_window_view(padded, 3 * hop)[::hop]
        stft = np.abs(np.fft.rfft(frames * np.hanning(3 * hop), axis=1)) ** 2
        energy = np.sqrt(np.mean(voice.reshape(-1, hop) ** 2, axis=1))
        # Weight vowel energy over narrow bursts of sibilants. Relative formant
        # bands drive lip rounding, independently of the lower jaw.
        low, mid, high = (stft[:, a:b].sum(1) for a, b in [(5, 19), (19, 40), (40, 95)])
        voiced = (mid + low) / (stft[:, 3:242].sum(1) + 0.001)
        opening = (smooth(energy * (0.52 + 0.48 * voiced), 2.1) / 0.235).clip(0, 1) ** 0.78
        opening *= (smooth(energy, 1.7) / 0.025).clip(0, 1)
        spread = np.clip(np.log((high + 0.05) / (mid + 0.12 * low + 0.05)) / 4.2, -1, 1)
        self.jaw = opening
        self.lips = smooth(spread * np.minimum(1, 2.5 * opening), 3)
        with wave.open(str(MIX)) as file:
            if (file.getframerate(), file.getnchannels(), file.getsampwidth(), file.getnframes()) != (
                RATE,
                2,
                2,
                RATE * DURATION,
            ):
                raise ValueError("Expected the 68-second stereo mix")
            samples = np.frombuffer(file.readframes(file.getnframes()), dtype="<i2")
        chunk = RATE // 60
        signal = samples.reshape(-1, chunk, 2).mean(2) / 32768
        bins = np.abs(np.fft.rfft(signal * np.hanning(chunk), axis=1))[:, 1:65]
        self.spectrum = np.log1p(bins) ** 0.78

    def articulation(self, time):
        frame = min(len(self.jaw) - 2, time * 100 + 2.5)
        k = int(frame)
        return tuple(float(a[k] + (frame - k) * (a[k + 1] - a[k])) for a in (self.jaw, self.lips))

    def levels(self, t):
        i = min(int(60 * t), len(self.spectrum) - 4)
        return self.spectrum[max(i - 2, 0) : i + 3].mean(0)
