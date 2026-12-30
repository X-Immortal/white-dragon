"""Original short score, cloth, jewellery, breath and snow. All sources are synthesised."""

import sys
import wave
from math import tau
from pathlib import Path

import numpy as np

RATE = 48000
DURATION = 10
rng = np.random.default_rng(947553)


def seconds(length):
    return np.arange(round(length * RATE)) / RATE


def hz(note):
    return 440 * 2.0 ** ((note - 69) / 12)


def pan(value):
    a = (1 + value) * np.pi / 4
    return np.stack([np.cos(a), np.sin(a)], axis=-1)


def lay(bus, start, mono, level, side=0):
    i = round(start * RATE)
    n = min(len(mono), len(bus) - i)
    pair = mono[:, None] * pan(side)
    bus[i : i + n] += level * pair[:n]


def noise(t, *bands):
    frequencies = np.fft.rfftfreq(len(t), 1 / RATE)
    color = np.zeros_like(frequencies)
    for center, width, amp in bands:
        color += amp * np.exp(-0.5 * ((frequencies - center) / width) ** 2)
    color *= 1 - np.exp(-((frequencies / 67) ** 2))
    out = np.fft.irfft(np.fft.rfft(rng.normal(size=len(t))) * color, n=len(t))
    return out / np.std(out)


def envelope(t, attack, decay):
    return (1 - np.exp(-t / attack)) * np.exp(-t / decay)


def keys(bus, at, note, level, side, hold=1.0):
    """Two slightly detuned strings over a soft, noisy hammer."""
    freq = hz(note)
    t = seconds(3.28 * hold)
    out = 0
    for n, weight in enumerate([1.0, 0.388, 0.248, 0.076, 0.088, 0.029, 0.014, 0.008], 1):
        pitch = freq * n * (1 + 0.000067 * n * n)
        phase = tau * pitch * t
        waves = 0.641 * np.sin(phase) + 0.359 * np.sin(phase * 1.00189 + 0.07)
        decay = hold * (0.564 + 165 / freq) * n**-0.61
        out += weight * waves * envelope(t, 0.0041, decay)
    out *= np.clip((t[-1] - t) / 0.241, 0, 1)
    out += 0.094 * envelope(t, 0.004, 0.019) * noise(t, (670, 270, 1), (freq * 4, 450, 0.54))
    lay(bus, at, out, level, side)


def glass(bus, at, note, level, side, sustain=1.0):
    t = seconds(2.44 * sustain)
    phase = tau * hz(note) * t
    tone = 0.769 * np.sin(phase) + 0.231 * np.sin(phase * 1.0024)
    tone *= envelope(t, 0.002, 0.601 * sustain)
    for part, strength in [(2.017, 0.166), (2.772, 0.104), (4.142, 0.066), (5.354, 0.027)]:
        tone += strength * np.sin(phase * part) * envelope(t, 0.00081, 0.269 * sustain)
    tone *= np.clip((t[-1] - t) / 0.143, 0, 1)
    lay(bus, at, tone, level, side)


def chord(bus, at, notes, duration, level):
    t = seconds(duration)
    for j, note in enumerate(notes):
        base = tau * hz(note) * t
        phase = rng.uniform(0, tau)
        side = rng.uniform(-0.64, 0.64)
        for detune in [-0.003, 0, 0.0025]:
            w = base * (1 + detune) + 0.11 * np.sin(t * 31.343 + phase) + phase
            wave = np.sin(w) + 0.194 * np.sin(2 * w) + 0.118 * np.sin(3 * w) + 0.061 * np.sin(4 * w)
            slow = 0.799 + 0.16 * np.sin(t * 3.2 + phase)
            fade = np.sin(np.pi * t / duration) ** 1.32
            lay(bus, at + j * 0.023, wave * slow * fade, level * (0.59 if j else 1) / 3, side + detune * 90)


def music(bus):
    # Five overlapping string chords. The celesta leaves a bar open for the ice.
    for at, notes, l, vol in [
        (0, [43, 55, 59, 62, 66], 3.46, 0.066),
        (1.79, [40, 55, 59, 62, 67], 3.12, 0.079),
        (3.89, [36, 52, 59, 62, 67], 3.20, 0.071),
        (5.91, [38, 54, 57, 62, 64], 3.0, 0.062),
        (7.92, [31, 50, 55, 59, 62], 2.24, 0.077),
    ]:
        chord(bus, at, notes, l, vol)
    for at, note, v in [
        (0.052, 43, 0.175),
        (0.105, 55, 0.096),
        (0.184, 62, 0.136),
        (0.56, 66, 0.071),
        (0.931, 71, 0.123),
        (1.258, 74, 0.142),
        (1.774, 69, 0.087),
        (2.12, 40, 0.17),
        (2.182, 55, 0.096),
        (2.22, 59, 0.081),
        (2.535, 71, 0.116),
        (2.827, 76, 0.112),
        (3.29, 74, 0.09),
        (3.664, 71, 0.081),
        (4.17, 48, 0.144),
        (4.23, 55, 0.093),
        (4.29, 59, 0.086),
        (4.41, 67, 0.131),
        (5.034, 71, 0.124),
        (5.454, 69, 0.106),
        (5.719, 67, 0.092),
        (6.216, 38, 0.131),
        (6.266, 54, 0.097),
        (6.34, 62, 0.098),
        (6.9, 64, 0.071),
        (7.251, 66, 0.105),
        (7.536, 69, 0.066),
        (8.244, 43, 0.162),
        (8.308, 55, 0.097),
        (8.375, 59, 0.087),
        (8.55, 62, 0.086),
        (8.897, 74, 0.117),
        (9.252, 67, 0.095),
    ]:
        keys(bus, at, note, v, np.clip((note - 62) * 0.016, -0.37, 0.33))
    for at, note, v in [
        (1.26, 86, 0.035),
        (2.83, 88, 0.044),
        (3.296, 86, 0.038),
        (4.46, 83, 0.032),
        (5.036, 79, 0.03),
        (8.896, 86, 0.052),
        (9.261, 91, 0.043),
    ]:
        glass(bus, at, note, v, -0.186, 0.84)


def ambience(bus):
    t = seconds(DURATION)
    for side in [-0.91, 0.91]:
        gust = 0.56 + 0.202 * np.sin(1.91 * t + side) + 0.211 * np.sin(t * 3.4 + 0.58 * side)
        gust += 0.66 * np.exp(-(((t - 4.3) / 0.68) ** 2)) + 0.39 * np.exp(-(((t - 8.54) / 0.78) ** 2))
        air = noise(t, (143, 61, 1), (385, 109, 0.62), (819, 260, 0.182), (3310, 870, 0.042))
        lay(bus, 0, air * gust, 0.016, side)
    # Approaching footsteps on fresh snow, with a dull impact before the crunch.
    for at, vol in [(0.108, 0.034), (0.621, 0.052), (1.165, 0.035)]:
        t = seconds(0.39)
        hit = noise(t, (88, 38, 1), (183, 50, 0.75)) * envelope(t, 0.007, 0.047)
        crush = noise(t, (593, 283, 0.61), (2270, 610, 0.5), (5540, 1210, 0.266))
        out = hit + crush * envelope(t, 0.053, 0.109) * (
            0.623 + 0.32 * np.cos(143 * t) + 0.24 * np.cos(74 * t)
        )
        lay(bus, at, out, vol, -0.38)
    for at, vol, duration, side in [
        (1.856, 0.028, 0.421, 0.064),
        (2.201, 0.049, 0.519, 0.211),
        (2.756, 0.012, 0.216, 0.324),
        (2.946, 0.015, 0.303, 0.385),
        (3.303, 0.013, 0.318, 0.382),
        (3.64, 0.012, 0.231, 0.351),
        (3.884, 0.009, 0.302, 0.31),
        (4.293, 0.026, 0.569, 0.367),
        (4.928, 0.012, 0.404, 0.406),
        (5.831, 0.014, 0.511, 0.329),
        (6.226, 0.012, 0.324, 0.359),
        (7.342, 0.014, 0.699, 0.311),
        (8.214, 0.012, 0.428, 0.363),
        (8.491, 0.021, 0.847, 0.276),
    ]:
        t = seconds(duration)
        fabric = noise(t, (311, 127, 0.29), (1338, 533, 0.41), (4164, 1143, 0.647))
        rustle = fabric * (0.77 + 0.147 * np.sin(189 * t) + 0.15 * np.cos(245 * t))
        lay(bus, at, rustle * np.sin(np.pi * t / duration) ** 2, vol * 0.397, side)
    for at, vol in [
        (1.061, 0.021),
        (2.517, 0.029),
        (2.873, 0.026),
        (3.239, 0.016),
        (3.655, 0.014),
        (4.102, 0.021),
        (6.578, 0.017),
        (9.019, 0.018),
    ]:
        for i in range(3):
            glass(bus, at + 0.034 * i, 102 + rng.uniform(-5.6, 6.4), vol * (0.74**i), 0.257, 0.147)


def breath(bus):
    for at, length, loud, blow in [
        (0.769, 0.47, 0.012, False),
        (7.096, 0.568, 0.021, False),
        (7.975, 0.705, 0.042, True),
    ]:
        t = seconds(length)
        f = t / length
        high = noise(t, (1163, 345, 0.566), (2845, 732, 0.79), (5724, 963, 0.45))
        low = noise(t, (351, 88, 0.94), (855, 168, 0.646), (2200, 510, 0.117))
        if blow:
            curve = np.exp(-(((f - 0.374) / 0.307) ** 2)) * np.sin(np.pi * f) ** 0.68
            breath = curve * ((1 - 0.64 * f) * high + (1.31 - f) * low)
            direction = f * 0.69 - 0.25
        else:
            breath = np.sin(np.pi * f) ** 1.42 * (0.64 * high + 0.543 * low)
            direction = -0.203
        lay(bus, at, breath, loud * 0.72, direction)


def ice(bus):
    for at, note, level in [
        (4.617, 95, 0.042),
        (5.161, 91, 0.031),
        (5.44, 90, 0.022),
        (6.241, 86, 0.111),
        (6.284, 93, 0.068),
        (6.411, 102, 0.027),
        (6.637, 97, 0.024),
        (8.165, 79, 0.057),
        (8.256, 83, 0.057),
        (8.338, 86, 0.057),
        (8.421, 90, 0.062),
        (8.503, 95, 0.053),
        (8.607, 98, 0.043),
        (8.716, 103, 0.036),
    ]:
        glass(bus, at, note, level, 0.45 - (at - 8.15) * 0.87 if at > 8 else 0.37, 0.79)
    for at in (6.242, 8.184):
        t = seconds(0.573)
        scatter = noise(t, (8332, 1891, 1), (4869, 966, 0.67)) * envelope(t, 0.009, 0.135)
        lay(bus, at, scatter, 0.014, 0.41)


def room(signal):
    # Early reflections from the side walls and a diffuse, darker decay.
    output = np.zeros_like(signal)
    t = seconds(1.902)
    n = 2 ** int(np.ceil(np.log2(len(signal) + len(t))))
    for i in range(2):
        impulse = noise(t, (495, 251, 0.624), (1790, 923, 0.649), (4386, 1603, 0.387))
        impulse *= np.exp(-t * 3.4) * np.clip((t - 0.024) / 0.053, 0, 1)
        impulse *= 0.284 / np.linalg.norm(impulse)
        for at, gain in [(0.046, 0.146), (0.081, 0.109), (0.13, 0.074), (0.193, 0.065)]:
            impulse[round((at + 0.006 * i) * RATE)] += gain
        source = 0.81 * signal[:, i] + 0.19 * signal[:, 1 - i]
        spectrum = np.fft.rfft(source, n) * np.fft.rfft(impulse, n)
        output[:, i] = np.fft.irfft(spectrum, n)[: len(signal)]
    return output


def write(path):
    rng.bit_generator.state = np.random.default_rng(947553).bit_generator.state
    dry = np.zeros((DURATION * RATE, 2))
    music(dry)
    ice(dry)
    mix = dry + room(dry)
    breath(mix)
    ambience(mix)
    t = seconds(DURATION)
    mix *= np.clip(t / 0.026, 0, 1)[:, None]
    mix *= np.sin(0.5 * np.pi * np.clip((DURATION - t) / 0.623, 0, 1))[:, None] ** 2
    mix = np.tanh(mix * 1.708)
    out = np.rint(mix * (18475 / np.max(abs(mix)))).astype("<i2")
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(2)
        stream.setsampwidth(2)
        stream.setframerate(RATE)
        stream.writeframes(out.tobytes())


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model"))
    from model_paths import SNOW_AUDIO

    SNOW_AUDIO.parent.mkdir(parents=True, exist_ok=True)
    write(SNOW_AUDIO)
