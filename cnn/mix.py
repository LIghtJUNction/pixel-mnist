"""Narration and transition cues for the 94 BPM backing track."""

from pathlib import Path
import numpy as np, soundfile as sf, ctypes as C, ctypes.util as lib
from scipy.signal import butter, sosfilt, resample_poly
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from functools import lru_cache
from timeline import *
from readaloud import read as get

R = 48000
seed = np.random.default_rng(612)
pi = np.pi


def T(sec):
    return np.arange(round(R * sec)) / R


def hz(n):
    return 440 * 2 ** ((n - 69) / 12)


def filt(y, f, kind="low"):
    return sosfilt(butter(2, f, fs=R, btype=kind, output="sos"), y)


def norm(x):
    return x / max(1e-10, abs(x).max())


def mono(sec):
    return np.zeros(round(R * sec), "float32")


def stereo(sec):
    return np.zeros((round(R * sec), 2), "float32")


def put(dst, sec, x, g=1, pan=0):
    start = int(round(sec * R))
    if start >= len(dst):
        return
    if start < 0:
        x = x[-start:]
        start = 0
    n = min(len(x), len(dst) - start)
    if n <= 0:
        return
    if dst.ndim == 2 and x.ndim == 1:
        dst[start : start + n, 0] += x[:n] * (g * np.sqrt(1 - pan))
        dst[start : start + n, 1] += x[:n] * (g * np.sqrt(1 + pan))
    else:
        dst[start : start + n] += x[:n] * g


@lru_cache(maxsize=100)
def synth(n, d):
    t = T(d + 0.28)
    ph = 2 * pi * hz(n) * t
    y = sum(
        np.sin(ph * ratio + 0.32 * np.sin(ph * 2.002 + 2) * np.exp(-10 * t))
        for ratio in [1, 0.997, 1.004]
    )
    return norm(
        (y + 0.8 * np.sin(ph * 0.5 + 0.4))
        * (1 - np.exp(-t * 170))
        * np.exp(-2.4 * t - 22 * np.maximum(0, t - d))
    )


def voice(seq, dur):
    stem = mono(dur)
    for at, key in seq:
        a = get(key)
        a = filt(a, 83, "high")
        a += 0.16 * filt(a, 3450, "high")
        power = uniform_filter1d(a * a, 1680, mode="constant")
        a *= np.clip((0.08**2 / (np.abs(power) + 0.0001)) ** 0.28, 0.54, 1.66)
        a *= 0.140 / np.sqrt(np.mean(a * a))
        put(stem, at, resample_poly(0.9 * np.tanh(1.17 * a), 2, 1))
    return stem


def mix(m, f, v):
    on = uniform_filter1d(maximum_filter1d(abs(v), 13000), 9500)
    duck = (1 - 0.49 * np.clip(on * 3, 0, 1))[:, None]
    a = m * 0.93 * duck + f * 0.77 + v[:, None]
    end = min(len(a), int(R * 1.1))
    a[-end:] *= np.minimum(1, np.linspace(1.4, 0, end))[:, None]
    return np.tanh(a * 1.3) * 0.90


if __name__ == "__main__":
    v = voice(vo, DUR)
    m = sf.read("music.flac", dtype="float32")[0][: len(v)]
    assert len(m) == len(v)
    f = stereo(DUR)
    for i, start in enumerate(starts[:-1]):
        for j, note in enumerate(
            [[50, 57, 65], [53, 60, 69], [45, 52, 60], [48, 55, 64]][i % 4]
        ):
            put(f, start / 15 + 0.075 * j, synth(note, 0.27), 0.075, j * 0.35 - 0.35)
        if i in [7, 18, 19, 20, 21, 22, 23, 24]:
            for j in range(4):
                put(
                    f,
                    mids[i] / 15 + j * 0.47,
                    synth([62, 65, 69, 74][j], 0.13),
                    0.058,
                    j * 0.25 - 0.4,
                )
    sf.write("tmp/mix.wav", mix(m, f, v), R)
