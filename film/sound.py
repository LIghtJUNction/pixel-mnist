"""Original 94 BPM score. Render MIDI notes to samples, layer with an FM bass and filtered keys."""

from pathlib import Path
import numpy as np, soundfile as sf, ctypes as C, ctypes.util as lib
from scipy.signal import butter, sosfilt, resample_poly
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from functools import lru_cache
from timing import *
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


class Kit:
    def __init__(self):
        self.f = C.CDLL(lib.find_library("fluidsynth"))
        P = C.c_void_p
        self.f.new_fluid_settings.restype = P
        self.f.new_fluid_synth.restype = P
        self.settings = P(self.f.new_fluid_settings())
        self.f.fluid_settings_setnum(self.settings, b"synth.sample-rate", C.c_double(R))
        self.f.fluid_settings_setint(self.settings, b"synth.reverb.active", 0)
        self.f.fluid_settings_setint(self.settings, b"synth.chorus.active", 0)
        self.s = P(self.f.new_fluid_synth(self.settings))
        self.sf = self.f.fluid_synth_sfload(
            self.s, b"/usr/share/sounds/sf2/TimGM6mb.sf2", 1
        )

    @lru_cache(maxsize=300)
    def __call__(self, ins, key, duration=0.25, vel=103):
        f = self.f
        s = self.s
        ch = 9 if ins == -1 else 0
        f.fluid_synth_all_sounds_off(s, ch)
        f.fluid_synth_program_select(
            s, ch, self.sf, 128 if ins == -1 else 0, max(ins, 0)
        )
        f.fluid_synth_noteon(s, ch, key, vel)

        def gen(l):
            a = mono(l)
            b = a.copy()
            f.fluid_synth_write_float(
                s,
                len(a),
                C.c_void_p(a.ctypes.data),
                0,
                1,
                C.c_void_p(b.ctypes.data),
                0,
                1,
            )
            return (a + b) * 0.5

        arr = gen(duration)
        f.fluid_synth_noteoff(s, ch, key)
        y = np.r_[arr, gen(0.5)]
        y[-500:] *= np.linspace(1, 0, 500)
        return norm(y)


@lru_cache(maxsize=100)
def bass(n, d):
    t = T(d + 0.105)
    f = hz(n)
    ph = 2 * pi * f * (t + 0.00065 * (1 - np.exp(-120 * t)))
    a = (
        np.sin(ph + 0.57 * np.sin(2 * ph + 0.9) * np.exp(-10 * t))
        + 0.31 * np.sin(2 * ph + 0.25)
        + 0.12 * np.sin(3 * ph + 0.54)
    )
    return norm(
        np.tanh(a * 1.35)
        * (1 - np.exp(-750 * t))
        * (0.68 + 0.32 * np.exp(-t * 11))
        * np.exp(-48 * np.maximum(t - d, 0))
    )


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


def score():
    kit = Kit()
    bed = stereo(DUR)
    fx = stereo(DUR)
    chords = [
        (38, [53, 57, 60, 64]),
        (36, [52, 55, 59, 62]),
        (34, [50, 53, 57, 60]),
        (33, [49, 55, 58, 64]),
        (38, [53, 57, 60, 64]),
        (41, [52, 57, 60, 67]),
        (31, [50, 53, 58, 62]),
        (33, [49, 55, 58, 64]),
    ]
    # Compact D-minor / F-major motif; the pulse changes under the training montage.
    melody = [
        (74, 72, 69),
        (71, 69, 67),
        (65, 69, 72),
        (70, 67, 64),
        (74, 77, 81),
        (79, 76, 72),
        (74, 70, 65),
        (67, 70, 73),
    ]
    bar = 60 / 94 * 4
    at = lambda k: A[k] / fps
    beat = lambda k, j: at(k) + P[k][j]
    clip = T(0.6)
    kick = norm(
        np.sin(2 * pi * (48 * clip + 2.1 * (1 - np.exp(-47 * clip))))
        * np.exp(-12 * clip)
        + 0.10 * seed.normal(size=len(clip)) * np.exp(-220 * clip)
    )
    for b in range(math.ceil(DUR / bar)):
        start = bar * b
        if start > DUR - 3:
            break
        intensity = 0.72
        if start < at("maps"):
            intensity = 1
        if at("read") < start < at("near"):
            intensity = 0.4
        if at("reset") < start < at("train"):
            intensity = 0.19
        if at("train") < start < at("input"):
            intensity = 1.12
        if at("input") < start < at("win"):
            intensity = 0.42
        if at("edit") - 0.7 < start < at("undo") + 0.3:
            continue
        if at("end") < start:
            intensity = 0.45

        def loc(i):
            return start + i * bar / 16 + (0.023 if i % 2 else 0)

        base, notes = chords[b % 8]
        for i in [0, 7, 10] if intensity >= 0.7 else [0]:
            put(bed, loc(i), kick, 0.245 * intensity * (1 if not i else 0.72))
        for j in [4, 12, 15] if b % 4 == 1 else [4, 12]:
            put(
                bed,
                loc(j) + 0.009,
                kit(-1, 37, 0.13, 83),
                0.14 * intensity * (0.44 if j == 15 else 1),
                -0.2,
            )
            if intensity > 0.7:
                put(bed, loc(j) + 0.017, kit(-1, 38, 0.18, 76), 0.066 * intensity, 0.08)
        for j in [0, 2, 4, 6, 7, 10, 11, 14] if intensity >= 0.63 else [2, 6, 10, 14]:
            put(
                bed,
                loc(j) + seed.uniform(-0.009, 0.006),
                kit(-1, 42 if j != 14 or b % 4 else 46, 0.075, 82),
                (0.057 if j % 4 == 2 else 0.03) * intensity,
                0.15,
            )
        for i, d, n in [
            (0, 0.5, base),
            (6, 0.23, base + 7),
            (9, 0.39, base + 12),
            (14, 0.17, base + 7),
        ]:
            if 0 < i and intensity <= 0.55:
                continue
            put(
                bed, loc(i), bass(n, d), 0.125 * (1 if not i else 0.7) * intensity**0.55
            )
        for j in [0, 6, 11] if intensity > 0.55 else [0, 10]:
            for i, n in enumerate(notes):
                t = loc(j) + i * 0.018
                put(
                    bed,
                    t,
                    kit(4, n, 0.73 if not j else 0.36, 82),
                    (0.115 if not j else 0.068) * (0.68 + intensity * 0.31),
                    -0.34 + i * 0.22,
                )
                put(
                    bed,
                    t + 0.009,
                    synth(n, 0.6 if not j else 0.23),
                    (0.035 if not j else 0.023),
                    0.23 - 0.14 * i,
                )
        if b % 2 or intensity > 0.83:
            for j, n in zip(([2, 5, 12] if b % 3 else [1, 8, 13]), melody[b % 8]):
                put(
                    bed,
                    loc(j),
                    kit(26 if b % 4 else 0, n, 0.25, 77),
                    0.081 * (0.55 + 0.44 * intensity),
                    -0.14,
                )
                if intensity > 0.7:
                    put(bed, loc(j) + 0.04, synth(n - 12, 0.32), 0.04, 0.18)

    def key(t, n, g=0.10, pan=0):
        tt = T(0.46)
        ph = 2 * pi * hz(n) * tt
        a = (
            np.sin(ph + 0.38 * np.sin(3.001 * ph) * np.exp(-12 * tt))
            * np.exp(-9 * tt)
            * (1 - np.exp(-tt * 250))
        )
        put(fx, t, a, g, pan)
        put(fx, t + 0.002, kit(-1, 37, 0.10, 66), g * 0.57, pan)

    def fall(t, reverse=False, vol=0.15):
        tt = T(0.59)
        a = filt(seed.normal(size=len(tt)), 1350)
        a = norm(filt(a, 390, "high") * np.sin(pi * tt / 0.59) ** 2)
        put(fx, t - 0.33, a, vol * 0.55)
        put(fx, t, kit(-1, 36, 0.17), vol)
        for j, n in enumerate([74, 69, 65, 57] if reverse else [50, 57, 65, 69]):
            key(t + j * 0.054, n, vol * 0.66, -0.4 + j * 0.21)

    for t in [
        0,
        at("maps"),
        at("scale"),
        at("read"),
        at("all"),
        at("trained"),
        at("input"),
        at("test"),
        at("end"),
    ]:
        fall(t)
    for t in [at("loc") + 0.55, at("lens") + 0.8, at("all") + 0.68, beat("reset", 1)]:
        fall(t, True, 0.125)
    for i, n in enumerate([57, 60, 62, 65, 67, 69, 72, 74]):
        key(beat("lens", 1) + 0.145 * i, n, 0.056, -0.52 + 0.13 * i)
        key(beat("lens", 1) + 1.36 + 0.14 * i, n - 12, 0.052, 0.5 - 0.13 * i)
        key(beat("scale", 1) + 0.23 * i, n, 0.064, -0.45 + 0.12 * i)
        key(at("steps") + 0.29 * i, n, 0.051, -0.46 + 0.12 * i)
    for i, n in enumerate([50, 53, 57, 60, 62, 65, 69]):
        key(at("write") + 0.82 + 0.735 * i, n, 0.10, -0.33 + 0.11 * i)
    for i in range(5):
        key(beat("loc", 1) - 0.08 + 0.21 * i, 65, 0.047)
    for i in range(7):
        key(beat("loc", 1) + 1.21 + 0.18 * i, 69, 0.047)
    for k in ["paint", "read"]:
        for i in range(8):
            key(
                at(k) + (0.39 if k == "paint" else 1.97) + i * 0.31,
                50 + [0, 3, 7, 10][i % 4],
                0.04,
            )
    for k in ["src", "weight", "back", "div", "near", "check", "compare", "win"]:
        key(beat(k, 1), 64, 0.074)
        key(beat(k, 1) + 0.084, 69, 0.062)
    for i, n in enumerate([81, 77, 74, 72, 69, 65, 62, 57]):
        key(beat("reset", 1) + i * 0.211, n, 0.066, 0.4 - i * 0.11)
    for t in [beat("edit", 1) - 0.43, beat("undo", 1) - 0.36]:
        loc0 = int(R * (t - 0.67))
        length = int(R * 2.17)
        bed[loc0 : loc0 + length] *= np.interp(
            np.arange(length) / R, [0, 0.3, 1.82, 2.17], [1, 0.08, 0.08, 1]
        )[:, None]
        put(fx, t, kit(-1, 37, 0.18), 0.19)
        put(fx, t, kick, 0.25)
    key(beat("edit", 1) - 0.34, 53, 0.102)
    key(beat("edit", 1) - 0.26, 49, 0.133)
    for j, n in enumerate([62, 69, 74]):
        key(beat("undo", 1) - 0.36 + 0.078 * j, n, 0.13)
    for j, n in enumerate([50, 57, 62, 65, 69, 76]):
        put(bed, DUR - 2.44 + j * 0.07, kit(4, n, 0.95, 86), 0.132, -0.4 + 0.15 * j)
    for i, g in [(37, 0.054), (88, 0.055), (149, 0.043), (290, 0.022)]:
        d = round(R * i / 1000)
        bed[d:] += bed[:-d, ::-1] * g
    return bed, fx


if __name__ == "__main__":
    v = voice(VO, DUR)
    m, f = score()
    for tag, data in [("speech", v), ("music", m), ("cues", f)]:
        sf.write("temp/" + tag + ".flac", data, R, subtype="PCM_16")
    y = mix(m, f, v)
    sf.write("temp/master.wav", y, R, subtype="PCM_24")
