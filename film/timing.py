from script import parts
from pathlib import Path
import json, math, bisect
from readaloud import read
import os

recorded = json.loads(Path("durations.json").read_text())
Path("temp").mkdir(exist_ok=True)
fps = 30
VO = []
S = []
A = {}
E = {}
P = {}
ORDER = []
j = 0
for k, pause, lines in parts:
    A[k] = j
    ORDER.append(k)
    j += 5
    P[k] = []
    for i, (sub, words) in enumerate(lines):
        key = k + str(i)
        start = j
        VO.append((start / fps, key))
        j += (
            math.ceil(len(read(key)) * fps / 24000)
            if os.environ.get("RETIME") == "1"
            else recorded[key]
        )
        P[k].append((start - A[k]) / fps)
        S.append((start, j + 4, sub))
        j += 7
    j += round(pause * fps) - 7
    E[k] = j
N = j
DUR = N / fps


def pos(f):
    i = bisect.bisect_right(list(A.values()), f) - 1
    k = ORDER[i]
    return k, (f - A[k]) / fps, (f - A[k]) / (E[k] - A[k]), P[k]


def lerp(x, points):
    for (a, b), (c, d) in zip(points, points[1:]):
        if x <= c:
            return int(round(b + (d - b) * max(0, (x - a) / (c - a))))
    return points[-1][1]


def state(f):
    k, t, p, m = pos(f)
    if k == "reset":
        return (
            lerp(
                p,
                [
                    (0, 3600),
                    (0.53, 3600),
                    (0.67, 620),
                    (0.78, 88),
                    (0.90, 9),
                    (0.97, 0),
                ],
            ),
            0,
        )
    if k == "random":
        return (0, 0)
    if k == "train":
        return (lerp(p, [(0.0, 0), (0.24, 1), (0.6, 5), (0.68, 5), (0.98, 10)]), 0)
    if k == "brighter":
        return (
            lerp(p, [(0, 10), (0.26, 21), (0.46, 36), (0.62, 41), (0.88, 75), (1, 75)]),
            0,
        )
    if k == "tune":
        return (
            lerp(
                p,
                [
                    (0, 75),
                    (0.25, 300),
                    (0.37, 300),
                    (0.49, 500),
                    (0.64, 860),
                    (0.82, 2250),
                    (0.96, 3600),
                ],
            ),
            0,
        )
    e = (k == "edit" and t > m[1] - 0.43) or (k == "undo" and t < m[1] - 0.36)
    return (3600, int(e))


def stamp(v):
    ms = round(v * 1000 / fps)
    return (
        f"{ms // 3600000:02}:{ms // 60000 % 60:02}:{ms // 1000 % 60:02},{ms % 1000:03}"
    )


if __name__ == "__main__":
    for k in ORDER:
        print(
            k,
            round(A[k] / fps, 2),
            round((E[k] - A[k]) / fps, 2),
            [round(t, 2) for t in P[k]],
        )
    print(N, DUR)
    Path("subtitles.srt").write_text(
        "".join(
            f"{i + 1}\n{stamp(a)} --> {stamp(b)}\n{s}\n\n"
            for i, (a, b, s) in enumerate(S)
        )
    )
    Path("frames.json").write_text(
        json.dumps([state(f) for f in range(N)], separators=(",", ":"))
    )
    Path("plan.json").write_text(
        json.dumps(
            dict(
                schema_version=1,
                video=dict(
                    width=1080,
                    height=1920,
                    fps=fps,
                    duration=DUR,
                    audio="required",
                    codec="h264",
                    pixel_format="yuv420p",
                ),
                shots=[
                    dict(
                        id=k,
                        start=A[k] / fps,
                        end=E[k] / fps,
                        purpose=" / ".join(x[0] for x in lines),
                        focal_subject=lines[0][0],
                        camera_reason="先看源位置，再读放大区，中央存储区位置固定",
                    )
                    for k, _, lines in parts
                ],
                events=[],
                sound_cues=[],
                text=[],
            ),
            ensure_ascii=False,
            indent=2,
        )
    )
