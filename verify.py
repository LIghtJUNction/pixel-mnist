"""Decode an actual frame, optionally test it on MNIST or audit every frame.
The reader never loads training weights to predict a digit.
"""

import argparse
from pathlib import Path
import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import cv2
import numpy as np
from model import prepare, scores, infer
from pixel import checksum, decode

cv2.setNumThreads(1)


def stats(q, images, labels):
    pred = infer(images, q)
    print(f"MNIST: {(pred == labels).sum()} / {len(labels)}")
    alt = q.copy()
    alt[31, 62] = 0
    for tag, model in [("decoded", q), ("local q=0", alt)]:
        d = scores(images[1164:1165], model)[0]
        print(f"{tag} #1164: d7={d[7]:.6f} d9={d[9]:.6f} result={d.argmin()}")
    print(
        "Affected indices when setting this cell to 0:",
        np.flatnonzero(pred != infer(images, alt)).tolist(),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("path", type=Path)
    ap.add_argument(
        "--frame", type=int, default=0, help="zero-based frame index (default 0)"
    )
    ap.add_argument("--all", action="store_true", help="decode and verify every frame")
    ap.add_argument(
        "--test",
        action="store_true",
        help="evaluate the first selected frame via MNIST",
    )
    ap.add_argument(
        "--save",
        type=Path,
        help="export first selected frame as codes, shape (10,4,14,14), .npy",
    )
    ap.add_argument(
        "--history", type=Path, help="also compare each result with history.npz"
    )
    cfg = ap.parse_args()
    if cfg.frame < 0:
        ap.error("provide a nonnegative frame index")
    if cfg.all and cfg.frame:
        ap.error("--all starts at frame 0")
    cap = cv2.VideoCapture(str(cfg.path))
    if not cap.isOpened():
        ap.error("could not open input")
    length = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if cfg.frame:
        cap.set(cv2.CAP_PROP_POS_FRAMES, cfg.frame)
    truth = np.load(cfg.history)["q"].reshape(-1, 40, 196) if cfg.history else None
    count = repairs = edited = 0
    steps = set()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        try:
            q, n, e, c = decode(gray)
        except ValueError as err:
            raise SystemExit(f"Frame {cfg.frame + count}: {err}") from err
        if truth is not None:
            expected = truth[n].copy()
            if e:
                expected[31, 62] = 0
            if not np.array_equal(expected, q):
                raise SystemExit(
                    f"Frame {count + cfg.frame} differs from the expected weights at step {n}"
                )
        if count == 0:
            print(
                f"frame={cfg.frame} step={n} edit={e} crc={checksum(q):08X} q={q[31, 62]} fixed={c}"
            )
            if cfg.save:
                np.save(cfg.save, q.reshape(10, 4, 14, 14))
            if cfg.test:
                from train import data

                ds = data()
                stats(q, prepare(ds["x_test"]), ds["y_test"])
        count += 1
        repairs += int(c > 0)
        edited += e
        steps.add(n)
        if not cfg.all:
            break
    cap.release()
    if not count:
        ap.error("could not read the requested frame")
    if cfg.all and length > 0 and length != count:
        raise SystemExit(f"expected {length} frames, read {count}")
    print(
        f"OK frames={count} distinct_steps={len(steps)} repaired_frames={repairs} edited_frames={edited}"
    )


if __name__ == "__main__":
    main()
