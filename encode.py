"""Draw the last training state on a plain 9:16 frame, or write the full training movie."""

import argparse
import cv2
import numpy as np
from pixel import grid, checksum, X, Y


def draw(q, n, edit=False):
    im = np.full((1920, 1080), 245, np.uint8)
    im[Y : Y + 648, X : X + 912] = grid(q.reshape(40, 14, 14), int(n), edit)
    cv2.putText(
        im, "PIXEL / MNIST", (48, 280), cv2.FONT_HERSHEY_DUPLEX, 3.6, 16, 7, cv2.LINE_AA
    )
    label = f"STEP {n:04d}    CRC32 {checksum(q):08X}"
    cv2.putText(im, label, (48, 525), cv2.FONT_HERSHEY_DUPLEX, 1.9, 16, 3, cv2.LINE_AA)
    return im


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--movie",
        action="store_true",
        help="render every state from history.npz with ffmpeg",
    )
    opt = ap.parse_args()
    if opt.movie:
        import subprocess

        h = np.load("history.npz")
        ff = subprocess.Popen(
            "ffmpeg -y -loglevel error -f rawvideo -pix_fmt gray -s 1080x1920 -r 30 -i - -c:v libx264 -preset veryfast -crf 13 -g 15 -pix_fmt yuv420p -movflags +faststart steps.mp4".split(),
            stdin=subprocess.PIPE,
        )
        for j, q in enumerate(h["q"]):
            ff.stdin.write(draw(q, j).tobytes())
        ff.stdin.close()
        if ff.wait():
            raise SystemExit("ffmpeg failed")
    else:
        h = np.load("run.npz")
        if not cv2.imwrite("frame.png", draw(h["q"][-1], int(h["step"][-1]))):
            raise OSError("frame.png")
