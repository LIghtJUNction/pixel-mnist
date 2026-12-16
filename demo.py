import numpy as np
import cv2
from scipy.interpolate import CubicSpline


def stroke(t=1.0, size=280):
    pts = np.array(
        [
            [0.242, 0.225],
            [0.347, 0.17],
            [0.526, 0.124],
            [0.666, 0.135],
            [0.734, 0.195],
            [0.70, 0.29],
            [0.565, 0.404],
            [0.414, 0.479],
            [0.435, 0.482],
            [0.61, 0.467],
            [0.725, 0.50],
            [0.76, 0.621],
            [0.69, 0.748],
            [0.56, 0.836],
            [0.414, 0.874],
            [0.291, 0.846],
            [0.206, 0.78],
        ]
    )
    ar = np.r_[0, np.linalg.norm(np.diff(pts, axis=0), axis=1).cumsum()]
    line = CubicSpline(ar / ar[-1], pts, axis=0)(np.linspace(0, 1, 300))
    a = np.zeros((size, size), np.uint8)
    for i, p in enumerate(line[: int(t * 300)]):
        thick = 0.042 + 0.008 * np.sin(i / 28) - 0.012 * (abs(i / 150 - 1) ** 6)
        cv2.circle(
            a,
            tuple(np.rint(p * size).astype(int)),
            int(thick * size),
            255,
            -1,
            cv2.LINE_AA,
        )
    return a


def three():
    return cv2.resize(stroke(), (28, 28), interpolation=cv2.INTER_AREA)


if __name__ == "__main__":
    from model import *

    h = np.load("run.npz")
    z = prepare(three()[None])
    q = h["q"][-1]
    print("3 demo", scores(z, q), distance(z, q / 7).argmin())
