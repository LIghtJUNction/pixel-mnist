"""PIXEL / 40: the inference code has no embedded weights."""

import numpy as np


def prepare(images):
    """Center the ink and remove horizontal slant by the central moments.
    Bilinearly resample in 28x28, then area pool to 14x14.
    """
    out = []
    a = np.arange(28, dtype=np.float32)
    for off in range(0, len(images), 1024):
        im = images[off : off + 1024].astype(np.float32) / 255
        n = len(im)
        m = im.sum((1, 2)).clip(0.0001)
        cx = (im.sum(1) * a).sum(1) / m
        cy = (im.sum(2) * a).sum(1) / m
        dx = a[None, :] - cx[:, None]
        dy = a[None, :] - cy[:, None]
        s = np.sum(im * dx[:, None, :] * dy[:, :, None], (1, 2)) / np.sum(
            im.sum(2) * dy**2, 1
        ).clip(0.0001)
        yy = cy[:, None, None] + (a - 13.5)[None, :, None]
        xx = (
            cx[:, None, None]
            + (a - 13.5)[None, None, :]
            + s[:, None, None] * (a - 13.5)[None, :, None]
        )
        x = np.floor(xx).astype(np.int32)
        y = np.floor(yy).astype(np.int32)
        b = np.arange(n)[:, None, None]
        r = np.zeros((n, 28, 28), np.float32)
        for i in (0, 1):
            for j in (0, 1):
                X = x + i
                Y = y + j
                r += (
                    im[b, Y.clip(0, 27), X.clip(0, 27)]
                    * (1 - abs(X - xx))
                    * (1 - abs(Y - yy))
                    * ((X >= 0) & (X <= 27) & (Y >= 0) & (Y <= 27))
                )
        out.append(r.reshape(n, 14, 2, 14, 2).mean((2, 4)).reshape(-1, 196))
    return np.vstack(out)


def quantize(w):
    return np.rint(w.clip(0, 1) * 7).astype("uint8")


def distance(x, w):
    return (x * x).sum(1, keepdims=True) + (w * w).sum(1) - 2 * (x @ w.T)


def scores(x, q):
    return (
        distance(x, q.reshape(40, 196).astype("float32") / 7).reshape(-1, 10, 4).min(2)
    )


def infer(x, q):
    return scores(x, q).argmin(1)
