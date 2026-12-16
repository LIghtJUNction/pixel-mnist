"""Run from the project directory. Only this script needs training data."""

import os

for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"
from pathlib import Path
import urllib.request, hashlib, time
import numpy as np
from model import *


def data():
    p = Path("mnist.npz")
    if not p.exists():
        urllib.request.urlretrieve(
            "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz", p
        )
    if (
        hashlib.sha256(p.read_bytes()).hexdigest()
        != "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1"
    ):
        raise ValueError("Unexpected MNIST archive")
    return np.load(p)


def train(x, y, epochs, seed, save):
    """One pass of supervised competitive learning, then discriminative
    fine-tuning using straight-through 3-bit quantization and Adam.
    Each class owns four rows, each row is a learned 14x14 prototype.
    """
    rng = np.random.default_rng(seed)
    w = rng.random((40, 196), dtype=np.float32)
    m, v = np.zeros_like(w), np.zeros_like(w)
    step = 0
    seen = 0
    t = 0
    save(w, 0, 0, 0, 0, 0)
    for ep in range(epochs):
        indices = rng.permutation(len(y))
        for i in range(0, len(y), 200):
            ids = indices[i : i + 200]
            z = x[ids]
            k = y[ids]
            n = len(z)
            step += 1
            seen += n
            rows = np.arange(n)
            if ep == 0:
                # For the true class, find the nearest of four candidates.
                # Soft assignments with column balancing during startup prevent collapse.
                d = distance(z, w).reshape(n, 10, 4)[rows, k]
                a = np.zeros((n, 40), dtype="f")
                tmp = max(0.29, 2.4 * (1 - i / 18000))
                p = np.exp((d.min(1, keepdims=True) - d) / tmp)
                p /= p.sum(1, keepdims=True)
                a[rows[:, None], 4 * k[:, None] + np.arange(4)] = p
                if step <= 85:
                    for _ in range(4):
                        a /= a.sum(0, keepdims=True).clip(0.0001)
                        a /= a.sum(1, keepdims=True).clip(0.0001)
                g = a.T @ z / a.sum(0)[:, None].clip(0.001)
                # Decaying step for the squared distance objective.
                rate = 0.048 if step <= 50 else 0.14 if step <= 130 else 0.06
                w += rate * (g - w) * (a.sum(0)[:, None] > 0.01)
            else:
                t += 1
                u = quantize(w).astype("f") / 7
                d = distance(z, u)
                # CE on class scores log(sum_j exp(-beta * ||x-Wcj||^2)).
                # Add small center loss on the target prototypes.
                beta = 1.75
                prob = np.exp(-beta * (d - d.min(1, keepdims=True)))
                prob /= prob.sum(1, keepdims=True)
                target = np.zeros_like(prob)
                block = 4 * k[:, None] + np.arange(4)
                dt = d[rows[:, None], block]
                pos = np.exp(-beta * (dt - dt.min(1, keepdims=True)))
                target[rows[:, None], block] = pos / pos.sum(1, keepdims=True)
                a = target * 1.006 - prob
                grad = (u * a.sum(0)[:, None] - a.T @ z) * (2 * beta / n)
                m = 0.9 * m + 0.1 * grad
                v = 0.999 * v + 0.001 * grad**2
                rate = 0.008 * (
                    0.06
                    + 0.94
                    * 0.5
                    * (1 + np.cos(np.pi * t / ((epochs - 1) * np.ceil(len(y) / 200))))
                )
                w -= rate * m / (1 - 0.9**t) / (np.sqrt(v / (1 - 0.999**t)) + 1e-7)
                np.clip(w, 0, 1, out=w)
            save(w, step, seen, ep + 1, ids[0], ids[-1])
    return quantize(w)


if __name__ == "__main__":
    import argparse

    par = argparse.ArgumentParser()
    par.add_argument(
        "--dev", action="store_true", help="hold the last 5000 training samples out"
    )
    args = par.parse_args()
    ds = data()
    X = prepare(ds["x_train"])
    Y = ds["y_train"].astype(int)
    if args.dev:
        X, Z = X[:55000], X[55000:]
        Y, L = Y[:55000], Y[55000:]
    else:
        Z = prepare(ds["x_test"])
        L = ds["y_test"]
    history = []

    def save(w, step, seen, ep, first, last):
        if step <= 300 or step % 10 == 0:
            q = quantize(w)
            pred = infer(Z, q)
            acc = (pred == L).sum()
            history.append((q, step, seen, ep, acc, first, last))
            if (
                step in [0, 1, 5, 10, 20, 30, 40, 50, 75, 100, 150, 200, 250]
                or step % 300 == 0
            ):
                print(
                    f"step={step:5} ep={ep:2} seen={seen:7} correct={acc}/{len(L)}",
                    flush=True,
                )

    q = train(X, Y, 12, 1764, save)
    np.savez_compressed(
        "dev.npz" if args.dev else "run.npz",
        **dict(
            zip(
                ["q", "step", "seen", "ep", "acc", "first", "last"],
                map(np.array, zip(*history)),
            )
        ),
    )
    print("final", np.mean(infer(Z, q) == L))
