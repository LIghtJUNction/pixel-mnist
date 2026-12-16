"""Parity of each 3-bit cell, protected by 68 odd power sums in GF(2^13).
Most compression errors cross a single quantizer boundary. The checksum is
authoritative even when recovery is attempted. No best-guess model is returned.
"""

from functools import lru_cache
import numpy as np

T = 68
N = 8191
K = 7840


@lru_cache(None)
def tables():
    # x^13 + x^4 + x^3 + x + 1
    ex = np.zeros(N * 2, dtype="int32")
    log = np.zeros(N + 1, dtype="int32")
    v = 1
    for j in range(N):
        ex[j] = ex[j + N] = v
        log[v] = j
        v *= 2
        if v & 8192:
            v ^= 0x201B
    assert len(np.unique(ex)) == N
    return (
        ex,
        log,
        ex[(np.arange(1, 2 * T, 2)[:, None] * np.arange(K)[None, :]) % N].astype(
            "uint16"
        ),
    )


def odd_sums(q):
    return np.bitwise_xor.reduce(tables()[2][:, (q.ravel() & 1) != 0], axis=1)


def parity(q):
    bits = (odd_sums(q)[:, None] >> np.arange(12, -1, -1)) & 1
    a = np.r_[bits.ravel(), np.arange(12) % 2].reshape(-1, 2)
    # Only the parity area uses four widely separated levels.
    return (a @ [2, 1] * 80 + 8).astype("uint8")


def locations(delta):
    if not delta.any():
        return []
    ex, log, _ = tables()
    S = np.zeros(2 * T + 1, dtype="int32")
    S[1::2] = delta
    for j in range(1, T + 1):
        if S[j]:
            S[2 * j] = ex[2 * log[S[j]]]
    # Berlekamp-Massey locator polynomial
    C = np.zeros(T * 2 + 1, dtype="int32")
    C[0] = 1
    B = C.copy()
    length = 0
    shift = 1
    prev = 1
    for n in range(1, T * 2 + 1):
        d = S[n]
        for j in range(1, length + 1):
            if C[j] and S[n - j]:
                d ^= ex[log[C[j]] + log[S[n - j]]]
        if not d:
            shift += 1
            continue
        old = C.copy()
        m = (log[d] - log[prev]) % N
        for j in np.flatnonzero(B):
            if j + shift <= T * 2:
                C[j + shift] ^= ex[log[B[j]] + m]
        if 2 * length <= n - 1:
            length = n - length
            B = old
            prev = d
            shift = 1
        else:
            shift += 1
    if length > T:
        return []
    indices = np.arange(K)
    values = np.ones(K, dtype="int32")
    for l in range(1, length + 1):
        if C[l]:
            values ^= ex[(log[C[l]] - indices * l) % N]
    found = np.flatnonzero(values == 0)
    return found if len(found) == length else []


def recover(q, raw, par):
    pair = np.clip(np.rint((par.ravel() - 8) / 80), 0, 3).astype(int)
    bits = ((pair[:, None] >> np.array([1, 0])) & 1).ravel()[: T * 13]
    ref = bits.reshape(T, 13) @ (1 << np.arange(12, -1, -1))
    loc = locations(odd_sums(q) ^ ref)
    for j in loc:
        old = int(q.flat[j])
        q.flat[j] = old + (
            1 if old == 0 or (old < 7 and raw.flat[j] > 8 + 34 * old) else -1
        )
    return len(loc)
