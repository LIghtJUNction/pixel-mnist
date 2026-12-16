"""Every 1080x1920 frame carries the active prototype weights and an integrity strip.
No file metadata, audio, subtitle packet, reference frame or sidecar is used.
"""

import numpy as np, zlib

X, Y = 48, 640
B = 8


def origin(k):
    return X + (k % 8) * 112 + (16 if k % 8 >= 4 else 0), Y + k // 8 * 120


def level(q):
    return (q * 34 + 8).astype(np.uint8)


def checksum(q):
    return zlib.crc32(q.astype("uint8").tobytes()) & 0xFFFFFFFF


from ecc import parity, recover


def sym(q, step, edit):
    crc = checksum(q)
    head = (0x5AD << 45) | (int(bool(edit)) << 44) | (int(step) << 32) | crc
    header = [7 if head & (1 << j) else 0 for j in range(55, -1, -1)] * 2
    tail = parity(q)
    return np.vstack([level(np.array(header)), tail.reshape(4, 112)]).astype(np.uint8)


def grid(q, step, edit=False):
    # 648 x 912 monochrome data patch. Four-pixel-thick highlights fit in gutters.
    p = np.zeros((648, 912), np.uint8) + 8
    for k, w in enumerate(q):
        x, y = origin(k)
        p[y - Y : y - Y + 112, x - X : x - X + 112] = np.repeat(
            np.repeat(level(w).reshape(14, 14), 8, 0), 8, 1
        )
    p[608:648, 8:904] = sym(q, step, edit).repeat(8, 0).repeat(8, 1)
    return p


def read_samples(gray, wide=False):
    h, w = gray.shape[:2]
    u = np.arange(114) * 8 + X + 4
    v = np.arange(81) * 8 + Y + 4
    s = 0.0
    taps = np.linspace(-2.25, 2.25, 6) if wide else [-1.5, -0.5, 0.5, 1.5]
    for dx in taps:
        for dy in taps:
            a = ((v + dy) * (h / 1920)).astype(int)
            b = ((u + dx) * (w / 1080)).astype(int)
            s = s + gray[a[:, None], b].astype("float32")
    return s / (len(taps) ** 2)


def decode(gray):
    try:
        return read_block(read_samples(gray))
    except ValueError:
        return read_block(read_samples(gray, True))


def read_block(block):
    t = np.clip(np.rint((block - 8) / 34), 0, 7).astype("uint8")
    tmeta = block[77:81, 1:113]
    head = 0
    for b in block[76, 1:57] + block[76, 57:113]:
        head = (head << 1) | int(b > 254)
    if head >> 45 != 0x5AD:
        raise ValueError("Missing header. Use an uncropped 9:16 frame.")
    expected = head & 0xFFFFFFFF
    step = head >> 32 & 4095
    edit = (head >> 44) & 1
    q = np.vstack(
        [
            t[
                j // 8 * 15 : j // 8 * 15 + 14,
                j % 8 * 14 + (j % 8 >= 4) * 2 : j % 8 * 14 + (j % 8 >= 4) * 2 + 14,
            ].ravel()
            for j in range(40)
        ]
    )
    corrected = 0
    if checksum(q) != expected:
        raw = np.vstack(
            [
                block[
                    j // 8 * 15 : j // 8 * 15 + 14,
                    j % 8 * 14 + (j % 8 >= 4) * 2 : j % 8 * 14 + (j % 8 >= 4) * 2 + 14,
                ].ravel()
                for j in range(40)
            ]
        )
        corrected = recover(q, raw, tmeta)
    if checksum(q) != expected:
        raise ValueError(f"CRC32 failed at step {step}, try the original file")
    return q, step, edit, corrected
