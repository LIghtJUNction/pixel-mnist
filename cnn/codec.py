"""96 by 32 cells, 10 physical pixels per side. Each page spans ten video frames."""

import numpy as np, struct, zlib, cv2, hashlib
from pathlib import Path

SIZE = 108650
COUNT = 143
PAGES = 155


def packets(b):
    assert len(b) == SIZE
    parts = np.frombuffer(b.ljust(COUNT * 760, b"\0"), np.uint8).reshape(COUNT, 760)
    rows = list(parts) + [
        np.bitwise_xor.reduce(parts[i : i + 12], axis=0) for i in range(0, COUNT, 12)
    ]
    for i, d in enumerate(rows):
        head = b"CNN" + bytes([i]) + d.tobytes()
        yield head + struct.pack("<I", zlib.crc32(head))


def paint(page):
    v = np.frombuffer(page, np.uint8)
    cells = (v[:, None] >> [6, 4, 2, 0]) & 3
    return (24 + cells * 68).astype("uint8").reshape(32, 96).repeat(10, 0).repeat(10, 1)


def read(frame):
    h, w = frame.shape[:2]
    s = np.zeros((32, 96))
    for j in [-2, 0, 2]:
        for i in [-2, 0, 2]:
            y = ((1165 + 10 * np.arange(32) + j) * h / 1920).astype(int)
            x = ((65 + 10 * np.arange(96) + i) * w / 1080).astype(int)
            s += frame[y[:, None], x].mean(2)
    q = np.clip(np.rint((s / 9 - 24) / 68), 0, 3).astype("u1")
    p = (q.reshape(-1, 4) @ [64, 16, 4, 1]).astype("u1").tobytes()
    if (
        p[:3] == b"CNN"
        and p[3] < PAGES
        and zlib.crc32(p[:-4]) == int.from_bytes(p[-4:], "little")
    ):
        return p[3], p[4:-4]


def restore(rows):
    for j in range(12):
        group = range(12 * j, min(12 * j + 12, COUNT))
        miss = [n for n in group if n not in rows]
        if len(miss) == 1 and COUNT + j in rows:
            rows[miss[0]] = np.bitwise_xor.reduce(
                [
                    np.frombuffer(rows[i], np.uint8)
                    for i in [COUNT + j, *group]
                    if i in rows
                ],
                axis=0,
            ).tobytes()
    if all(i in rows for i in range(COUNT)):
        return b"".join(rows[i] for i in range(COUNT))[:SIZE]


def extract(path, all_frames=False):
    cap = cv2.VideoCapture(str(path))
    rows = {}
    cnt = valid = 0
    while cap.grab():
        cnt += 1
        if not all_frames and cnt % 5 != 3:
            continue
        ok, im = cap.retrieve()
        r = read(im) if ok else None
        if r:
            i, d = r
            if i in rows and rows[i] != d:
                raise ValueError("conflicting pages")
            rows[i] = d
            valid += 1
            if not all_frames and len(rows) == COUNT and max(rows) == COUNT - 1:
                break
    cap.release()
    print("frames", cnt, "valid", valid, "pages", len(rows))
    b = restore(rows)
    if b is None:
        raise ValueError("incomplete: use an uncropped original or --all")
    print(hashlib.sha256(b).hexdigest())
    return b


if __name__ == "__main__":
    import sys

    b = extract(sys.argv[1], "--all" in sys.argv)
    Path("decoded.bin").write_bytes(b)
    if "--test" in sys.argv:
        from train import unpack, test, data, xy

        print(test(unpack(b), *xy(data(), "test")), "/ 10000")
