"""Read a single square from a full-resolution MP4 or PNG. This tiny
demonstration omits error correction. For untrusted frames use verify.py.
"""

import sys
import cv2


def encode(q):
    # Store a legal code 0..7 as a full-range, achromatic RGB intensity.
    Y = 8 + 34 * q
    return Y


def read(cell):
    Y = cell.mean()
    q = round((Y - 8) / 34)
    w = q / 7
    return Y, q, w


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("python one.py demo.mp4 [zero_based_frame]")
    cap = cv2.VideoCapture(sys.argv[1])
    if len(sys.argv) > 2:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(sys.argv[2]))
    ok, frame = cap.read()
    cap.release()
    if not ok or frame.shape[:2] != (1920, 1080):
        sys.exit("Use a complete 1080 x 1920 frame for this example")
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    cell = gray[1032:1040, 896:904]
    Y, q, w = read(cell)
    print(cell)
    print(f"mean={Y:.3f}, q={q}, w={w:.6f}, encoded={encode(q)}")
