"""Lossless layout in RGB, then a standard H.264 delivery encode."""

import os, subprocess, time, sys

os.environ["OPENBLAS_NUM_THREADS"] = "1"
from run import *
from pixel import decode


def video():
    st = time.time()
    output = "temp/video.mp4"
    cmd = (
        "ffmpeg -nostdin -hide_banner -v error -y -f rawvideo -pix_fmt rgb24 -s 1080x1920 -r 30 -i - -vf scale=out_color_matrix=bt709:flags=accurate_rnd+full_chroma_int,format=yuv420p -c:v libx264 -preset veryfast -threads 6 -crf 13 -color_primaries bt709 -color_trc bt709 -colorspace bt709 -g 30 -x264-params aq-mode=1:aq-strength=0.75 -movflags +faststart".split()
        + [output]
    )
    enc = subprocess.Popen(cmd, stdin=subprocess.PIPE, bufsize=8 * 1024 * 1024)
    for f in range(N):
        if f % 300 == 0:
            print(f, pos(f)[0], round(time.time() - st, 1), flush=True)
        im = render(f)
        if f % 8 == 0 or A[pos(f)[0]] == f:
            q, n, e, c = decode(np.array(im.convert("L")))
            assert state(f) == (n, e) and not c, f
        enc.stdin.write(im.tobytes())
    enc.stdin.close()
    if enc.wait():
        raise RuntimeError("encode failed")
    print(time.time() - st, flush=True)


def mux():
    subprocess.run(
        "ffmpeg -y -v error -i temp/video.mp4 -i temp/master.wav -map 0:v -map 1:a -c:v copy -c:a aac -b:a 192k -movflags +faststart -shortest temp/final.mp4".split(),
        check=True,
    )


if __name__ == "__main__":
    if "audio" not in sys.argv:
        video()
    if "video" not in sys.argv:
        mux()
