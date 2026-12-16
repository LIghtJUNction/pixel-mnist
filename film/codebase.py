from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from functools import lru_cache
import math, numpy as np, sys, cv2

sys.path.insert(0, str(Path("..").resolve()))
from pixel import grid, checksum, origin

cv2.setNumThreads(1)
PAPER = (247, 244, 232)
INK = (19, 18, 16)
ORANGE = (215, 53, 19)
GOLD = (255, 210, 33)
WHITE = (255, 253, 241)
BLACK = (8,) * 3
F = {
    "b": "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "r": "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "n": "/usr/share/fonts/truetype/artifacts/space-grotesk/SpaceGrotesk_700Bold.ttf",
    "m": "/usr/share/fonts/truetype/artifacts/dm-mono/DMMono_400Regular.ttf",
    "u": "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
}
# Local licensed font subset in the downloadable production bundle.
for key, local in {
    "b": "SC-Bold.otf",
    "r": "SC-Regular.otf",
    "n": "SpaceGrotesk_700Bold.ttf",
    "m": "DMMono_400Regular.ttf",
    "u": "DejaVuSansMono.ttf",
}.items():
    if (Path("fonts") / local).exists():
        F[key] = str(Path("fonts") / local)
if not Path(F["n"]).exists():
    F["n"] = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
if not Path(F["m"]).exists():
    F["m"] = F["u"]
H = dict(np.load("../history.npz"))
Q = H["q"]
Q = Q.reshape(-1, 40, 14, 14)


def curve(x):
    x = min(max(0, x), 1)
    return x * x * (3 - 2 * x)


def base(col=PAPER):
    return Image.new("RGB", (1080, 1920), col)


@lru_cache(120)
def font(f, size):
    return ImageFont.truetype(F[f], size, index=2 if F[f].endswith(".ttc") else 0)


@lru_cache(1300)
def mask(s, z, f, sw):
    ft = font(f, z)
    l, t, r, b = ft.getbbox(s, stroke_width=sw)
    im = Image.new("L", (r - l + 2, b - t + 2))
    ImageDraw.Draw(im).text((1 - l, 1 - t), s, 255, font=ft, stroke_width=sw)
    return im.crop(im.getbbox()) if im.getbbox() else im


def tx(im, x, y, s, z, c=INK, an="lt", f="b", sw=0, mw=910):
    a = mask(str(s), int(z), f, sw)
    w, h = a.size
    if w > mw:
        a = a.resize((mw, round(mw * h / w)), Image.Resampling.LANCZOS)
        w, h = a.size
    x = round(x - w * dict(l=0, c=0.5, r=1)[an[0]])
    y = round(y - h * dict(t=0, c=0.5, b=1)[an[1]])
    im.paste(c, (x, y, x + w, y + h), a)
    return w


def box(im, l, t, r, b, c):
    im.paste(c, tuple(round(v) for v in (l, t, r, b)))


def ring(im, l, t, r, b, c, w):
    ImageDraw.Draw(im).rectangle(
        tuple(round(v) for v in (l, t, r, b)), outline=c, width=w
    )


def line(im, pts, c=INK, w=3):
    ImageDraw.Draw(im).line([round(v) for v in pts], fill=c, width=w, joint="curve")


@lru_cache(20)
def block(n):
    return Image.fromarray(grid(Q[n], n)).convert("RGB")


def anchor(im, n, k=None):
    box(im, 32, 624, 976, 1304, (5,) * 3)
    im.paste(block(n), (48, 640))
    if k is not None:
        x, y = origin(k)
        ring(im, x - 3, y - 3, x + 114, y + 114, GOLD, 4)


def zoom(im, n, c, r, x0, y0, span, p, label=True, k=31):
    # Crop the magnified prototype about the same target until a single cell fills the lens.
    a = Q[n, k]
    side = span * (14**p)
    d = side / 14
    x = x0 - c * (side - span) / 13
    y = y0 - r * (side - span) / 13
    surf = Image.new("RGB", (span, span), BLACK)
    for u in range(14):
        for v in range(14):
            X = x - x0 + u * d
            Y = y - y0 + v * d
            if X >= span or Y >= span or X + d < 0 or Y + d < 0:
                continue
            g = int(a[v, u]) * 34 + 8
            box(surf, X, Y, X + d, Y + d, (g, g, g))
            if p < 0.65 and label:
                tx(
                    surf,
                    X + d / 2,
                    Y + d / 2,
                    a[v, u],
                    int(min(52, 0.52 * d)),
                    INK if g > 125 else WHITE,
                    "cc",
                    "m",
                )
    x1 = round(x + c * d)
    y1 = round(y + r * d)
    if p > 0.60:
        for j in range(1, 8):
            h = tuple(int(212 * (1 - curve((p - 0.6) / 0.4) * 0.8)) for _ in range(3))
            line(
                surf,
                [x1 - x0 + j * d / 8, y1 - y0, x1 - x0 + j * d / 8, y1 - y0 + d],
                h,
                2,
            )
            line(
                surf,
                [x1 - x0, y1 - y0 + j * d / 8, x1 - x0 + d, y1 - y0 + j * d / 8],
                h,
                2,
            )
    im.paste(surf, (x0, y0))
    ring(im, x1 - 3, y1 - 3, x1 + d + 2, y1 + d + 2, ORANGE, 5)
