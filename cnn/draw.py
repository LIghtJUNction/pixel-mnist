from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from functools import lru_cache
import math, numpy as np, sys, cv2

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
for k, v in F.items():
    local = Path("fonts") / (
        {"b": "SC-Bold.otf", "r": "SC-Regular.otf"}.get(k, Path(v).name)
    )
    if local.exists():
        F[k] = str(local)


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
