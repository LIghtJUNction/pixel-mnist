from codebase import *
from timing import *
import qrcode
from pixel import decode
from model import scores

# Use actual quantized checkpoints and re-read the serialized pixels for the two decisions.
q_final = Q[3600].copy()
q_edit = q_final.copy()
q_edit[31, 4, 6] = 0


@lru_cache(16)
def tile(n, e):
    return Image.fromarray(grid(q_edit if e else Q[n], n, e)).convert("RGB")


def recover_image(e):
    y = np.zeros((1920, 1080), np.uint8)
    y[640:1288, 48:960] = np.asarray(tile(3600, e))[:, :, 0]
    return decode(y)[0]


ORIG, MOD = map(recover_image, [0, 1])
SCORES = [scores(H["input"][:1], u)[0] for u in (ORIG, MOD)]
assert [s.argmin() for s in SCORES] == [7, 9]
assert np.array_equal(ORIG.reshape(40, 14, 14), q_final)
DS = np.load("../mnist.npz")
raw7 = DS["x_test"][1164]
# Select illustrative examples from the exact 200 images presented at each step.
rng = np.random.default_rng(1764)
rng.random((40, 196), dtype=np.float32)
batches = rng.permutation(60000).reshape(-1, 200)[:10]
digits = DS["x_train"][batches]
targets = DS["y_train"][batches]
assert np.array_equal(batches[:, 0], H["train_id"][1:11])
# The animated test counter is the prefix count, evaluated in test set order.
hits = np.r_[0, np.cumsum(H["pred"] == DS["y_test"])]
assert hits[-1] == H["acc"][-1]
PROBE = H["input"][0].reshape(14, 14)
REPO = "github.com/LIghtJUNction/pixel-mnist"


def qrimage():
    code = qrcode.QRCode(
        error_correction=qrcode.constants.ERROR_CORRECT_M, box_size=7, border=4
    )
    code.add_data("https://" + REPO)
    code.make(fit=True)
    return code.make_image(fill_color="#11100f", back_color="#ffffff").convert("RGB")


QR = qrimage()
source = Path("../one.py").read_text().splitlines()
snippet = [source[j - 1].strip() for j in [11, 16, 17, 18]]
assert snippet[0] == "Y = 8 + 34 * q"
GRAPH = (34, 32, 30)
GRAY = (104, 99, 89)
LIGHT = (181, 177, 162)
ROUGE = (236, 64, 25)
MUTED = (212, 207, 193)


def theme(k):
    if k in [
        "read",
        "back",
        "div",
        "near",
        "reset",
        "random",
        "train",
        "brighter",
        "tune",
        "trained",
        "win",
        "edit",
        "undo",
        "test",
        "end",
        "bye",
    ]:
        return (INK, PAPER, GOLD, LIGHT)
    return (PAPER, INK, ORANGE, GRAY)


def number(im, x, y, string, z=82, color=INK, anchor="lc", maxw=855):
    return tx(im, x, y, string, z, color, anchor, "n", mw=maxw)


def title(im, tag, word, pal, sz=72):
    bg, ink, red, grey = pal
    box(im, 57, 88, 88, 119, red)
    tx(im, 108, 103, tag, 31, red, "lc")
    tx(im, 958, 104, "PIXEL / MNIST", 29, grey, "rc", "m")
    line(im, [57, 144, 958, 144], ink, 3)
    tx(im, 56, 215, word, sz, ink, "lc", sw=1, mw=900)


def arrow(im, x, y, r, c, w=6):
    line(im, [x, y, r, y], c, w)
    t = 1 if r > x else -1
    line(im, [r - t * 15, y - 15, r, y, r - t * 15, y + 15], c, w)


def topbar(im, k, label, pal):
    bg, ink, red, grey = pal
    tx(im, 55, 102, label, 34, red, "lc")
    tx(im, 953, 102, "PIXEL / MNIST", 29, grey, "rc", "m")
    line(im, [55, 141, 955, 141], ink, 3)


def origin_mark(im, k, accent=GOLD):
    x, y = origin(k)
    # Highlight above and below the target row. No data pixels are painted over.
    box(im, x, y - 7, x + 112, y - 1, accent)
    box(im, x, y + 113, x + 112, y + 119, accent)
    if k % 8 == 7:
        box(im, x + 114, y - 7, x + 120, y + 119, accent)
        ImageDraw.Draw(im).polygon(
            [(987, y + 56), (1011, y + 38), (1011, y + 74)], fill=ROUGE
        )


def storemap(im, n, e, pal, highlight=31):
    box(im, 32, 624, 976, 1304, (5,) * 3)
    im.paste(tile(n, e), (48, 640))
    if highlight is not None:
        origin_mark(im, highlight)


def caption(im, f, pal, n, e):
    bg, ink, red, gray = pal
    cap = next(((a, b, s) for a, b, s in S if a - 3 <= f < b + 2), None)
    if cap:
        a, b, s = cap
        dy = round(8 * (1 - curve((f - a + 3) / 5)))
        tx(im, 511, 1613 + dy, s, 49, ink, "cc", sw=1, mw=882)
    line(im, [57, 1691, 954, 1691], gray, 2)
    box(im, 58, 1724, 78, 1744, red)
    tx(im, 98, 1734, "手动改值" if e else "模型原帧", 28, red, "lc")
    tx(im, 310, 1734, "STEP  %04d" % n, 29, gray, "lc", "m")
    tx(
        im,
        946,
        1734,
        "CRC32  %08X" % checksum(q_edit if e else Q[n]),
        28,
        gray,
        "rc",
        "m",
    )


def lower(im, small, large, pal, red=True, sz=74):
    bg, ink, a, g = pal
    tx(im, 57, 1369, small, 37, g, "lc", mw=895)
    tx(im, 54, 1481, large, sz, (a if red else ink), "lc", sw=1, mw=894)


def square(im, arr, x, y, size, raw=False, mark=False, outline=ORANGE):
    if not raw:
        a = (8 + 34 * arr).astype("uint8")
    else:
        a = arr.astype("uint8")
    size = round(size)
    x = round(x)
    y = round(y)
    pic = (
        Image.fromarray(a).resize((size, size), Image.Resampling.NEAREST).convert("RGB")
    )
    im.paste(pic, (x, y))
    if mark:
        X = x + 6 * size / 14
        Y = y + 4 * size / 14
        u = size / 14
        ring(im, X - 3, Y - 3, X + u + 2, Y + u + 2, outline, 5)


def connector(im, topx, topy, fromy=1056):
    line(im, [964, fromy, 997, fromy, 997, topy, topx, topy], ORANGE, 5)
    box(im, topx - 6, topy - 6, topx + 6, topy + 6, ORANGE)


def subtitle2(im, x, y, c1, c2, pal, sz=66):
    _, ink, red, grey = pal
    tx(im, x, y, c1, sz, ink, "lc", sw=1, mw=930 - x)
    tx(im, x, y + 100, c2, sz, red, "lc", sw=1, mw=930 - x)


def codecard(im, k, t, p, marks, pal):
    bg, ink, red, grey = pal
    intro = k in ["open", "src"]
    topbar(
        im,
        k,
        "开源实验   /   MIT   ·   Python"
        if intro
        else "验证源码   /   one.py   ·   MIT",
        pal,
    )
    if k == "open":
        tx(im, 50, 244, "截一帧，存下", 95, ink, "lc", sw=2, mw=593)
        tx(im, 50, 382, "手写识别模型", 98, red, "lc", sw=2, mw=606)
    elif k == "src":
        tx(im, 50, 244, "8 × 8 个像素", 91, ink, "lc", sw=2, mw=608)
        tx(im, 50, 382, "存一个权重", 98, red, "lc", sw=2, mw=608)
    else:
        tx(
            im,
            52,
            242,
            "下载源码" if k == "end" else "选原帧试试",
            98,
            ink,
            "lc",
            sw=2,
            mw=606,
        )
        tx(
            im,
            52,
            371,
            "打开 index.html" if k == "end" else "把 6 拖到 0",
            76,
            red,
            "lc",
            sw=1,
            mw=603,
        )
    im.paste(QR, (961 - QR.width, 304 - QR.height // 2))
    tx(im, 56, 542, REPO, 42, ink, "lc", "m", mw=901)
    h = 0 if k == "open" else 1 if k == "src" else 2 if k == "end" else 3
    if intro:
        box(im, 32, 1304, 976, 1530, INK)
        tx(im, 67, 1350, "one.py", 33, GOLD, "lc", "m")
        tx(im, 944, 1349, "亮度 Y    /    档位 q    /    权重 w", 31, PAPER, "rc")
        for i, z in enumerate([snippet[0], snippet[2]]):
            tx(
                im,
                68,
                1411 + i * 73,
                z,
                53,
                GOLD if h == i else WHITE,
                "lc",
                "m",
                mw=860,
            )
    else:
        for j, z in enumerate(snippet[1:]):
            hl = (
                (j == 0 and k == "end" and t < marks[1])
                or (j == 1 and k == "end" and t >= marks[1])
                or (j == 2 and k == "bye")
            )
            tx(im, 64, 1351 + 69 * j, z, 53, GOLD if hl else PAPER, "lc", "m", mw=886)


def four(im, t, pal):
    title(im, "约定  01    /    字模", "同一个数字，四种写法", pal, 77)
    for j in range(4):
        a = curve((t - j * 0.13) / 0.65)
        x = 55 + j * 230
        y = 303 + 52 * (1 - a)
        size = round(160 + 44 * a)
        square(im, Q[-1, 28 + j], x + (204 - size) / 2, y, size)
        if t > 4.35 and j == 3:
            ring(im, x - 5, y - 5, x + 208, y + 208, ORANGE, 6)
        tx(
            im,
            x + 100,
            559,
            "0" + str(j + 1),
            39,
            ORANGE if j == 3 else GRAY,
            "cc",
            "m",
        )
    connector(im, 945, 399)
    lower(im, "数字 7     /     第四行的右半边", "一张字模 = 一种写法", pal, sz=73)


def findcell(im, k, t, p, m, pal):
    topbar(
        im,
        k,
        "约定  02    /    定位一个权重"
        if k != "lens"
        else "约定  03    /    放大一个方块",
        pal,
    )
    x = 102
    y = 206
    d = 27
    s = d * 14
    if k == "loc":
        zoomin = curve(t / 0.85)
        XX = int((745 - x) * (1 - zoomin) + x)
        YY = int((310 - y) * (1 - zoomin) + y)
        square(im, Q[-1, 31], XX, YY, 205 + zoomin * 173)
        if zoomin < 0.98:
            connector(im, XX + round(205 + 173 * zoomin), YY + 110)
        if zoomin >= 0.98:
            a = min(5, max(0, int((t - m[1] + 0.10) / 0.21) + 1))
            b = min(7, max(0, int((t - m[1] - 1.22) / 0.18) + 1))
            for j in range(a):
                tx(
                    im,
                    x - 25,
                    y + j * d + d * 0.5,
                    j + 1,
                    25,
                    ORANGE if j == a - 1 else GRAY,
                    "cc",
                    "n",
                )
            for j in range(b):
                tx(
                    im,
                    x + j * d + d * 0.5,
                    y - 27,
                    j + 1,
                    25,
                    ORANGE if j == b - 1 else GRAY,
                    "cc",
                    "n",
                )
            if a:
                ring(im, x - 2, y + (a - 1) * d - 1, x + s + 2, y + a * d + 1, GOLD, 3)
            if b:
                ring(im, x + (b - 1) * d - 1, y - 1, x + b * d + 1, y + s + 1, GOLD, 3)
            if a * b == 35:
                ring(
                    im,
                    x + 6 * d - 4,
                    y + 4 * d - 4,
                    x + 7 * d + 3,
                    y + 5 * d + 3,
                    ROUGE,
                    5,
                )
            subtitle2(
                im, 555, 300, "第 %s 行" % (a or "–"), "第 %s 列" % (b or "–"), pal, 82
            )
            tx(im, 555, 518, "从 1 开始数", 42, GRAY, "lc")
        lower(im, "在上方放大图里找", "先往下，再往右", pal)
    elif k == "ink":
        zoom(im, 3600, 6, 4, x, y, s, 0, False)
        line(
            im,
            [x + 7 * d + 5, y + 4.5 * d, 526, y + 4.5 * d, 554, 301, 591, 301],
            ORANGE,
            5,
        )
        tx(im, 610, 303, "横画", 83, ORANGE, "lc", sw=1)
        if t > m[1] - 0.15:
            tx(im, 552, 438, "笔画越浓", 62, INK, "lc")
            tx(im, 552, 531, "数值越大", 62, INK, "lc")
        if t < m[2] - 0.12:
            lower(im, "第五行  ·  第七列", "这一小格存什么？", pal)
        else:
            lower(im, "模型学到的笔画强度", "这个数叫「权重」", pal)
    else:
        a = curve((t - 0.13) / 1.46)
        zoom(im, 3600, 6, 4, x, y, s, a, False)
        cols = max(0, min(8, int((t - m[1]) / 0.145) + 1))
        rows = max(0, min(8, int((t - m[1] - 1.36) / 0.14) + 1))
        for j in range(cols):
            tx(im, x + (j + 0.5) * s / 8, y - 27, j + 1, 30, ORANGE, "cc", "n")
        for j in range(rows):
            tx(im, x - 27, y + (j + 0.5) * s / 8, j + 1, 30, ORANGE, "cc", "n")
        tx(im, 554, 292, "一格", 85, INK, "lc", sw=2)
        number(im, 548, 424, ("%s × %s" % (cols or "–", rows or "–")), 99, ORANGE)
        tx(im, 555, 533, "个像素", 53, GRAY, "lc")
        lower(im, "这块在原帧里的左上角", "x = 896     y = 1032", pal, False, 70)


def matrix(im, x, y, d, value, p, paint=False, reading=False):
    for i in range(64):
        c = i % 8
        r = i // 8
        X = x + d * c
        Y = y + d * r
        active = i < round(p * 64)
        g = value if (active or not paint) else 43
        box(im, X, Y, X + d - 1, Y + d - 1, (g, g, g))
        if not paint and not reading:
            ring(im, X, Y, X + d, Y + d, GRAY, 1)
        if active and (paint or reading):
            tx(
                im,
                X + d * 0.5,
                Y + d * 0.5,
                value,
                19,
                INK if g > 105 else WHITE,
                "cc",
                "m",
            )
    ring(
        im,
        x - 4,
        y - 4,
        x + d * 8 + 2,
        y + d * 8 + 2,
        ORANGE if not reading else GOLD,
        5,
    )


def patch(im, k, t, p, m, pal):
    bg, ink, red, grey = pal
    topbar(
        im,
        k,
        {
            "repeat": "约定  03    /    一格只存一个数",
            "paint": "写入    /    填满这一格",
            "read": "读回    /    先量亮度",
        }[k],
        pal,
    )
    x = 100
    y = 205
    d = 47
    if k == "repeat":
        a = curve((t - 0.16) / 2.45)
        matrix(im, x, y, d, 212, a, False, False)
        if a < 1:
            for i in range(round(a * 64)):
                X = x + i % 8 * d
                Y = y + i // 8 * d
                box(im, X + 18, Y + 18, X + 29, Y + 29, ORANGE)
        number(im, 548, 283, "%02d" % round(64 * a), 128, red)
        tx(im, 552, 410, "个像素", 65, ink, "lc")
        tx(im, 552, 522, "同一种灰", 59, grey, "lc")
        lower(im, "为什么用这么大一块？", "方便压缩后取平均", pal, True, 74)
    else:
        r = k == "read"
        a = curve((t - (0.23 if not r else 1.72)) / (2.83 if not r else 2.91))
        matrix(im, x, y, d, 212, a, paint=not r, reading=r)
        tx(im, 547, 268, "平均亮度" if r else "目标亮度", 58, ink, "lc")
        number(im, 536, 437, "212" if not r or a > 0.88 else "...", 155, red)
        if r:
            tx(im, 546, 546, "取近似值", 36, grey, "lc")
            lower(
                im, "one.py   /   灰度图中的 8 × 8 方块", "Y = cell.mean()", pal, sz=63
            )
        else:
            lower(im, "一个档位，写满 64 个像素", "6   →   亮度 212", pal, True, 83)


def swatches(im, y, sel, pal, labels=True, num=8, aglow=True):
    bg, ink, red, grey = pal
    for i in range(8):
        v = 8 + 34 * i
        x = 60 + 113 * i
        if i >= num:
            ring(im, x, y, x + 98, y + 100, MUTED, 2)
            continue
        box(im, x, y, x + 99, y + 101, (v, v, v))
        ring(im, x, y, x + 99, y + 101, grey, 1)
        if i == sel:
            ring(im, x - 5, y - 5, x + 104, y + 106, red, 7)
            if aglow:
                box(im, x + 24, y + 115, x + 76, y + 121, red)
        if labels:
            tx(im, x + 49, y - 42, i, 53, red if i == sel else ink, "cc", "n")
            tx(im, x + 49, y + 156, v, 39, red if i == sel else ink, "cc", "m")


def ruler(im, k, t, p, m, pal):
    bg, ink, red, grey = pal
    if k == "scale":
        title(im, "约定  04    /    灰度表", "把灰色排成一把尺", pal)
        if t < m[1]:
            u = curve((t - 0.05) / 1.35)
            x = round(100 - 40 * u)
            y = round(300 + 73 * u)
            array = np.repeat(np.linspace(0, 1, 885)[None, :, None], 3, axis=2)
            array = (212 * (1 - u) + 255 * array * u).astype("uint8")
            im.paste(
                Image.fromarray(array).resize(
                    (round(375 + 515 * u), round(203 - 81 * u))
                ),
                (x, y),
            )
            tx(im, 60, 543, "黑  0", 39, grey, "lc")
            tx(im, 948, 543, "255  白", 39, grey, "rc")
            lower(im, "8 位灰度图", "数值越大，就越亮", pal)
        else:
            n = min(8, 1 + int((t - m[1]) / 0.23))
            swatches(im, 378, -1, pal, False, n)
            tx(im, 61, 543, "暗", 43, grey, "lc")
            tx(im, 947, 543, "亮", 43, grey, "rc")
            lower(im, "从黑到白，挑出八个亮度", "只用 8 种灰", pal, sz=86)
    elif k == "steps":
        title(im, "约定  04    /    灰度表", "上面是档位，下面是亮度", pal, 68)
        idx = (
            min(7, int(t / 0.29))
            if t < m[1]
            else (0 if t < m[2] else min(7, 1 + int((t - m[2]) / 0.37)))
        )
        swatches(im, 365, idx, pal)
        if t < m[1]:
            lower(im, "档位 q", "0 到 7，一共 8 档", pal)
        elif t < m[2]:
            lower(im, "从第 0 档开始", "起点亮度是 8", pal)
        else:
            lower(
                im, "灰度之间留出间隔，抵抗压缩误差", "上面加 1，下面加 34", pal, sz=70
            )
    elif k == "weight":
        title(im, "写入    /    第一步", "0 到 1，分成七等份", pal)
        a = curve((t - m[1] + 0.03) / 1.0)
        number(im, 66, 418, "6 / 7", 120, ink)
        if a > 0.1:
            tx(im, 390, 418, "× 7", 98, red, "lc")
        if a > 0.8:
            arrow(im, 596, 418, 697, ink, 8)
            number(im, 755, 422, "6", 159, red)
        tx(im, 70, 553, "权重 w", 40, grey, "lc")
        if a > 0.8:
            tx(im, 731, 553, "档位 q", 40, red, "lc")
        if t < m[1]:
            for j in range(8):
                val = "0" if j == 0 else ("1" if j == 7 else str(j) + "/7")
                tx(im, 109 + 113 * j, 1348, val, 37, red if j == 6 else ink, "cc", "m")
        swatches(im, 1392, 6 if a > 0.8 or t < m[1] else -1, pal, t >= m[1])
        if t < m[1]:
            tx(im, 510, 1535, "包含两端，一共 8 个取值", 36, grey, "cc")
    elif k == "write":
        idx = min(6, max(0, int((t - 0.82) / 0.735)))
        title(im, "写入    /    第二步", "换成灰度，走六步", pal)
        number(im, 57, 405, "8 + 34 × %d" % idx, 88, ink, maxw=531)
        tx(im, 633, 404, "=", 78, ink, "cc")
        number(im, 702, 403, 8 + 34 * idx, 124, red, maxw=238)
        tx(im, 57, 555, "Y = 8 + 34 * q", 46, grey, "lc", "m")
        swatches(im, 1392, idx, pal)
    elif k == "back":
        step = t >= m[1] - 0.10
        title(im, "读回    /    从亮度退回档位", "先减起点，再除以间隔", pal)
        tx(im, 59, 374, "212 − 8  =  204", 83, grey if step else red, "lc", sw=1)
        if step:
            tx(im, 59, 522, "204 ÷ 34  =  6", 82, red, "lc", sw=1)
        swatches(im, 1392, 6, pal)
    elif k == "div":
        title(im, "读回    /    从档位退回权重", "最后一步，除以 7", pal)
        number(im, 64, 416, "6 ÷ 7", 113, ink)
        if t >= m[1] - 0.06:
            tx(im, 446, 418, "=", 81, ink, "cc")
            number(im, 569, 420, "6 / 7", 127, red)
        lower(
            im, "最高档是 7，除以 7 就回到 0 到 1", "212   →   6   →   6/7", pal, sz=72
        )
    else:
        title(im, "试一次    /    遇到视频压缩", "要是只读到 210 呢？", pal)
        tx(im, 54, 357, "(210 − 8) ÷ 34", 75, ink, "lc", sw=1)
        if t > m[1] - 0.1:
            tx(im, 58, 510, "≈ 5.94", 91, red, "lc", sw=1)
        if t > m[2] - 0.1:
            arrow(im, 472, 510, 608, ink)
            number(im, 711, 507, 6, 126, red)
        if t < m[1]:
            lower(im, "这是一个假设的压缩误差", "212   →   210", pal)
        else:
            lower(
                im,
                "就近选一档",
                "更靠近 5，还是 6？" if t < m[2] else "四舍五入，仍是 6",
                pal,
            )


def whole(im, k, t, p, m, pal):
    bg, ink, red, grey = pal
    if k == "all":
        topbar(im, k, "回到全图    /    一格到一帧", pal)
        if t < m[1] - 0.18:
            a = 1 - curve(t / 1.5)
            zoom(im, 3600, 6, 4, 100, 205, 378, a, False)
            if a < 0.2:
                for j in range(15):
                    line(im, [100 + j * 27, 205, 100 + j * 27, 583], GRAY, 1)
                    line(im, [100, 205 + j * 27, 478, 205 + j * 27], GRAY, 1)
                tx(im, 535, 288, "14 × 14", 85, ink, "lc", sw=1)
                tx(im, 535, 435, "196 格", 91, red, "lc", sw=1)
            lower(im, "把每一小格都读一遍", "一张字模存 196 个数", pal, sz=72)
            origin_mark(im, 31)
        else:
            i = min(9, int((t - m[1] + 0.22) / 0.27))
            for h in range(10):
                x = 58 + h * 91
                box(im, x, 221, x + 79, 332, red if i == h else ink)
                number(im, x + 40, 274, h, 73, bg, "cc")
                for j in range(4):
                    square(im, Q[-1, 4 * h + j], x + 19, 352 + 57 * j, 42)
            x, y = origin(4 * i)
            box(im, x, y - 6, x + 448, y, GOLD)
            box(im, x, y + 112, x + 448, y + 118, GOLD)
            lower(im, "一共有多少张？", "10 × 4   =   40 张", pal)
    else:
        title(im, "回到全图    /    一个完整模型", "这一帧能存多少？", pal)
        tx(im, 57, 355, "40 张字模  ×  196 格", 59, ink, "lc")
        number(im, 52, 510, "7,840", 142, red)
        tx(im, 521, 517, "个权重", 76, ink, "lc")
        if t < m[1] - 0.08:
            lower(im, "在方格里的是推理用的权重", "每格 8 档，占 3 位", pal, sz=72)
        else:
            ring(im, 50, 1242, 957, 1294, ROUGE, 5)
            line(im, [814, 1295, 814, 1364, 734, 1364], ORANGE, 6)
            lower(im, "底部的黑白条纹", "校验带  /  查错与纠错", pal, sz=72)


def trace(im, n, pal):
    bg, ink, red, grey = pal
    # Dots use real prior steps as anchors. The curve shows the target code on this interval.
    X = 68
    Y = 1494
    W = 826
    Hh = 107
    upto = 105 if n <= 105 else (300 if n <= 300 else 3600)

    def xpos(j):
        return X + W * (j / upto)

    def ypos(j):
        return Y - int(Q[j, 31, 4, 6]) * Hh / 7

    tx(im, 62, 1349, "这一格的档位", 35, grey, "lc")
    tx(im, 941, 1349, "第 %d 步" % n, 36, red, "rc")
    for j in range(0, 8):
        y = Y - j * Hh / 7
        if j in (0, 3, 6):
            line(im, [X, y, X + W, y], (71, 66, 57), 2)
    coords = []
    for j in range(0, n + 1):
        if j and Q[j, 31, 4, 6] == Q[j - 1, 31, 4, 6] and j < n:
            continue
        if j:
            coords += [xpos(j), ypos(j - 1)]
        coords += [xpos(j), ypos(j)]
    if len(coords) > 2:
        line(im, coords, red, 4)
    x = xpos(n)
    y = ypos(n)
    ImageDraw.Draw(im).ellipse((x - 9, y - 9, x + 9, y + 9), fill=red)
    number(im, x + 27, y - 1, int(Q[n, 31, 4, 6]), 42, red)
    tx(im, 63, 1532, "起点", 24, grey, "lc")
    tx(im, 899, 1532, "%d 步" % upto, 24, grey, "rc")


def learn(im, k, t, p, m, pal, n):
    bg, ink, red, grey = pal
    q = int(Q[n, 31, 4, 6])
    g = 8 + 34 * q
    if k == "reset":
        title(im, "训练    /    倒回起点", "权重是从哪儿来的？", pal)
        for j in range(4):
            square(im, Q[n, 28 + j], 57 + 230 * j, 330, 204)
        lower(im, "从练完的模型往回看", "第 %d 步" % n, pal)
    elif k == "train":
        title(im, "训练    /    200 张一批", "让相近的写法靠拢", pal)
        # At step 0, preview the first batch before the update is applied.
        batch = max(0, n - 1)
        if t < m[1]:
            row = int(t / 0.46) * 8
            for j in range(8):
                square(im, digits[batch, row + j], 57 + j * 113, 306, 98, True)
                number(
                    im, 104 + 113 * j, 458, int(targets[batch, row + j]), 49, red, "cc"
                )
            tx(
                im,
                60,
                557,
                "第 %d 批的 8 张图   /   下方是正确答案" % (batch + 1),
                36,
                grey,
                "lc",
            )
        else:
            sevens = digits[batch, targets[batch] == 7]
            for j in range(8):
                square(im, sevens[j], 57 + j * 113, 306, 98, True)
            tx(im, 58, 460, "这一批里，有 %d 张 7" % len(sevens), 49, red, "lc")
            tx(
                im,
                60,
                553,
                "写法越像哪张字模，对它的影响通常就越大",
                36,
                ink,
                "lc",
                mw=894,
            )
        trace(im, n, pal)
    else:
        topbar(
            im,
            k,
            {
                "random": "训练    /    随机起点",
                "brighter": "训练    /    盯住横画上的这格",
                "tune": "训练    /    调整容易混淆的写法",
                "trained": "训练结束    /    第 3,600 步",
            }[k],
            pal,
        )
        square(im, Q[n, 31], 73, 192, 389, False, True, GOLD)
        line(im, [271, 317, 487, 317, 511, 281, 559, 281], red, 5)
        box(im, 566, 195, 730, 359, (g, g, g))
        ring(im, 566, 195, 730, 359, red, 4)
        number(im, 767, 280, q, 116, red)
        tx(im, 862, 298, "档", 47, ink, "lc")
        tx(im, 549, 437, "亮度  %d" % g, 62, ink, "lc", sw=1)
        tx(im, 551, 540, "权重  %d / 7" % q, 49, grey, "lc")
        if k == "random":
            lower(im, "第 0 步   /   10,000 张测试图", "准确率  11.62%", pal)
        elif k == "trained":
            lower(im, "12 轮   /   60,000 张训练图", "第 6 档  →  亮度 212", pal, sz=73)
        else:
            trace(im, n, pal)


def pair(im, a, x, y, label, size, pal, frame=False, select=True):
    bg, ink, red, grey = pal
    square(im, a, x, y, size, True, select, red)
    if frame:
        ring(im, x - 2, y - 2, x + size + 2, y + size + 2, red, 4)
    tx(im, x + size / 2, y + size + 49, label, 36, ink, "cc", mw=size + 87)


def infer_scene(im, k, t, p, m, pal, e):
    bg, ink, red, grey = pal
    if k == "input":
        topbar(im, k, "推理    /    从原帧读出模型", pal)
        tx(im, 58, 217, "这张图，写的是几？", 72, ink, "lc", sw=1)
        size = 246
        pair(im, raw7, 104, 294, "测试图 #1164", size, pal, False, False)
        if t >= m[1] - 0.20:
            arrow(im, 419, 418, 587, red)
            pair(im, PROBE * 255, 660, 294, "居中、校正倾斜", size, pal, False, False)
        lower(im, "画面读回  /  CRC32  B0228067", "28 × 28    →    14 × 14", pal, sz=76)
    elif k == "compare":
        topbar(im, k, "推理    /    以横画上的一格为例", pal)
        tx(im, 53, 211, "每个位置，差了多少？", 67, ink, "lc", sw=1)
        for j, (a, b) in enumerate(
            [
                (PROBE * 255, "输入"),
                (q_final[31] * 34 + 8, "字模"),
                ((PROBE - q_final[31] / 7) ** 2 * 255, "差值的平方"),
            ]
        ):
            if j == 2 and t < m[1] - 0.1:
                continue
            X = 57 + 337 * j
            pair(im, a, X, 305, b, 221, pal, False)
            if j != 2:
                tx(im, X + 278, 410, ["−", "→"][j], 61, red, "cc")
        if t < m[1]:
            tx(im, 835, 411, "?", 142, red, "cc", "n")
        if t < m[1]:
            lower(
                im, "同一个位置   /   输入 − 权重", "0.571 − 0.857 ≈ −0.286", pal, sz=62
            )
        elif t < m[2]:
            lower(im, "横画这一格，对总分的贡献", "(−0.286)²  ≈  0.082", pal, sz=70)
        else:
            lower(im, "196 格的差值平方相加", "总分 6.604，越小越像", pal, sz=70)
    elif k in ("win", "edit", "undo"):
        topbar(
            im,
            k,
            {
                "win": "推理    /    选一张容易认混的图",
                "edit": "手动实验    /    只改一个权重",
                "undo": "恢复原值    /    同一张输入",
            }[k],
            pal,
        )
        pair(im, raw7, 55, 205, "输入 #1164", 287, pal, False, False)
        if k == "win":
            pair(im, PROBE * 255, 393, 242, "校正后", 207, pal, False, True)
        else:
            a = 8 if e else 212
            box(im, 396, 240, 608, 452, (a,) * 3)
            ring(im, 395, 239, 608, 452, red, 4)
            tx(im, 502, 348, a, 79, WHITE if e else INK, "cc", "n")
            tx(im, 503, 505, "第 %d 档" % (0 if e else 6), 39, red, "cc")
        tx(im, 806, 220, "识别结果", 45, ink, "cc")
        number(im, 810, 411, int(SCORES[e].argmin()), 311, red, "cc")
        for j in range(2):
            digit = [7, 9][j]
            x = 55 + j * 470
            win = SCORES[e].argmin() == digit
            box(im, x, 1336, x + 422, 1474, red if win else GRAPH)
            tx(im, x + 56, 1404, digit, 80, INK if win else ink, "cc", "n")
            tx(
                im,
                x + 254,
                1404,
                f"{SCORES[e][digit]:.3f}",
                75,
                INK if win else ink,
                "cc",
                "m",
            )
        tx(
            im,
            53,
            1525,
            "平方距离越小越像"
            if k == "win"
            else "特选临界样本   /   改一格影响了 6 张测试图",
            37,
            grey,
            "lc",
            mw=899,
        )
    elif k == "test":
        title(im, "测试集    /    使用未修改的模型", "一万张，认对多少？", pal)
        tested = round(10000 * curve((t - 0.16) / 2.42))
        number(im, 50, 422, "{:,}".format(hits[tested]), 155, red, maxw=477)
        tx(im, 549, 443, "/ {:,}".format(tested), 86, ink, "lc", "m", mw=402)
        tx(im, 62, 561, "认对张数   /   已测张数      ·      MNIST", 36, grey, "lc")
        if t >= m[1] - 0.16:
            lower(im, "还有 260 张认错了", "准确率   97.40%", pal, sz=86)
        else:
            lower(im, "按相同规则逐张比较", "40 张字模，选最像的", pal, sz=72)
