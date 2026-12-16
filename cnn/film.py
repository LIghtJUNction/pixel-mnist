from draw import *
from timeline import *
from codec import paint, packets
from demo import stroke
import qrcode, struct, bisect, subprocess

BG = (9, 10, 20)
W = (251, 248, 242)
A = (255, 188, 92)
B = (127, 221, 255)
D = (130, 143, 170)
P = (210, 156, 255)
data = Path("3360.bin").read_bytes()
maps = list(packets(data))
pages = [Image.fromarray(paint(b)).convert("RGB") for b in maps]
FTR = dict(np.load("features.npz"))
X = FTR["input"]
W0 = FTR["w0"][:, 0]
K = W0[0]
Z = FTR["11"]
log = np.loadtxt("log.csv", delimiter=",", dtype=int)
grad = np.load("grad1.npz")


def kernel(j):
    a = Path(str(j) + ".bin").read_bytes()
    return (
        np.frombuffer(a[4:148], np.int8).reshape(16, 3, 3)
        * struct.unpack("<f", a[:4])[0]
    )


kernels = [kernel(i) for i, _ in log]
repo = "github.com/LIghtJUNction/pixel-mnist"
qr = qrcode.QRCode(box_size=8, border=4)
qr.add_data("https://" + repo + "/tree/main/cnn")
qr.make(fit=True)
QR = qr.make_image().convert("RGB")


def txt(x, y, s, z=50, c=W, mw=905, f="b", an="cc"):
    tx(im, x, y, s, z, c, an, f, mw=mw)


def num(x, y, s, z=78, c=A, mw=850):
    txt(x, y, s, z, c, mw, "n")


def photo(x, y, size, a, c=W, peak=None):
    a = np.clip(a / (peak or max(float(a.max()), 0.001)), 0, 1)
    pic = Image.fromarray(
        (np.array(BG) + (np.array(c) - BG) * a[:, :, None]).astype("uint8")
    ).resize((size, size), Image.Resampling.NEAREST)
    im.paste(pic, (x, y))


def matrix(x, y, d, a, mark=False, fmt=".2f", scale=0.8):
    for r, row in enumerate(a):
        for j, v in enumerate(row):
            col = A if v >= 0 else B
            u = x + j * d
            l = y + r * d
            box(
                im,
                u,
                l,
                u + d - 5,
                l + d - 5,
                tuple(
                    int(t)
                    for t in np.array(BG)
                    + (0.14 + 0.75 * min(abs(v) / scale, 1)) * (np.array(col) - BG)
                ),
            )
            if d > 75:
                txt(
                    u + d / 2 - 2,
                    l + d / 2 - 3,
                    format(v, fmt),
                    int(0.245 * d),
                    BG if abs(v) / scale > 0.54 else W,
                    d - 12,
                    "m",
                )
    if mark:
        ring(im, x + d - 4, y + d - 4, x + d * 2 - 1, y + d * 2 - 1, W, 5)


def scores(p):
    for i, v in enumerate(Z):
        y = 358 + i * 57
        c = A if i == 3 else D
        num(514, y, i, 40, c)
        w = (v + 28) * 6.3 * curve((p - 0.018 * i) / 0.38)
        box(im, 561, y - 10, 561 + w, y + 10, c)
        if p > 0.5:
            txt(952, y, f"{v:.1f}", 30, c, 83, "m", "rc")


def arrow(x, y, end):
    line(im, [x, y, end, y], D, 4)
    line(im, [end - 17, y - 14, end, y, end - 17, y + 14], D, 4)


def intro(j, t, p):
    if j in (0, 28, 29):
        title = ["视频里藏着", "下载源码", "写个数字"][0 if j == 0 else j - 27]
        txt(55, 228, title, 100, W, 537, "b", "lc")
        txt(
            55,
            363,
            ["卷积神经网络", "打开网页", "让它来猜"][0 if j == 0 else j - 27],
            91,
            A,
            555,
            "b",
            "lc",
        )
        im.paste(QR, (985 - QR.width, 119))
        txt(510, 563, repo, 41, B, 914, "m")
        txt(510, 636, "/tree/main/cnn", 42, D, 886, "m")
        if j == 0:
            txt(510, 765, "把灰格按页拼回模型", 65, W)
            txt(510, 888, "model = unpack(extract(video))", 45, A, 911, "m")
            txt(510, 1005, "四块灰色，存一个 8 位参数", 48, D)
        else:
            for i, s in enumerate(
                ['b = extract("film.mp4")', "net = unpack(b)", "net(x).argmax(1)"]
            ):
                txt(
                    67,
                    767 + 101 * i,
                    s,
                    55,
                    A if i == (2 if j == 29 else 0) else W,
                    898,
                    "m",
                    "lc",
                )
    else:
        if j == 1:
            txt(510, 218, "只给程序一个视频", 78)
            for i in reversed(range(5)):
                x = 168 + i * 45
                y = 430 - i * 26
                box(im, x - 4, y - 4, x + 548, y + 185, B if i == 0 else D)
                im.paste(pages[(int(8 * t) + i) % 143].resize((544, 181)), (x, y))
            txt(511, 743, "MP4    →    108,650 字节", 63, A)
            txt(510, 909, "在浏览器里运行，无需上传", 48, D)
        else:
            txt(510, 222, "再认一次，还是 3" if j == 26 else "我写的是什么？", 76)
            photo(62, 395, 392, stroke(curve(t / 1.8) if j == 2 else 1), W, 255)
            scores(p * 1.8 if j == 26 else max(0, (t - 1.6) / 2))
            txt(255, 932, "预测   3" if p > 0.52 else "输入", 75, A)
            txt(752, 975, "原始分数 + 28 示意长度", 30, D)


def body(j, t, p, r):
    if j in [0, 1, 2, 26, 28, 29]:
        intro(j, t, p)
        return
    titles = [
        "",
        "",
        "",
        "雪花里，哪里有 3？",
        "九个数，能看见边缘吗？",
        "认识一枚卷积核",
        "对齐，相乘，再相加",
        "让小窗口滑过整张图",
        "同一笔迹，不同的响应",
        "从笔画到组合",
        "800 个数怎样投票？",
        "先让它忘掉一切",
        "先猜，再对答案",
        "误差往回传",
        "一次真实的更新",
        "从噪声到识别",
        "装下 108,618 个参数",
        "把小数换成整数",
        "把 63 拆成四组",
        "两位，四种灰",
        "把 63 写进画面",
        "量亮度，再拼回来",
        "一页接着一页",
        "整个模型有多大？",
        "有一页丢了怎么办？",
        "只读视频，重组模型",
        "",
        "它也会认错",
    ]
    txt(511, 210, titles[j], 77, W)
    if j == 3:
        a = pages[int(t * 2) % 155]
        s = int(885 - 780 * curve(p))
        im.paste(
            a.crop((0, 0, s, max(1, s // 2))).resize(
                (900, 450), Image.Resampling.NEAREST
            ),
            (62, 347),
        )
        txt(510, 937, "这些格子存的是计算用的数", 53, A)
    elif j in [4, 5]:
        if j == 4:
            photo(120, 295, 630, X)
            x = 120 + int(22.5 * (4 + 14 * curve(p)))
            y = 295 + 4 * 22.5
            ring(im, x, y, x + 67, y + 67, A, 6)
            line(im, [x + 68, y + 33, 796, y + 33, 796, 685], A, 4)
            matrix(743, 687, 72, K)
            txt(510, 1003, "看 3 的上沿", 50, A)
        else:
            matrix(241, 313, 180, K, True)
            txt(510, 936, "暖色加分，冷色减分", 55, W)
            txt(510, 1022, "第一层  /  01     ·     权重显示到两位小数", 34, D)
    elif j == 6:
        a = X[3:6, 11:14]
        matrix(60, 395, 131, a, False, ".2f", 1)
        matrix(575, 395, 131, K)
        txt(510, 593, "×", 83, A)
        txt(255, 333, "输入亮度", 39, B)
        txt(768, 333, "卷积核", 39, A)
        idx = min(8, int(p * 12))
        x = idx % 3 * 131
        y = idx // 3 * 131
        for l in [60, 575]:
            ring(im, l + x - 3, 392 + y, l + x + 129, 524 + y, W, 5)
        txt(510, 891, "九项求和  +  偏置", 53, D)
        num(510, 1002, "= %.3f" % FTR["0"][0, 3, 11], 83, A)
    elif j == 7:
        photo(55, 390, 420, X)
        loc = min(675, int(curve(p) * 675))
        y, x = divmod(loc, 26)
        ring(im, 55 + x * 15, 390 + y * 15, 100 + x * 15, 435 + y * 15, A, 5)
        arr = FTR["1"][0].copy()
        arr.flat[loc + 1 :] = 0
        photo(563, 404, 390, arr, A, 1.42)
        arrow(488, 602, 547)
        txt(266, 887, "输入 28 × 28", 45)
        txt(765, 887, "响应 26 × 26", 45, A)
        txt(510, 1008, "负数归零，只保留正响应", 42, D)
    elif j in [8, 9]:
        for i in range(8):
            x = 62 + i % 4 * 230
            y = 360 + (i // 4) * 305
            if j == 8:
                matrix(x + 71, y - 20, 22, W0[i])
            else:
                txt(x + 98, y, "L1" if i < 4 else "L2", 35, B if i < 4 else A, 100, "m")
            v = FTR["1"][i] if i < 4 or j == 8 else FTR["4"][i]
            photo(
                x,
                y + 58,
                201,
                v * (np.arange(v.shape[1]) < v.shape[1] * curve(p * 3 - i * 0.08)),
                B if i < 4 else A,
                1.9 if j == 8 else None,
            )
        txt(
            511,
            1002,
            "第一层的 8 张响应图" if j == 8 else "第一层 16 张，第二层 32 张",
            47,
            W,
        )
    elif j == 10:
        for i, (count, x, color) in enumerate(
            [(40, 113, B), (18, 508, P), (10, 900, A)]
        ):
            for a in range(count):
                y = 334 + 564 * a / (count - 1)
                if i < 2:
                    for b in range(0, [18, 10][i], 2):
                        Y = 334 + 564 * b / ([17, 9][i])
                        line(im, [x, y, [508, 900][i], Y], (32, 40, 61), 2)
                        if (a + b) % 5 == 0:
                            z = curve((p * 2.8 - 0.18 * a / count - i) % 2)
                            xx = x + ([508, 900][i] - x) * z
                            yy = y + (Y - y) * z
                            box(im, xx - 3, yy - 3, xx + 3, yy + 3, color)
                box(im, x - 7, y - 6, x + 7, y + 6, color)
            num(x, 970, [800, 128, 10][i], 58, color)
        txt(510, 1047, "32 × 5 × 5 展平    /    连线为示意", 33, D)
    elif j in (11, 15):
        idx = round((1 - curve(p * 1.45)) * 18) if j == 11 else round(curve(p) * 18)
        for i in range(16):
            matrix(79 + i % 8 * 110, 333 + i // 8 * 114, 34, kernels[idx][i])
        txt(512, 643, "更新 %d 次" % log[idx, 0], 50, D)
        num(510, 792, f"{log[idx, 1] / 100:.2f}%", 140, A)
        for i in range(idx):
            line(
                im,
                [
                    90 + 46 * i,
                    1030 - log[i, 1] * 0.012,
                    90 + 46 * (i + 1),
                    1030 - log[i + 1, 1] * 0.012,
                ],
                B,
                5,
            )
        txt(512, 1062, "量化模型 · 测试准确率    /    依次显示训练快照", 31, D)
    elif j == 12:
        u = np.load("grad1.npz")
        photo(280, 291, 450, u["input"][0])
        txt(510, 792, "第 1 批  /  第 1 张", 40, D)
        txt(
            510, 918, "正确标签   " + str(int(u["label"])) if r else "先不看标签", 72, A
        )
        txt(510, 1020, "交叉熵衡量预测和标签的差距", 39, B)
    elif j in [13, 14]:
        if j == 13:
            matrix(260, 308, 168, grad["gradient"][0, 0] * 1000, True, ".3f", 1.9)
            txt(510, 899, "第一枚卷积核的梯度  ×  1,000", 49, B)
            txt(511, 1002, "中间一格   +0.000755", 58, A)
        else:
            matrix(85, 367, 121, grad["before"][0, 0], True, ".3f", 0.35)
            new = grad["before"][0, 0]
            a = new - 0.002 * np.sign(grad["gradient"][0, 0]) - 0.00002 * new
            arrow(465, 552, 550)
            matrix(578, 367, 121, a if r else new, True, ".3f", 0.35)
            txt(510, 849, "0.28297   →   0.28097", 75, A)
            txt(510, 974, "第一次 AdamW 更新   /   量化前", 42, D)
    elif j == 16:
        for i, (name, v) in enumerate(
            zip(
                ["卷积 01", "卷积 02", "全连接 01", "全连接 02"],
                [160, 4640, 102528, 1290],
            )
        ):
            y = 366 + 136 * i
            txt(67, y, name, 47, W, 360, "b", "lc")
            num(806, y, f"{v:,}", 63, A)
            box(
                im,
                65,
                y + 54,
                65 + 870 * math.sqrt(v / 102528) * curve(p * 3 - i * 0.22),
                y + 61,
                B,
            )
        txt(510, 990, "每个参数 1 字节，另存 8 个缩放系数", 43, D)
    elif j == 17:
        matrix(65, 358, 141, K, True)
        txt(737, 439, "0.4118", 79, W)
        txt(737, 566, "÷ 0.006537", 55, B)
        num(735, 713, "≈ 63", 97, A)
        txt(510, 904, "量化整数   +63", 70, A)
        txt(510, 1002, "本组刻度与参数一起存入视频", 39, D)
    elif j in [18, 19, 20, 21]:
        vals = [0, 1, 2, 3] if j == 19 else [0, 3, 3, 3]
        for i, v in enumerate(vals):
            x = 71 + i * 225
            cc = A if i == min(3, int(p * 5)) else W
            txt(x + 95, 394, f"{v:02b}", 98, cc, 187, "m")
            g = 24 + 68 * v
            box(im, x, 511, x + 188, 695, (g,) * 3)
            ring(im, x, 511, x + 188, 695, cc, 5 if cc == A else 2)
            num(x + 94, 604, v, 79, W if v < 2 else BG)
            num(x + 94, 764, g, 50, B)
        txt(
            510,
            900,
            [
                "63  =  00111111",
                "从上到下，二进制、档位、亮度",
                "第 1 页   /   第 49 至 52 格",
                "63  ×  0.006537  ≈  0.4118",
            ][j - 18],
            55,
            A,
        )
        txt(
            510,
            1015,
            [
                "从左到右，每两位一组",
                "相邻的亮度相差 68",
                "每块 10 × 10 像素，四块存 1 字节",
                "就近取档，反向拼回 8 位",
            ][j - 18],
            42,
            D,
        )
    elif j in [22, 23, 24, 25]:
        if j == 22:
            for i in reversed(range(4)):
                x = 112 + 63 * i
                y = 528 - 61 * i
                box(im, x - 5, y - 5, x + 700, y + 238, BG)
                im.paste(pages[i].resize((694, 231)), (x, y))
                ring(im, x, y, x + 693, y + 230, B, 3)
            txt(510, 908, "每 10 帧，换一页", 69, A)
            txt(510, 1020, "每页自带页码与校验值", 43, D)
        elif j == 23:
            num(511, 427, "108,650", 138, A)
            txt(510, 573, "模型总字节数", 45, D)
            txt(510, 729, "÷ 760  ≈  142.96", 76, W)
            txt(510, 940, "向上取整   143 页", 71, B)
        elif j == 24:
            for i in range(12):
                x = 77 + i % 4 * 223
                y = 338 + i // 4 * 139
                lost = i == 5 and 0.18 < p < 0.68
                box(
                    im,
                    x,
                    y,
                    x + 193,
                    y + 111,
                    (25, 34, 49) if not lost else (86, 34, 28),
                )
                num(x + 97, y + 56, "?" if lost else str(i + 1), 60, A if i == 5 else B)
            txt(510, 847, "剩下的页  ⊕  校验页", 60, W)
            txt(510, 988, "按位异或，补回第 6 页", 56, A)
        else:
            for i in range(143):
                x = 92 + i % 13 * 65
                y = 337 + i // 13 * 40
                box(
                    im,
                    x,
                    y,
                    x + 56,
                    y + 31,
                    B if i < round(143 * curve(p * 1.3)) else (36, 41, 62),
                )
            num(510, 880, "%d / 143" % round(143 * curve(p * 1.3)), 93, A)
            txt(510, 1004, "SHA-256    e172a4c8 … 9e8fa4ab", 40, D)
    elif j == 27:
        for i in range(6):
            x = 110 + i % 3 * 292
            y = 307 + i // 3 * 289
            photo(x, y, 200, FTR["bad"][i])
            txt(
                x + 100,
                y + 231,
                "%s → %s" % (FTR["labels"][i], FTR["guesses"][i]),
                45,
                A,
            )
        txt(510, 935, "实际 → 预测     /     共错 63 张", 42, D)
        txt(510, 1027, "9,937 / 10,000   ·   99.37%", 60, B)


def render(f):
    global im
    j = bisect.bisect_right(starts, f) - 1
    t = (f - starts[j]) / 15
    p = (f - starts[j]) / (starts[j + 1] - starts[j])
    r = int(f >= mids[j])
    page = f // 5 % 155
    im = base(BG)
    txt(60, 81, "PIXEL   /   CNN     +     02", 29, B, 570, "m", "lc")
    txt(
        965,
        81,
        "MIT   •   SOURCE"
        if j in [0, 28, 29]
        else ["DEMO", "FORWARD", "TRAIN", "CODEC", "VERIFY"][
            sum(j >= a for a in [4, 11, 16, 25])
        ],
        30,
        A,
        390,
        "m",
        "rc",
    )
    body(j, t, p, r)
    box(im, 60, 1116, 70, 1130, A)
    txt(86, 1123, "模型数据" if page < 143 else "纠错数据", 29, W, 220, "b", "lc")
    txt(988, 1123, "PAGE  %03d / 155" % (page + 1), 31, B, 480, "m", "rc")
    im.paste(pages[page], (60, 1160))
    txt(510, 1610, caps[2 * j + r], 52, W, 899)
    txt(
        510, 1751, "INT8     /     MNIST     /     108 618  PARAMETERS", 26, D, 910, "m"
    )
    return im


if __name__ == "__main__":
    if "test" in sys.argv:
        board = Image.new("RGB", (6 * 184, 5 * 326))
        for i in range(30):
            board.paste(
                render(int(0.28 * starts[i] + 0.72 * starts[i + 1])).resize(
                    (182, 324), Image.Resampling.LANCZOS
                ),
                (i % 6 * 184, i // 6 * 326),
            )
        board.save("tmp/check.jpg", quality=92)
    else:
        enc = subprocess.Popen(
            "ffmpeg -v error -y -f rawvideo -pix_fmt rgb24 -s 1080x1920 -r 15 -i - -i tmp/mix.wav -vf fps=30,scale=out_color_matrix=bt709,format=yuv420p -c:v libx264 -preset veryfast -threads 2 -filter_threads 1 -tune zerolatency -x264-params ref=1 -crf 17 -g 30 -colorspace bt709 -color_trc bt709 -color_primaries bt709 -c:a aac -b:a 160k -movflags +faststart -shortest tmp/cnn.mp4".split(),
            stdin=subprocess.PIPE,
        )
        for i in range(n):
            if i % 300 == 0:
                print(i, flush=True)
            try:
                enc.stdin.write(render(i).tobytes())
            except BrokenPipeError:
                print(enc.wait())
                raise
        enc.stdin.close()
        assert enc.wait() == 0
