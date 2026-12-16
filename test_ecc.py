from pixel import *


def test():
    rng = np.random.default_rng(22)
    q = rng.integers(0, 8, size=(40, 196), dtype="uint8")
    img = np.zeros((1920, 1080), np.uint8)
    img[640:1288, 48:960] = grid(q, 3600)
    for n in [0, 1, 2, 10, 25, 59, 68, 69, 70, 94]:
        a = img.copy()
        for j in rng.choice(7840, n, replace=False):
            k, p = divmod(j, 196)
            x, y = origin(k)
            x += p % 14 * 8
            y += p // 14 * 8
            v = int(a[y, x])
            a[y : y + 8, x : x + 8] = v + (-20 if v > 128 else 20)
        try:
            b, step, edit, ec = decode(a)
            assert (b == q).all() and n == ec
            print(n, "OK")
        except ValueError:
            assert n > 68
            print(n, "correctly refused")


if __name__ == "__main__":
    test()
