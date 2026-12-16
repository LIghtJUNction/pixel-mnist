from visuals import *


def render(f):
    k, t, p, m = pos(f)
    n, e = state(f)
    pal = theme(k)
    im = base(pal[0])
    mark = (
        31 if k not in ("all", "check", "reset", "test", "open", "end", "bye") else None
    )
    storemap(im, n, e, pal, mark)
    if k in ("open", "src", "end", "bye"):
        codecard(im, k, t, p, m, pal)
    elif k == "maps":
        four(im, t, pal)
    elif k in ["loc", "ink", "lens"]:
        findcell(im, k, t, p, m, pal)
    elif k in ["repeat", "paint", "read"]:
        patch(im, k, t, p, m, pal)
    elif k in ["scale", "steps", "weight", "write", "back", "div", "near"]:
        ruler(im, k, t, p, m, pal)
    elif k in ["all", "check"]:
        whole(im, k, t, p, m, pal)
    elif k in ["reset", "random", "train", "brighter", "tune", "trained"]:
        learn(im, k, t, p, m, pal, n)
    else:
        infer_scene(im, k, t, p, m, pal, e)
    caption(im, f, pal, n, e)
    return im


def contact(seq, name, cols=4, width=252):
    h = round(width * 16 / 9)
    out = Image.new(
        "RGB",
        (cols * (width + 6), math.ceil(len(seq) / cols) * (h + 6)),
        (145, 145, 145),
    )
    for j, u in enumerate(seq):
        f = A[u] + int(0.79 * (E[u] - A[u])) if isinstance(u, str) else int(u * fps)
        im = render(f)
        from pixel import decode

        q, n, e, ec = decode(np.array(im.convert("L")))
        assert state(f) == (n, e) and ec == 0
        out.paste(
            im.resize((width, h), Image.Resampling.LANCZOS),
            ((j % cols) * (width + 6), j // cols * (h + 6)),
        )
    out.save("temp/" + name + ".jpg", quality=94)


if __name__ == "__main__":
    contact(ORDER[:16], "sheet1")
    contact(ORDER[16:], "sheet2")
    print("QR", QR.size)
    im = np.asarray(render(0))
    print(cv2.QRCodeDetector().detectAndDecode(im)[0])
