"""Save the actual quantized classifier at every step, including the random start."""

from train import *
from pixel import checksum
from demo import three

if __name__ == "__main__":
    ds = data()
    x = prepare(ds["x_train"])
    y = ds["y_train"].astype(int)
    z = prepare(ds["x_test"])
    labels = ds["y_test"]
    tests = np.vstack([z[1164], prepare(three()[None])[0], z[62]])
    original = dict(np.load("run.npz"))
    ix = {int(t): i for i, t in enumerate(original["step"])}
    allq = []
    acc = []
    dz = []
    hh = []
    ed = []
    fr = []

    def save(w, step, seen, ep, first, last):
        q = quantize(w)
        if step in ix:
            assert np.array_equal(q, original["q"][ix[step]])
        pred = infer(z, q)
        n = int(np.sum(pred == labels))
        if step in ix:
            assert n == original["acc"][ix[step]]
        allq.append(q)
        acc.append(n)
        dz.append(distance(tests, q.astype("float32") / 7))
        hh.append("%08X" % checksum(q))
        ed.append(ep)
        fr.append(first)
        if not step % 300:
            print(step, n, hh[-1], flush=True)

    train(x, y, 12, 1764, save)
    assert len(hh) == 3601
    np.savez_compressed(
        "history.npz",
        q=allq,
        acc=acc,
        dist=dz,
        step=np.arange(3601),
        ep=ed,
        train_id=fr,
        pred=infer(z, allq[-1]),
        input=tests,
    )
    import csv

    with open("training.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "step",
                "epoch",
                "seen",
                "test_correct_of_10000",
                "q_31_4_6",
                "brighter",
                "darker",
                "first_pred",
                "crc32",
            ]
        )
        for j, arr in enumerate(allq):
            old = allq[max(0, j - 1)]
            w.writerow(
                [
                    j,
                    ed[j],
                    j * 200,
                    acc[j],
                    int(arr[31, 62]),
                    int((arr > old).sum()),
                    int((arr < old).sum()),
                    int(dz[j][0].argmin() // 4),
                    hh[j],
                ]
            )
