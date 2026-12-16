import torch, numpy as np, struct, time
from torch import nn
from pathlib import Path

torch.set_num_threads(4)


def net():
    return nn.Sequential(
        nn.Conv2d(1, 16, 3),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Dropout(0.2),
        nn.Linear(800, 128),
        nn.ReLU(),
        nn.Dropout(0.35),
        nn.Linear(128, 10),
    )


def pack(model):
    out = b""
    for p in model.parameters():
        scale = float(p.detach().abs().max()) / 127 or 1
        out += (
            struct.pack("<f", scale)
            + (p.detach() / scale).round().to(torch.int8).numpy().tobytes()
        )
    return out


def unpack(b):
    m = net().eval()
    i = 0
    for p in m.parameters():
        scale = struct.unpack_from("<f", b, i)[0]
        i += 4
        p.data.copy_(
            torch.from_numpy(np.frombuffer(b, np.int8, p.numel(), i).copy()).view_as(p)
            * scale
        )
        i += p.numel()
    assert i == len(b)
    return m


def data():
    import hashlib, urllib.request

    path = Path("mnist.npz")
    if not path.exists():
        urllib.request.urlretrieve(
            "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz",
            path,
        )
    if (
        hashlib.sha256(path.read_bytes()).hexdigest()
        != "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1"
    ):
        raise ValueError("MNIST checksum mismatch")
    return np.load(path)


def xy(ds, part):
    return torch.tensor(ds["x_" + part][:, None]).float() / 255, torch.tensor(
        ds["y_" + part]
    ).long()


@torch.no_grad()
def test(m, x, y):
    z = torch.cat([m(a) for a in x.split(128)])
    return int((z.argmax(1) == y).sum())


if __name__ == "__main__":
    torch.manual_seed(48)
    d = data()
    x, y = torch.from_numpy(d["x_train"][:, None]), torch.tensor(d["y_train"]).long()
    u, v = xy(d, "test")
    m = net().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(m.parameters(), lr=0.002)
    log = []
    t = time.time()

    def save(step):
        b = pack(m)
        with torch.random.fork_rng():
            acc = test(unpack(b), u, v)
        print(step, acc, len(b), round(time.time() - t, 2), flush=True)
        log.append((step, acc))
        Path(f"{step}.bin").write_bytes(b)
        np.savetxt("log.csv", log, fmt="%d", delimiter=",")

    save(0)
    for ep in range(14):
        opt.param_groups[0]["lr"] = 0.002 if ep < 7 else 0.00075 if ep < 11 else 0.00025
        for i, j in enumerate(torch.randperm(len(x)).split(250)):
            a = x[j].float() / 255
            theta = (
                torch.eye(2, 3).repeat(len(a), 1, 1) + torch.randn(len(a), 2, 3) * 0.053
            )
            a = nn.functional.grid_sample(
                a,
                nn.functional.affine_grid(theta, a.shape, align_corners=False),
                align_corners=False,
            )
            opt.zero_grad()
            loss = nn.functional.cross_entropy(
                m(a.contiguous(memory_format=torch.channels_last)), y[j]
            )
            loss.backward()
            step = ep * 240 + i + 1
            if step in [1, 10, 50, 240]:
                np.savez(
                    f"grad{step}.npz",
                    before=m[0].weight.detach().numpy(),
                    gradient=m[0].weight.grad.numpy(),
                    input=a[0].numpy(),
                    label=y[j[0]].item(),
                )
            opt.step()
            if step in [1, 10, 50, 120] or i == 239:
                save(step)
