from train import *
from demo import three
from codec import *

b = Path("3360.bin").read_bytes()
m = unpack(b)
d = data()
u, v = xy(d, "test")
with torch.no_grad():
    z = torch.cat([m(a) for a in u.split(128)])
    bad = np.where(z.argmax(1).numpy() != v.numpy())[0]
    a = torch.tensor(three()[None, None]).float() / 255
    items = {
        "input": a[0, 0].numpy(),
        "bad": u[bad, 0].numpy(),
        "labels": v[bad].numpy(),
        "guesses": z[bad].argmax(1).numpy(),
    }
    for j, l in enumerate(m):
        a = l(a)
        items[str(j)] = a[0].numpy()
    print(a, torch.softmax(a, 1))
    for i in [0, 3]:
        items["w" + str(i)] = m[i].weight.detach().numpy()
    print(len(bad), m[0].weight[0], b[4:13].hex(), struct.unpack("<f", b[:4]))
    print(hashlib.sha256(b).hexdigest())
    np.savez("features.npz", **items)
