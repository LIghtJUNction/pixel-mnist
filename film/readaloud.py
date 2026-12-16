from pathlib import Path
import numpy as np, asyncio, soundfile as sf


def read(name):
    a, s = sf.read("vox/" + name + ".mp3", dtype="float32")
    assert s == 24000
    nz = np.where(abs(a) > 0.005)[0]
    return a[max(nz[0] - 600, 0) : nz[-1] + 1550]


async def make(name, text, voice="zh-CN-XiaoxiaoNeural", rate="-3%"):
    import edge_tts

    Path("vox").mkdir(exist_ok=True)
    p = Path("vox/" + name + ".mp3")
    for i in range(4):
        try:
            if not p.exists() or p.stat().st_size < 1000:
                await edge_tts.Communicate(text, voice, rate=rate, pitch="-4Hz").save(
                    str(p)
                )
            print(name, round(len(read(name)) / 24000, 2), text, flush=True)
            return
        except Exception as e:
            print(e, flush=True)
            if p.exists():
                p.unlink()
            await asyncio.sleep(2 + i)
    raise RuntimeError("Missing voice clip " + name)
