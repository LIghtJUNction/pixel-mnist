from narr import *
import math, json

starts = []
mids = []
vo = []
caps = []
n = 0
for j, sub in enumerate("|".join(lines).split("|")):
    (starts if j % 2 == 0 else mids).append(n)
    vo.append((n / 15 + 0.15, str(j)))
    n += math.ceil(len(read(str(j))) / 1600) + (7 if j % 2 == 0 else 14)
    caps.append(sub.rstrip("，。"))
n += 20
starts.append(n)
DUR = n / 15
if __name__ == "__main__":
    print(starts, DUR)
    Path("plan.json").write_text(
        json.dumps(
            dict(
                schema_version=1,
                video=dict(
                    width=1080,
                    height=1920,
                    fps=30,
                    duration=DUR,
                    audio="required",
                    codec="h264",
                    pixel_format="yuv420p",
                ),
                shots=[
                    dict(
                        id="s" + str(i),
                        start=starts[i] / 15,
                        end=starts[i + 1] / 15,
                        purpose=lines[i],
                        focal_subject=caps[2 * i],
                        camera_reason="保持存储区固定，上方逐项放大",
                    )
                    for i in range(30)
                ],
                events=[],
                sound_cues=[],
                text=[],
            ),
            ensure_ascii=False,
        )
    )
