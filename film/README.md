# 慢讲版镜头工程

主目录提供像素协议、训练、纠错、推理及浏览器实验。本目录提供 32 个镜头、配音稿、字幕、音乐和合成脚本。成片为 1080 × 1920，30 fps，共 6,304 帧。所有时间码按原片计算。

| 位置 | 可以跟着做的实验 |
|---|---|
| 00:00 | 扫码查看源码，在 one.py 里找到写入和读取函数 |
| 00:17 | 找到数字 7 的第四张字模，数出第 5 行、第 7 列 |
| 00:31 | 把一个权重放大成 8 × 8 个像素 |
| 00:43 | 看 8 档灰度表，推算第 6 档为什么写成 212 |
| 01:18 | 按相反顺序读回，再试一次亮度变成 210 的情况 |
| 02:01 | 看 7,840 个权重如何从随机值变成 40 张字模 |
| 02:38 | 将 MNIST 测试图 1164 和读回的模型逐格比较 |
| 02:56 | 把同一格改成第 0 档，再恢复 |
| 03:15 | 暂停查看 Python 源码，打开 index.html 自己试 |

## 重新渲染

需要 Python 3.11 或 3.12、支持 libx264 的 FFmpeg，以及 Noto Sans CJK 简体中文字库。Linux 默认路径见 codebase.py 的 F 字典。安装字体也可直接放在 film/fonts 下。英文标题和等宽字体优先采用 Space Grotesk Bold 与 DM Mono Regular，没有时改用 DejaVu。声部合成需要 libfluidsynth 和 TimGM6mb.sf2，在 Debian 可安装 libfluidsynth3、timgm6mb-soundfont。用本地音轨合成时无需安装这两项。

在项目根目录执行前四行，然后进入 film。已有训练文件时可以跳过训练。全量渲染会用到历史快照，请先确认目标示例在当前机器的训练结果中仍能切换预测。讲解数字、图示中的局部距离、测试结果和示范坐标都与本次训练绑定。

```sh
python -m pip install -r film/requirements.txt
python train.py
python history.py
python encode.py
cd film
python timing.py
python run.py
python movie.py video
```

- 默认使用 durations.json 里的逐句帧数，与慢讲版定位一致。视频和预览图放在 temp 目录，可先查看两张分镜图。
- 生成旁白是可选项。运行 `python script.py` 会把公开旁白文本发给在线语音服务，生成普通话音频。也可使用自己的 24 kHz 单声道 MP3 逐句替换 vox 目录中的文件。配音时长变化时，在相关命令之前运行 `export RETIME=1` 并从 timing.py 重新生成，网页的时间跳转也要相应调整。
- 有配音后，用 `python sound.py` 生成音乐、提示音、解说与混音。最后执行 `python movie.py audio`，把 temp/master.wav 合成到 temp/video.mp4，产物为 temp/final.mp4。如果你已有 48 kHz 的成品音轨，可以直接提供这份 WAV。
- [visuals.py](visuals.py) 负责从写出的帧区重新解码后取分。片中红框、黄框和箭头只画在放大图或数据空隙里。[timing.py](timing.py) 的 state 函数确定每帧对应哪一步以及是否手改。训练段按时间抽取真实步骤，第 0 至 3,600 步的逐帧视频可以用根目录的 encode.py 单独生成。
- [subtitles.srt](subtitles.srt) 是原片的字幕。改配音或重新训练可能带来时长、数值和字形变化。MIT 授权适用于代码，第三方软件、声音、数据集及字体遵循各自许可。
