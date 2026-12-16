# 这条视频藏着一个卷积网络

[打开解码器](https://lightjunction.github.io/pixel-mnist/cnn/) · [单文件源码](index.html) · [训练记录](log.csv) · [MIT](LICENSE)

选择 3 分 23 秒的 CNN 版 MP4，等待校验通过，按「片中的 3」或直接手写。视频和笔迹都在本地处理。网页内置一张示例输入和模型摘要，推理参数全部从视频中读取。单张截图只能提供一页。第一次读取可用原片开头约 52 秒，后面循环重复。

## 独立验证

在 cnn 目录使用 Python 3.12。仅提取权重时只需要 NumPy 和 OpenCV。

```sh
python -m pip install -r requirements.txt
python codec.py film.mp4 --all --test
sha256sum decoded.bin
```

- 原片 1080×1920，30 fps，203.2 秒。6,096 帧均通过 CRC。另用 H.264 CRF 21、Lanczos 缩至 720×1280 重编码，仍为 6,096 帧通过。平台水印、裁切与更重的转码可能使解码失败。
- 量化模型 SHA-256 为 `e172a4c8c22fd82c9a3c97cf7e2bdddb6c9399c5c9e56660358536539e8fa4ab`。解码后对 MNIST 官方测试集答对 9,937 / 10,000。测试集用于展示各轮成绩，固定采用末轮。自由手写没有这个准确率保证。
- 在线与离线 HTML 都校验上述摘要。Python 脚本也能提取自己训练的同规格网络，会打印摘要供比对。

## 对着画面数格子

从左上角零基坐标 (60,1160) 开始，每格 10×10 像素，96 列、32 行，先横后纵。灰度 24、92、160、228 分别表示 00、01、10、11。四格按高位在前拼成一字节。首张数据页第 49 至 52 格是 24、228、228、228，即 00 11 11 11，整数 63。乘首个张量的刻度得到约 0.4118。可以逐字节还原量化模型，原始浮点数在量化时有舍入误差。

每页连续 10 帧，依次为 ASCII CNN、1 字节页号（从零起）、760 字节内容、前 764 字节的 CRC32（小端）。143 页数据末尾补零，再附 12 页按组异或的校验数据，每组最多 12 页。每组缺一页且校验页完好即可恢复。每轮共 155 页。训练回放显示历史快照，底部始终装载最终模型。

模型按 PyTorch 参数顺序写入两层卷积、两层线性层各自的权重和偏置。每个张量前置一个小端 float32 刻度，随后为连续有符号 int8 数组。共 108,618 个参数和 32 字节刻度。推理将其解量化再计算。

## 重新训练和剪辑

```sh
python train.py
python info.py
mkdir -p tmp vox
python narr.py
python timeline.py
python mix.py
python film.py
```

首次训练或测试下载 Keras MNIST 并验证 SHA-256。训练用 6 万张图，仿射增强，AdamW，每批 250 张，14 轮共 3,360 步。网络依次为 3×3 卷积 16 通道、ReLU、2×2 最大池化，再用 32 通道重复一次，展平后接 800→128→10。训练时用 Dropout。换环境重训可能改变结果，需同步更新网页摘要、讲解数字和示例位置。

只验证原片无需渲染。完整工程包附原始快照、特征图、梯度、字体子集、配音及 music.flac，可跳过训练和配音，直接从创建目录及 timeline.py 开始，需 FFmpeg 含 libx264。仅使用仓库时，narr.py 会调用在线语音服务，可换成自己的 60 段 24 kHz 单声道 MP3。字体路径见 draw.py，配乐可用 48 kHz 双声道 music.flac 替换，或在上级 film 目录安装 FluidSynth 和 TimGM6mb 后执行下列命令生成。

```sh
python -c "import sound, soundfile; soundfile.write('../cnn/music.flac', sound.score()[0], 48000)"
```

代码遵循 MIT。数据集、语音与第三方字体遵循各自许可。
