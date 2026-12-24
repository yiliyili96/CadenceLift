# CadenceLift · 渐声

**让第一句从容落下，让最后一句轻快收尾。**

一段中文旁白，开头也许需要给听众一点时间，结尾却可以读得更紧凑。CadenceLift 先根据录音电平和字级时间戳缩短长停顿，再为每句话分配逐渐提高的目标语速。原本已经足够快的句子保留自己的节奏。

## 一段声音如何改变

| 遇到的情况 | CadenceLift 的处理方式 |
| --- | --- |
| 两个字之间拖出了一段空白 | 寻找持续低能量区间，结合字界和边缘余量选择可裁剪的部分 |
| 稿件以独立标题开场 | 可通过标题字段为正文开头预留停顿 |
| 后半段希望更紧凑 | 用 SoX 的 tempo 逐句调整时长，目标语速线性递增，以每秒汉字数计 |
| 批处理意外中断 | 对相同任务使用 `--resume`，按签名和输出校验值复用已完成文件 |

适用于中文讲解、课程旁白和口播剪辑。输入为 **24 kHz 单声道 WAV**，输出为同采样率的 16 位 PCM WAV。

## 五分钟试跑

准备 Python 3.11 或 3.12、SoX，并确认终端能运行 `sox --version`。在仓库目录执行：

```sh
python -m pip install -r requirements.txt
python selftest.py
```

自检在临时目录构造带停顿的测试信号，执行渲染、断点续跑和输出校验。已有字级时间戳时，整个渲染过程只需 CPU。

## 用自己的录音

把录音、工作目录和输出目录放在仓库之外。下例读取相邻的 `audio/`，用本地 Qwen3 模型生成转写和字级对齐。先安装与 CPU 或 CUDA 环境匹配的 PyTorch，以及 `requirements-model.txt` 中的模型依赖。

```sh
python prepare.py --wav-dir ../audio --work ../work --asr-model ../models/asr --aligner ../models/aligner --device cpu
python render.py --input ../work --source main=../audio --output ../output --end-cps 7.5
python verify.py --output ../output
```

- **有文稿**：用 `--transcripts ../scripts.tsv` 替代 `--asr-model ../models/asr`。TSV 列为 `id`、`text` 和可选的 `title`。文件名为 `id.wav`，文本中的数字和字母应写成实际朗读的汉字。
- **有时间戳**：直接运行渲染命令。工作目录包含 `final_input.json` 和从零编号的 `align/0.json` 等文件。每条清单记录含 `id, source, wav, duration, title, parts`；每条对齐记录是形如 `["春", 0.12, 0.35]` 的数组，时间单位为秒。完整最小样例见 [selftest.py](selftest.py)。
- **选择模型**：转写用 [Qwen3-ASR-1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B)，对齐用 [Qwen3-ForcedAligner-0.6B](https://huggingface.co/Qwen/Qwen3-ForcedAligner-0.6B)。模型目录须包含完整权重和配置。
- **检查成品**：在输出目录按来源找到 WAV，在 `summary.tsv` 查看每条状态。调高 `--end-cps` 会提高末句目标语速；建议先用 `--limit 1` 试听，调参时指定新的输出目录。
