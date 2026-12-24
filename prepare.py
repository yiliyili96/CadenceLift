"""从新录音生成可复核的转写清单和Qwen3逐字时间戳，模型仅从本地读取。"""

import sys

sys.dont_write_bytecode = True
import argparse, csv, gc, os, re
from pathlib import Path
from common import component, digest, external, inside, read, save, validate

os.environ.update(
    HF_HUB_OFFLINE="1",
    TRANSFORMERS_OFFLINE="1",
    HF_HUB_DISABLE_TELEMETRY="1",
    GRADIO_ANALYTICS_ENABLED="False",
    TOKENIZERS_PARALLELISM="false",
    OMP_NUM_THREADS="2",
    OPENBLAS_NUM_THREADS="1",
)
import soundfile as sf


def split(text, title):
    if re.search("[a-zA-Z0-9０-９]", text):
        raise ValueError("请先将数字、英文改写为实际朗读的汉字")
    parts = re.findall("[一-鿿]+", text)
    if title:
        if not "".join(parts).startswith(title) or not re.fullmatch("[一-鿿]+", title):
            raise ValueError("标题必须为原文开头连续汉字，不能含标点")
        left = len(title)
        while parts and left >= len(parts[0]):
            left -= len(parts.pop(0))
        if not parts:
            raise ValueError("标题后缺少正文")
        parts[0] = parts[0][left:]
        parts.insert(0, title)
    if not parts:
        raise ValueError("缺少中文转写")
    return parts


def model_dir(path):
    path = Path(path).resolve()
    if not (path / "config.json").is_file() or not list(path.glob("*.safetensors")):
        raise ValueError(f"模型目录不完整 {path}")
    return str(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--wav-dir", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--aligner", type=model_dir, required=True)
    p.add_argument("--device", choices=["cpu", "cuda:0"], default="cpu")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--transcripts", type=Path, help="TSV表头为id、text、title(可省略)"
    )
    group.add_argument("--asr-model", type=model_dir, help="本机Qwen3-ASR模型目录")
    a = p.parse_args()
    root = external(a.wav_dir)
    work = external(a.work)
    if work.exists() and any(work.iterdir()):
        p.error("请指定新的空工作目录，避免旧对齐与新清单混用")
    if a.transcripts:
        with a.transcripts.open(encoding="utf-8-sig", newline="") as f:
            items = list(csv.DictReader(f, delimiter="\t"))
    else:
        items = [{"id": f.stem} for f in sorted(root.glob("*.wav"))]
    if not items:
        p.error("没有录音")
    rows = []
    seen = set()
    for item in items:
        key = component(item["id"])
        if key in seen:
            p.error("重复编码 " + key)
        seen.add(key)
        path = inside(root, key + ".wav")
        info = sf.info(path)
        if info.samplerate != 24000 or info.channels != 1 or not info.frames:
            p.error("需要24kHz单声道WAV " + key)
        rows.append(
            dict(
                id=key,
                source="main",
                wav=path.name,
                duration=info.frames / 24000,
                audio_sha256=digest(path),
                title=(item.get("title") or "").strip(),
                text=(item.get("text") or "").strip(),
            )
        )
    import torch
    from qwen_asr import Qwen3ASRModel, Qwen3ForcedAligner

    torch.set_num_threads(2)
    gpu = a.device != "cpu"
    if gpu and not torch.cuda.is_available():
        p.error("当前环境无法使用CUDA")
    dtype = (
        (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
        if gpu
        else torch.float32
    )
    opts = dict(
        dtype=dtype,
        device_map=a.device,
        attn_implementation="sdpa" if gpu else "eager",
        local_files_only=True,
    )
    with torch.inference_mode():
        if a.asr_model:
            model = Qwen3ASRModel.from_pretrained(
                a.asr_model, max_inference_batch_size=1, max_new_tokens=1024, **opts
            )
            for i, r in enumerate(rows):
                r["text"] = model.transcribe(
                    audio=str(root / r["wav"]),
                    language="Chinese",
                    return_time_stamps=False,
                )[0].text.strip()
                print("ASR", i + 1, len(rows), flush=True)
            del model
            gc.collect()
            if gpu:
                torch.cuda.empty_cache()
            work.mkdir(parents=True, exist_ok=True)
            with (work / "transcripts.tsv").open(
                "w", encoding="utf-8-sig", newline=""
            ) as f:
                w = csv.writer(f, delimiter="\t")
                w.writerow(["id", "text", "title"])
                for r in rows:
                    w.writerow([r["id"], r["text"], r["title"]])
        for r in rows:
            try:
                r["parts"] = split(r["text"], r["title"])
            except ValueError as e:
                raise ValueError(f"{r['id']} {e}") from e
        model = Qwen3ForcedAligner.from_pretrained(a.aligner, **opts)
        for i, r in enumerate(rows):
            text = "".join(r["parts"])
            result = model.align(
                audio=str(root / r["wav"]), text=text, language="Chinese"
            )[0]
            words = [[w.text, w.start_time, w.end_time] for w in result.items]
            validate(words, text, r["duration"])
            save(work / "align" / f"{i}.json", words)
            print("ALIGN", i + 1, len(rows), flush=True)
    save(work / "final_input.json", rows)


if __name__ == "__main__":
    main()
