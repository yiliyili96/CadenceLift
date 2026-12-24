"""从清单和对齐文件生成成品。只需CPU。"""

import sys

sys.dont_write_bytecode = True
import os

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
import argparse, csv, json, math, shutil, hashlib, traceback
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from common import CODE, read, save, external, component, inside, digest, validate
import numpy as np
import soundfile as sf
from pacing import process, S


def run(job):
    i, r, src, alignment, cuts, end, out, resume = job
    key = r["id"]
    dest = inside(out, Path(r["source"]) / (key + ".wav"))
    meta = inside(out, f"meta/{i}.json")
    err = inside(out, f"failed/{i}.txt")
    try:
        words = read(alignment)
        validate(words, "".join(r["parts"]), r["duration"])
        audio_sha = digest(src)
        if r.get("audio_sha256", audio_sha) != audio_sha:
            raise ValueError("原音已变更，需重新对齐")
        sig = hashlib.sha256(
            json.dumps([r, words, cuts, end, audio_sha], sort_keys=True).encode()
        ).hexdigest()
        if resume and meta.exists() and dest.exists():
            old = read(meta)
            if old.get("signature") != sig:
                raise ValueError("输入变更，请使用新输出目录")
            if old.get("sha256") == digest(dest):
                if err.is_file():
                    err.unlink()
                return i, old["status"], old["frames"], old["sha256"]
        z, m = process(i, r, src, words, cuts, end)
        if not np.any(z):
            raise ValueError("成品全零")
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".tmp.wav")
        sf.write(tmp, z, S, subtype="PCM_16")
        if sf.info(tmp).frames != len(z):
            raise ValueError("输出长度不符")
        tmp.replace(dest)
        m.update(signature=sig, sha256=digest(dest))
        save(meta, m)
        if err.is_file():
            err.unlink()
        return i, m["status"], len(z), m["sha256"]
    except Exception:
        err.parent.mkdir(exist_ok=True)
        err.write_text(traceback.format_exc(), encoding="utf8")
        return i, "failed", 0, ""


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--input", type=Path, required=True, help="含final_input.json及align的输入目录"
    )
    p.add_argument("--output", type=Path, required=True, help="新建的独立批次目录")
    p.add_argument(
        "--source",
        action="append",
        default=[],
        metavar="NAME=DIR",
        help="按来源映射到WAV目录，可重复",
    )
    p.add_argument("--end-cps", type=float, default=7.5)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--limit", type=int, help="仅处理前N条")
    a = p.parse_args()
    if not a.input.is_dir():
        p.error("未找到输入目录")
    if not shutil.which("sox"):
        p.error("PATH中未找到sox")
    if (
        not 3.1 <= a.end_cps < math.inf
        or a.workers < 1
        or (a.limit is not None and a.limit < 1)
    ):
        p.error("参数越界")
    base = external(a.input)
    out = external(a.output)
    roots = {
        component(k): Path(v).resolve() for k, v in (s.split("=", 1) for s in a.source)
    }
    manifest = base / "final_input.json"
    rows = read(manifest)
    if not rows:
        p.error("清单为空")
    riskfile = base / "intervals.tsv"
    risks = defaultdict(list)
    if riskfile.is_file():
        with riskfile.open(encoding="utf-8-sig") as f:
            for c in csv.DictReader(f, delimiter="\t"):
                x, y = int(c["start_ms"]), int(c["end_ms"])
                if not 0 <= x < y:
                    raise ValueError("无效风险区间")
                risks[c["id"]].append((x, y))
    rows = rows[: a.limit]
    jobs = []
    seen = set()
    for i, r in enumerate(rows):
        k = component(r["id"])
        name = component(r["source"])
        if name in ("meta", "failed") or k in seen:
            p.error(f"来源保留名或重复编码 {name}/{k}")
        seen.add(k)
        src = inside(roots.get(name, base / "wav" / name), r["wav"])
        if src.is_relative_to(out) or out.is_relative_to(base):
            p.error("不能向输入音频所在目录写入成品")
        alignment = (
            base / ("alt" if r.get("alternate") else ".") / "align" / f"{i}.json"
        )
        jobs.append(
            (
                i,
                r,
                src,
                alignment,
                risks.get(k, []),
                a.end_cps,
                out,
                a.resume,
            )
        )
    config = dict(
        version="1.0",
        count=len(rows),
        manifest=digest(manifest),
        risks=digest(riskfile) if riskfile.exists() else None,
        end=a.end_cps,
        limit=a.limit,
        core=digest(CODE / "pacing.py"),
    )
    configfile = out / "job.json"
    if out.exists() and any(out.iterdir()):
        if not a.resume or not configfile.exists() or read(configfile) != config:
            p.error("非空输出目录，只有相同任务可加--resume")
    else:
        save(configfile, config)
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        result = []
        for item in pool.map(run, jobs, chunksize=2):
            result.append(item)
            if len(result) % 250 == 0:
                print(len(result), "/", len(rows), flush=True)
    with (out / "summary.tsv").open("w", encoding="utf-8-sig") as f, (
        out / "sha256.txt"
    ).open("w", encoding="utf8") as hashes:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["index", "source", "id", "status", "seconds", "path"])
        for i, status, frames, sha in result:
            r = rows[i]
            wav = r["source"] + "/" + r["id"] + ".wav"
            writer.writerow([i, r["source"], r["id"], status, frames / S, wav])
            if sha:
                hashes.write(f"{sha}  {wav}\n")
    failures = sum(x[1] == "failed" for x in result)
    print(f"共{len(rows)}条，失败{failures}条，详见{out}/summary.tsv")
    return int(bool(failures))


if __name__ == "__main__":
    sys.exit(main())
