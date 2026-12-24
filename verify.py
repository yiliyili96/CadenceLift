"""校验一批处理结果，不修改输入和输出。"""

import sys

sys.dont_write_bytecode = True
import argparse, math
from pathlib import Path
import soundfile as sf
import numpy as np
from common import inside, read, digest, external
from pacing import S, quiet


def check(out, i, end):
    m = read(out / "meta" / f"{i}.json")
    wav = inside(out, Path(m["source"]) / (m["id"] + ".wav"))
    if m["sha256"] != digest(wav):
        raise ValueError("WAV校验和不匹配")
    x, rate = sf.read(wav, dtype="int16")
    if (
        rate != S
        or x.ndim != 1
        or len(x) != m["frames"]
        or not np.any(x)
        or sf.info(wav).subtype != "PCM_16"
    ):
        raise ValueError("格式、总帧数或电平异常")
    ps = m["phrases"]
    if m["status"] == "skip_fast":
        if min(m["first"], m["avg"]) <= end or ps:
            raise ValueError("快读跳过条件异常")
        return 0
    if not ps:
        raise ValueError("缺少逐句记录")
    k = 0
    for j, (p, goal) in enumerate(
        zip(ps, np.linspace(min(end, max(3.1, m["first"])), end, len(ps)))
    ):
        if j == 1 and m["title"]:
            if (
                quiet(x[:k][::-1], m["threshold"]) + quiet(x[k:], m["threshold"])
                != m["new_ms"]
                or m["new_ms"] < 300
            ):
                raise ValueError("标题停顿异常")
            k += (m["new_ms"] - m["old_ms"]) * 24
        n = p["frames"]
        if (
            p["start"] != k
            or n != min(p["base"], int(p["chars"] * S / p["target"]))
            or not np.any(x[k : k + n])
        ):
            raise ValueError(f"第{j+1}句帧数、起点或电平异常")
        if (
            not math.isclose(goal, p["linear"])
            or p["target"] != max(p["linear"], p["original"])
            or not math.isclose(p["cps"], p["chars"] * S / n)
        ):
            raise ValueError(f"第{j+1}句语速异常")
        k += n
    if k != len(x):
        raise ValueError("拼接长度异常")
    return len(ps)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, type=Path)
    out = external(p.parse_args().output)
    job = read(out / "job.json")
    bad = total = 0
    for i in range(job["count"]):
        try:
            total += check(out, i, job["end"])
        except Exception as e:
            bad += 1
            print(f"记录{i}异常 {e}", file=sys.stderr)
    print(f"录音{job['count']}条，校验通过的短句{total}句，异常{bad}条")
    return int(bool(bad))


if __name__ == "__main__":
    sys.exit(main())
