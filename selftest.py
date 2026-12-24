"""合成临时测试波形，验证CPU模式。退出时自动清理临时文件。"""

import sys

sys.dont_write_bytecode = True
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import numpy as np
import soundfile as sf
from common import CODE, save, read, digest


def main():
    with TemporaryDirectory() as t:
        root = Path(t)
        work = root / "inputs"
        out = root / "results"
        audio = work / "wav" / "main"
        audio.mkdir(parents=True)
        x = np.zeros(3 * 24000)
        for a, b in [(0.1, 0.4), (0.45, 0.8), (1.6, 1.9), (2.4, 2.8)]:
            i, j = round(a * 24000), round(b * 24000)
            x[i:j] = 0.25 * np.sin(2 * np.pi * 250 * np.arange(j - i) / 24000)
        sf.write(audio / "check.wav", x, 24000)
        words = [
            ["山", 0.1, 0.4],
            ["水", 0.45, 0.8],
            ["青", 1.6, 1.9],
            ["山", 2.4, 2.8],
        ]
        save(work / "align/0.json", words)
        save(
            work / "final_input.json",
            [
                dict(
                    source="main",
                    id="check",
                    wav="check.wav",
                    duration=3,
                    title="山水",
                    parts=["山水", "青山"],
                )
            ],
        )
        cmd = [
            sys.executable,
            "-B",
            str(CODE / "render.py"),
            "--input",
            str(work),
            "--output",
            str(out),
            "--workers",
            "1",
        ]
        subprocess.run(cmd, check=True)
        m = read(out / "meta/0.json")
        if (
            m["new_ms"] < 300
            or m["phrases"][-1]["target"] != 7.5
            or len(m["spans"]) < 3
        ):
            raise RuntimeError("标题、目标或句内静音处理未通过")
        wav = out / "main/check.wav"
        sha = digest(wav)
        subprocess.run(cmd + ["--resume"], check=True)
        if digest(wav) != sha:
            raise RuntimeError("续跑结果不一致")
        subprocess.run(
            [sys.executable, "-B", str(CODE / "verify.py"), "--output", str(out)],
            check=True,
        )
    print("CPU自检通过")


if __name__ == "__main__":
    main()
