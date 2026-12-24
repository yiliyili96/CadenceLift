"""音频处理核心。入口见render.py。复用已校验字级对齐，按毫秒判断静音，保护发音和尾音。"""

import subprocess, math
import numpy as np
import soundfile as sf

S = 24000


def bounds(pcm, parts, words, intervals):
    # 原始字界映射至删减静音后的时间轴，在前后85ms内寻找低能量切点。
    ms = len(pcm) // 24
    power = (pcm[: ms * 24].astype("float64").reshape(-1, 24) ** 2).mean(1)
    level = 10 * np.log10(
        np.convolve(power, np.ones(10) / 10, "same") / 32768**2 + 1e-12
    )
    stops = [0]
    k = 0
    for j, p in enumerate(parts[:-1]):
        k += len(p)
        t = 500 * (words[k - 1][2] + words[k][1])
        est = round(sum(max(0, min(b, t) - a) for a, b in intervals))
        a, b = max(0, est - 85), min(ms, est + 86)
        if b <= a:
            raise ValueError("句界超出音频范围")
        times = np.arange(a, b)
        sel = int(
            times[np.argmin(np.maximum(-62, level[a:b]) + ((times - est) / 19) ** 2)]
        )
        stops.append(sel * 24)
    return stops + [len(pcm)]


def render(x, frames):
    raw = [
        "-t",
        "raw",
        "-r",
        str(S),
        "-c",
        "1",
        "-e",
        "signed-integer",
        "-b",
        "16",
        "-L",
        "-",
    ]
    # 高倍率下缩短SoX分析窗，减少跨过整段短音的可能，不调整目标速度。
    segment = ["24", "8", "6"] if len(x) > 3 * frames else []
    out = subprocess.run(
        ["sox", "-D", *raw, *raw, "tempo", "-s", str(len(x) / frames), *segment],
        input=x.astype("<i2").tobytes(),
        stdout=subprocess.PIPE,
        check=True,
    )
    y = np.frombuffer(out.stdout, "<i2").copy()
    if abs(len(y) - frames) > 1:
        raise RuntimeError("SoX输出时长异常")
    return fade_edges(y)


def fade_edges(y):
    fade = np.linspace(0, 1, 72)
    y[:72] = (y[:72] * fade).round()
    y[-72:] = (y[-72:] * fade[::-1]).round()
    return y


def quiet(x, db):
    # 从拼接点向外数连续低于自适应阈值的5ms窗口。
    a = x[: len(x) // 120 * 120].reshape(-1, 120).astype(float)
    noisy = np.flatnonzero((a * a).mean(1) > 32768**2 * 10 ** (db / 10))
    return int(noisy[0]) * 5 if len(noisy) else len(a) * 5


def accelerate(x, chars, 原句语速, 线性目标语速):
    目标语速 = max(原句语速, 线性目标语速)
    # 删静音后已够快的短句不再变速。最多保留输入帧数，永不拉长。
    frames = min(len(x), int(chars * S / 目标语速))
    if frames < 72:
        raise ValueError("目标片段不足3毫秒，请检查语速或字界")
    y = fade_edges(x.copy()) if frames == len(x) else render(x, frames)[:frames]
    if len(y) > len(x) or chars * S / len(y) < 目标语速 - 1e-10:
        raise RuntimeError("短句语速校验失败")
    return y, 目标语速


def trimmed(raw, words, risks, weak):
    n = math.ceil(len(raw) / 24)
    power = (
        np.pad(raw.astype(float), (0, n * 24 - len(raw))).reshape(-1, 24) ** 2
    ).mean(1)
    db = float(np.clip(10 * np.log10(power.mean() / 32768**2 + 1e-12) - 22, -65, -45))
    if weak:
        db = min(db, -58)
    # 只在连续150ms低能量窗内删减，边缘保留60ms。
    sums = np.r_[0.0, power.cumsum()]
    idx = np.flatnonzero(sums[150:] - sums[:-150] <= 150 * 32768**2 * 10 ** (db / 10))
    delta = np.zeros(n + 1, dtype=int)
    delta[idx + 60] += 1
    delta[idx + 90] -= 1
    keep = delta[:-1].cumsum() == 0
    before = int(keep.sum())
    for _, a, b in words:
        keep[max(0, math.floor(a * 1000) - 60) : max(0, math.ceil(b * 1000) + 60)] = (
            True
        )
    keep[
        max(0, round(words[-1][2] * 1000) - 100) : max(
            0, round(words[-1][2] * 1000) + 400
        )
    ] = True
    for a, b in risks:
        keep[max(0, a - 60) : b + 60] = True
    spans = np.flatnonzero(np.diff(np.r_[False, keep, False])).reshape(-1, 2).tolist()
    if not spans:
        spans = [[0, n]]
    return (
        np.concatenate([raw[a * 24 : b * 24] for a, b in spans]),
        spans,
        db,
        int(keep.sum()) - before,
    )


def chars(p):
    return len(p.replace("儿", "")) or 1


def process(i, r, src, w, risks, end_cps):
    E = end_cps
    key, folder, parts = r["id"], r["source"], list(r["parts"])
    raw, s = sf.read(src)
    if s != S or raw.ndim != 1 or not np.isfinite(raw).all() or not np.any(raw):
        raise ValueError("需要非静音的24kHz单声道有限数值录音")
    if abs(len(raw) - r["duration"] * S) > 1:
        raise ValueError("录音长度与清单不符")
    raw = np.clip(np.floor(raw * 32768), -32768, 32767).astype("int16")
    flags = ["备用转写"] if r.get("alternate") else []
    if len(parts) == 1:
        flags.append("无标点")
        cuts = [j for j in range(1, len(w)) if w[j][1] - w[j - 1][2] >= 0.22]
        cuts = [0] + cuts + [len(w)]
        parts = [parts[0][a:b] for a, b in zip(cuts, cuts[1:])]
    if abs(w[-1][2] - r["duration"]) > 3:
        flags.append("尾部对齐")
    # 对齐器偶发相邻词同一时间，合并无法独立切分的片段。
    pcm, spans, db, rescue = trimmed(raw, w, risks, r.get("weak"))
    if not len(pcm):
        raise ValueError("silence")
    if r.get("weak"):
        flags.append("低电平检测")
    if r.get("repair"):
        flags.append("异常边界复查")
    for _ in range(len(parts)):
        pts = bounds(pcm, parts, w, spans)
        bad = next(
            (
                j
                for j, p in enumerate(parts)
                if pts[j + 1] - pts[j] < max(0.08, chars(p) / 14) * S
            ),
            None,
        )
        if bad is None or len(parts) == 1:
            break
        k = bad if bad < len(parts) - 1 else bad - 1
        if k == 0 and r["title"] and len(parts) > 2:
            k = 1
        parts = parts[:k] + [parts[k] + parts[k + 1]] + parts[k + 2 :]
        flags.append("合并异常字界")
    rates = []
    pos = 0
    for j, p in enumerate(parts):
        end = pos + len(p)
        dur = w[end - 1][2] - w[pos][1]
        if dur <= 0 or chars(p) / dur > 12:
            dur = (pts[j + 1] - pts[j]) / S
            flags.append("按切点测原速")
        rates.append(chars(p) / dur)
        pos = end
    if r.get("repair"):
        # 少数漏字、重复数词或异常时间戳将长段压到一两个字。合并相邻片段再计速。
        for _ in range(len(parts)):
            goals = np.linspace(min(E, max(3.1, rates[0])), E, len(parts))
            bad = next(
                (
                    j
                    for j, p in enumerate(parts)
                    if (pts[j + 1] - pts[j]) * max(goals[j], rates[j]) / (S * chars(p))
                    > 5.5
                    or rates[j] > 12
                ),
                None,
            )
            if bad is None or len(parts) <= 1 + int(bool(r["title"])):
                break
            options = [
                j for j in [bad - 1, bad] if int(bool(r["title"])) <= j < len(parts) - 1
            ]
            if not options:
                break
            k = max(options, key=lambda j: chars(parts[j]) + chars(parts[j + 1]))
            parts[k : k + 2] = ["".join(parts[k : k + 2])]
            del pts[k + 1]
            lo = sum(map(len, parts[:k]))
            hi = lo + len(parts[k])
            span = w[hi - 1][2] - w[lo][1]
            if span <= 0 or chars(parts[k]) / span > 12:
                span = (pts[k + 1] - pts[k]) / S
            rates[k : k + 2] = [chars(parts[k]) / span]
            flags.append("合并异常字界")
    if r["title"] and len(parts) < 2:
        raise ValueError("有标题但没有独立正文，检查分句和对齐")
    avg = sum(map(chars, parts)) / r["duration"]
    meta = dict(
        threshold=db,
        spans=spans,
        rescued_ms=rescue,
        index=i,
        id=key,
        source=folder,
        first=rates[0],
        avg=avg,
        title=r["title"],
        status="processed",
        phrases=[],
        flags=sorted(set(flags)),
    )
    if min(rates[0], avg) > E:
        z = raw
        meta["status"] = "skip_fast"
    else:
        pieces = []
        elapsed = 0
        for j, (p, v, lin) in enumerate(
            zip(parts, rates, np.linspace(min(E, max(3.1, rates[0])), E, len(parts)))
        ):
            a, b = pts[j : j + 2]
            x = pcm[a:b]
            target = max(v, float(lin))
            # 7.5仅为线性终点，原句更快则保留。去静音后足够快的句子不再拉伸。
            y, target = accelerate(x, chars(p), v, float(lin))
            if j == 1 and r["title"]:
                gap = quiet(pieces[0][::-1], db) + quiet(y, db)
                extra = max(0, 300 - gap) * 24
                pieces.append(np.zeros(extra, dtype="int16"))
                elapsed += extra
                meta.update(old_ms=gap, new_ms=gap + extra // 24)
            meta["phrases"].append(
                dict(
                    fallback=False,
                    text=p,
                    chars=chars(p),
                    start=elapsed,
                    frames=len(y),
                    base=b - a,
                    original=v,
                    linear=float(lin),
                    target=target,
                    cps=chars(p) * S / len(y),
                )
            )
            pieces.append(y)
            elapsed += len(y)
        z = np.concatenate(pieces)
        if r["title"] and len(parts) > 1:
            cut = len(pieces[0])
            if quiet(z[:cut][::-1], db) + quiet(z[cut:], db) != meta["new_ms"]:
                raise ValueError("标题停顿校验失败")
    meta.update(frames=len(z))
    return z, meta
