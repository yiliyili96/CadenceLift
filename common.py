"""通用路径和文件工具。"""

from pathlib import Path
import hashlib, json, os, tempfile

CODE = Path(__file__).resolve().parent


def external(path):
    path = Path(path).resolve()
    if path.is_relative_to(CODE):
        raise ValueError("请将数据、缓存和输出放到代码目录之外")
    return path


def inside(root, relative):
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if Path(relative).is_absolute() or not path.is_relative_to(root):
        raise ValueError(f"无效相对路径 {relative}")
    return path


def component(value):
    if (
        not isinstance(value, str)
        or not value
        or value in (".", "..")
        or any(c in value for c in "/\\\r\n\t\0")
    ):
        raise ValueError(f"无效文件名 {value!r}")
    return value


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", dir=path.parent, encoding="utf8", delete=False
    ) as f:
        json.dump(data, f, ensure_ascii=False, allow_nan=False)
    os.replace(f.name, path)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def validate(words, text, duration):
    if not text or len(words) != len(text) or "".join(w[0] for w in words) != text:
        raise ValueError("逐字对齐与parts文本不一致")
    last = 0
    for _, a, b in words:
        if not last <= a <= b <= duration + 0.5:
            raise ValueError(f"字级时间戳异常 {a}–{b}，总长{duration}")
        last = a
