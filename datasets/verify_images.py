# -*- coding: utf-8 -*-
"""用标准库检查数据集 PNG 是否完整（不依赖 Pillow）。"""
import hashlib
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SETS = ["benchmark/Set5/HR", "benchmark/Set14/HR",
        "benchmark/BSD100/HR", "benchmark/Urban100/HR",
        "DIV2K/train_HR", "DIV2K/valid_HR"]


def png_size(path):
    with open(path, "rb") as f:
        head = f.read(24)
    if head[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("not a PNG")
    if head[12:16] != b"IHDR":
        raise ValueError("missing IHDR")
    width, height = struct.unpack(">II", head[16:24])
    return width, height


def main():
    total = 0
    problems = 0
    for rel in SETS:
        folder = ROOT / rel
        files = sorted(folder.glob("*.png")) if folder.is_dir() else []
        if not files:
            print("%-24s MISSING" % rel)
            problems += 1
            continue
        hashes = {}
        sizes = []
        for path in files:
            total += 1
            try:
                w, h = png_size(path)
                if w <= 0 or h <= 0 or path.stat().st_size < 64:
                    raise ValueError("bad size")
                sizes.append((w, h))
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                hashes.setdefault(digest, []).append(path.name)
            except Exception as exc:
                print("BAD", path, repr(exc))
                problems += 1
        dup = [v for v in hashes.values() if len(v) > 1]
        print("%-24s %4d images  %s  dup_groups=%d"
              % (rel, len(files),
                 "x".join(str(x) for x in sizes[0]) if sizes else "?",
                 len(dup)))
    print("total=%d problems=%d" % (total, problems))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
