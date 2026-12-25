"""Precompute DIV2K HR/LR training patches for fast CPU-only data loading.

The Windows sandbox forbids DataLoader worker pipes, so loading 2K PNGs in the
main process is far too slow (about 2.2 s per batch).  This script decodes each
image once, extracts fixed random patches, and stores uint8 arrays that the
training loop can read with mmap.

Example:
    python tools/make_train_patches.py --patches-per-image 16
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def rgb_to_y(rgb: np.ndarray) -> np.ndarray:
    return (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-dir", default="datasets/DIV2K/train_HR")
    parser.add_argument("--out", default="datasets/DIV2K_train_patches")
    parser.add_argument("--patch-size", type=int, default=256, help="HR patch size")
    parser.add_argument("--scale", type=int, default=4)
    parser.add_argument("--patches-per-image", type=int, default=16)
    parser.add_argument("--subset", type=int, default=400)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    files = sorted(Path(args.train_dir).glob("*.png"))[:args.subset]
    if not files:
        raise SystemExit(f"no PNG files in {args.train_dir}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    lr_size = args.patch_size // args.scale
    if args.patch_size % args.scale:
        raise SystemExit("patch-size must be divisible by scale")

    n = len(files) * args.patches_per_image
    hr_arr = np.lib.format.open_memmap(out / "hr.npy", mode="w+", dtype=np.uint8,
                                       shape=(n, args.patch_size, args.patch_size))
    lr_arr = np.lib.format.open_memmap(out / "lr.npy", mode="w+", dtype=np.uint8,
                                       shape=(n, lr_size, lr_size))
    meta = {"files": [f.name for f in files], "patch_size": args.patch_size,
            "scale": args.scale, "patches_per_image": args.patches_per_image,
            "subset": args.subset, "seed": args.seed, "count": n}

    rng = random.Random(args.seed)
    idx = 0
    for i, path in enumerate(files):
        with Image.open(path) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
        y = rgb_to_y(rgb)
        h, w = y.shape
        if h < args.patch_size or w < args.patch_size:
            raise SystemExit(f"{path} is smaller than {args.patch_size}")
        for _ in range(args.patches_per_image):
            top = rng.randint(0, h - args.patch_size)
            left = rng.randint(0, w - args.patch_size)
            hr = y[top:top + args.patch_size, left:left + args.patch_size].copy()
            hr_t = torch.from_numpy(hr).unsqueeze(0).unsqueeze(0)
            lr_t = F.interpolate(hr_t, size=(lr_size, lr_size), mode="bicubic",
                                 align_corners=False).clamp(0, 1).squeeze()
            hr_arr[idx] = np.rint(hr * 255.0).astype(np.uint8)
            lr_arr[idx] = np.rint(lr_t.numpy() * 255.0).astype(np.uint8)
            idx += 1
        if (i + 1) % 25 == 0 or i + 1 == len(files):
            print(f"{i + 1}/{len(files)} images, {idx} patches", flush=True)

    hr_arr.flush()
    lr_arr.flush()
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"wrote {idx} patches to {out}")


if __name__ == "__main__":
    main()
