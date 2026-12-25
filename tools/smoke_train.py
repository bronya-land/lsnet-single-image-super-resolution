# -*- coding: utf-8 -*-
"""小迭代训练冒烟测试：只验证显存、前后向和单步耗时，不保存权重、不跑完整训练。"""
import argparse
import gc
import glob
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models import build_model, count_parameters


def list_images(root: Path):
    files = sorted(glob.glob(str(root / "*.png")))
    if not files:
        raise FileNotFoundError(f"no PNG files under {root}")
    return files


def sample_batch(files, batch, patch, scale, rng):
    lr_list, hr_list = [], []
    for _ in range(batch):
        path = rng.choice(files)
        with Image.open(path) as im:
            im = im.convert("RGB")
            w, h = im.size
            if w < patch or h < patch:
                raise ValueError(f"{path} is smaller than patch {patch}")
            x = rng.randrange(0, w - patch + 1)
            y = rng.randrange(0, h - patch + 1)
            hr_rgb = im.crop((x, y, x + patch, y + patch))

        # 只取 Y 通道，和正式训练协议一致
        y_hr = np.asarray(hr_rgb.convert("YCbCr"), dtype=np.float32)[:, :, 0] / 255.0
        lr_img = Image.fromarray((y_hr * 255.0).round().clip(0, 255).astype(np.uint8))
        lr_img = lr_img.resize((patch // scale, patch // scale), Image.BICUBIC)
        y_lr = np.asarray(lr_img, dtype=np.float32) / 255.0

        hr_list.append(torch.from_numpy(y_hr).unsqueeze(0))
        lr_list.append(torch.from_numpy(y_lr).unsqueeze(0))

    return torch.stack(lr_list).cuda(), torch.stack(hr_list).cuda()


def run_case(name, batch, args, files, rng):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = build_model(name, scale=args.scale).cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    model.train()

    times, losses = [], []
    try:
        for it in range(args.steps):
            lr, hr = sample_batch(files, batch, args.patch, args.scale, rng)
            torch.cuda.synchronize()
            t0 = time.perf_counter()

            optimizer.zero_grad(set_to_none=True)
            out = model(lr)
            loss = F.l1_loss(out, hr)
            loss.backward()
            optimizer.step()

            torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
            losses.append(float(loss.detach()))
    except torch.cuda.OutOfMemoryError:
        print(f"{name:8s} batch={batch:2d}  OOM  (peak "
              f"{torch.cuda.max_memory_allocated() / 1024 ** 2:.0f} MB)", flush=True)
        del model, optimizer
        gc.collect()
        torch.cuda.empty_cache()
        return None

    peak_alloc = torch.cuda.max_memory_allocated() / 1024 ** 2
    peak_reserved = torch.cuda.max_memory_reserved() / 1024 ** 2
    step_ms = (times[-1] if len(times) > 1 else times[0]) * 1000.0
    print(f"{name:8s} batch={batch:2d}  params={count_parameters(model):7d}  "
          f"loss={losses[-1]:.6f}  step={step_ms:7.1f} ms  "
          f"peak_alloc={peak_alloc:7.0f} MB  peak_reserved={peak_reserved:7.0f} MB",
          flush=True)

    del model, optimizer
    gc.collect()
    torch.cuda.empty_cache()
    return peak_alloc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="datasets/DIV2K/train_HR")
    parser.add_argument("--models", nargs="+", default=["LSNet-B", "LSNet-D", "LSNet-H"])
    parser.add_argument("--batches", nargs="+", type=int, default=[4, 8, 12, 16])
    parser.add_argument("--patch", type=int, default=256,
                        help="HR patch size; LR size = patch / scale (default 256 -> LR 64 for x4)")
    parser.add_argument("--scale", type=int, default=4)
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    files = list_images(Path(args.data))
    print(f"images={len(files)}  patch={args.patch}  scale=x{args.scale}  "
          f"steps={args.steps}  CUDA={torch.cuda.get_device_name(0)}", flush=True)

    for name in args.models:
        for batch in args.batches:
            run_case(name, batch, args, files, rng)

    print("smoke done; no checkpoint saved", flush=True)


if __name__ == "__main__":
    main()
