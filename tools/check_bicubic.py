"""Sanity-check the bicubic baseline on the benchmark (Y channel, crop 4)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from skimage.metrics import structural_similarity

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train import BENCHMARKS, load_y

root = Path("datasets/benchmark")
all_p = []
all_s = []
for name in BENCHMARKS:
    ps = []
    ss = []
    for path in sorted((root / name / "HR").glob("*.png")):
        hr = load_y(path)
        h, w = hr.shape
        lr = torch.from_numpy(hr).unsqueeze(0).unsqueeze(0)
        lr = F.interpolate(lr, size=(h // 4, w // 4), mode="bicubic", align_corners=False)
        out = F.interpolate(lr, size=(h, w), mode="bicubic", align_corners=False)
        pred = out.squeeze().numpy()[4:h - 4, 4:w - 4]
        target = hr[4:h - 4, 4:w - 4]
        mse = float(np.mean((pred - target) ** 2))
        ps.append(10.0 * np.log10(1.0 / max(mse, 1e-12)))
        ss.append(float(structural_similarity(target, pred, data_range=1.0)))
    print(f"{name:9s} n={len(ps):3d} PSNR={np.mean(ps):.4f}  SSIM={np.mean(ss):.4f}")
    all_p.extend(ps)
    all_s.extend(ss)
print(f"average PSNR={np.mean(all_p):.4f}  SSIM={np.mean(all_s):.4f}")
