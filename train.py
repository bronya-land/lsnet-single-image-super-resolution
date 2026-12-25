"""Train LSNet-B/D/H on DIV2K and evaluate on standard SR benchmarks.

Examples:
    python train.py --model B --iters 50000 --out-dir runs/LSNet-B
    python train.py --model D --iters 50000 --out-dir runs/LSNet-D
    python train.py --model H --iters 50000 --out-dir runs/LSNet-H
    python train.py --model B --eval-only --checkpoint runs/LSNet-B/best.pth --out-dir runs/LSNet-B-eval

Only the Y channel is used.  HR patches are cropped from DIV2K, then bicubic
downsampled on the fly to produce LR/HR pairs.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from skimage.metrics import structural_similarity

from models import build_model, count_parameters

BENCHMARKS = ("Set5", "Set14", "BSD100", "Urban100")


def rgb_to_y(rgb: np.ndarray) -> np.ndarray:
    """RGB float [0,1] HWC -> Y float [0,1] HW."""
    return (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).astype(np.float32)


def load_y(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        rgb = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    return rgb_to_y(rgb)


class DIV2KTrainingDataset(Dataset):
    """Random HR crops, bicubic LR, random flips/rotations."""

    def __init__(self, root: str | Path, scale: int = 4, patch_size: int = 64,
                 subset: int | None = 400, seed: int = 0):
        self.root = Path(root)
        self.scale = scale
        self.patch_size = patch_size
        self.files = sorted(self.root.glob("*.png"))
        if subset is not None:
            self.files = self.files[:subset]
        if not self.files:
            raise FileNotFoundError(f"no PNG files in {self.root}")
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int):
        with Image.open(self.files[index]) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
        hr = rgb_to_y(rgb)
        patch = self.patch_size * self.scale
        h, w = hr.shape
        if h < patch or w < patch:
            raise ValueError(f"{self.files[index]} is smaller than {patch}x{patch}")
        top = self.rng.randint(0, h - patch)
        left = self.rng.randint(0, w - patch)
        hr = hr[top:top + patch, left:left + patch].copy()

        if self.rng.random() < 0.5:
            hr = hr[:, ::-1].copy()
        if self.rng.random() < 0.5:
            hr = hr[::-1, :].copy()
        hr = np.rot90(hr, self.rng.randint(0, 3)).copy()

        hr_t = torch.from_numpy(hr).unsqueeze(0)                     # 1,H,W
        lr_t = F.interpolate(hr_t.unsqueeze(0), size=(self.patch_size, self.patch_size),
                             mode="bicubic", align_corners=False).squeeze(0)
        return lr_t.clamp(0, 1), hr_t


class CachedPatchDataset(Dataset):
    """Read precomputed uint8 HR/LR patches; augment with flips/rotations."""

    def __init__(self, root: str | Path, augment: bool = True, seed: int = 0):
        self.root = Path(root)
        self.hr = np.load(self.root / "hr.npy", mmap_mode="r")
        self.lr = np.load(self.root / "lr.npy", mmap_mode="r")
        if len(self.hr) != len(self.lr) or len(self.hr) == 0:
            raise ValueError(f"bad patch cache in {self.root}")
        self.augment = augment
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.hr)

    def __getitem__(self, index: int):
        hr = np.asarray(self.hr[index], dtype=np.float32) / 255.0
        lr = np.asarray(self.lr[index], dtype=np.float32) / 255.0
        if self.augment:
            if self.rng.random() < 0.5:
                hr = hr[:, ::-1].copy()
                lr = lr[:, ::-1].copy()
            if self.rng.random() < 0.5:
                hr = hr[::-1, :].copy()
                lr = lr[::-1, :].copy()
            k = self.rng.randint(0, 3)
            if k:
                hr = np.rot90(hr, k).copy()
                lr = np.rot90(lr, k).copy()
        return torch.from_numpy(lr).unsqueeze(0), torch.from_numpy(hr).unsqueeze(0)


def evaluate(model: torch.nn.Module, benchmark_root: str | Path, device: torch.device,
             scale: int = 4, crop_border: int = 4) -> dict:
    """Return per-dataset and weighted-average PSNR/SSIM on Y."""
    model.eval()
    root = Path(benchmark_root)
    per_dataset = {}
    all_psnr, all_ssim, all_count = 0.0, 0.0, 0
    with torch.inference_mode():
        for name in BENCHMARKS:
            files = sorted((root / name / "HR").glob("*.png"))
            if not files:
                continue
            psnrs, ssims = [], []
            for path in files:
                hr = load_y(path)
                h, w = hr.shape
                lr_h = max(1, h // scale)
                lr_w = max(1, w // scale)
                lr = torch.from_numpy(hr).unsqueeze(0).unsqueeze(0)
                lr = F.interpolate(lr, size=(lr_h, lr_w), mode="bicubic",
                                   align_corners=False).clamp(0, 1).to(device)
                out = model(lr).clamp(0, 1).squeeze(0).squeeze(0).cpu().numpy()

                # Models output lr_h*scale; benchmark sizes are divisible by scale.
                ch = min(out.shape[0], h)
                cw = min(out.shape[1], w)
                pred = out[:ch, :cw]
                target = hr[:ch, :cw]
                b = crop_border
                pred = pred[b:ch - b, b:cw - b]
                target = target[b:ch - b, b:cw - b]

                mse = float(np.mean((pred - target) ** 2))
                psnr = 10.0 * np.log10(1.0 / max(mse, 1e-12))
                ssim = float(structural_similarity(target, pred, data_range=1.0))
                psnrs.append(psnr)
                ssims.append(ssim)

            p = float(np.mean(psnrs))
            s = float(np.mean(ssims))
            per_dataset[name] = {"psnr": p, "ssim": s, "images": len(files)}
            all_psnr += p * len(files)
            all_ssim += s * len(files)
            all_count += len(files)
            print(f"  {name:9s} n={len(files):3d}  PSNR={p:.4f}  SSIM={s:.4f}", flush=True)

    if all_count:
        per_dataset["average"] = {
            "psnr": all_psnr / all_count,
            "ssim": all_ssim / all_count,
            "images": all_count,
        }
    return per_dataset


def save_checkpoint(path: Path, model, optimizer, scheduler, step: int,
                    best_psnr: float, args: argparse.Namespace) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "step": step,
        "best_psnr": best_psnr,
        "model_name": args.model,
        "scale": args.scale,
        "args": vars(args),
    }, path)


def train(args: argparse.Namespace) -> None:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.benchmark = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = build_model(args.model, scale=args.scale).to(device)
    print(f"model={args.model} params={count_parameters(model):,} device={device}", flush=True)

    cache = Path(args.patch_cache)
    if (cache / "hr.npy").exists() and (cache / "lr.npy").exists():
        train_set = CachedPatchDataset(cache, augment=True, seed=args.seed)
        if train_set.hr.shape[1] != args.patch_size * args.scale:
            raise ValueError(
                f"patch cache HR size {train_set.hr.shape[1]} does not match "
                f"{args.patch_size * args.scale}; rebuild the cache")
        print(f"using patch cache {cache} ({len(train_set)} patches)", flush=True)
    else:
        train_set = DIV2KTrainingDataset(
            Path(args.train_dir) / "DIV2K" / "train_HR"
            if (Path(args.train_dir) / "DIV2K").is_dir() else Path(args.train_dir),
            scale=args.scale,
            patch_size=args.patch_size,
            subset=args.subset,
            seed=args.seed,
        )
        print(f"train images={len(train_set)} patch={args.patch_size} scale={args.scale} "
              f"(no patch cache; decoding PNGs in main process)", flush=True)

    loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=args.num_workers > 0,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.999))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.iters, eta_min=args.eta_min)

    start_step, best_psnr = 0, -1.0
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu")
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_step = int(ckpt["step"])
        best_psnr = float(ckpt.get("best_psnr", -1.0))
        print(f"resumed from {args.resume} at step {start_step}", flush=True)

    metrics_path = out_dir / "metrics.jsonl"
    iterator = iter(loader)
    running_loss, running_count = 0.0, 0
    t_interval = time.time()

    for step in range(start_step, args.iters):
        try:
            lr, hr = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            lr, hr = next(iterator)

        lr = lr.to(device, non_blocking=True)
        hr = hr.to(device, non_blocking=True)

        pred = model(lr)
        loss = F.l1_loss(pred, hr)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()

        running_loss += float(loss.detach())
        running_count += 1
        global_step = step + 1

        if global_step % args.log_every == 0 or global_step == args.iters:
            now = time.time()
            ms = 1000.0 * (now - t_interval) / max(1, running_count)
            t_interval = now
            lr_now = optimizer.param_groups[0]["lr"]
            print(f"step {global_step:6d}/{args.iters}  loss={running_loss / running_count:.6f}  "
                  f"lr={lr_now:.2e}  {ms:.1f} ms/step", flush=True)
            running_loss, running_count = 0.0, 0

        if global_step % args.save_every == 0 and global_step < args.iters:
            save_checkpoint(out_dir / "last.pth", model, optimizer, scheduler,
                            global_step, best_psnr, args)

        if global_step % args.val_every == 0 or global_step == args.iters:
            print(f"evaluating at step {global_step} ...", flush=True)
            metrics = evaluate(model, args.benchmark_dir, device, args.scale, args.scale)
            avg = metrics.get("average", {}).get("psnr", float("nan"))
            print(f"step {global_step}: average PSNR={avg:.4f}  "
                  f"SSIM={metrics.get('average', {}).get('ssim', float('nan')):.4f}", flush=True)
            with metrics_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"step": global_step, "metrics": metrics}) + "\n")

            if avg > best_psnr:
                best_psnr = avg
                save_checkpoint(out_dir / "best.pth", model, optimizer, scheduler,
                                global_step, best_psnr, args)
                print(f"  saved new best.pth (PSNR {best_psnr:.4f})", flush=True)

            save_checkpoint(out_dir / "last.pth", model, optimizer, scheduler,
                            global_step, best_psnr, args)
            model.train()

    save_checkpoint(out_dir / "last.pth", model, optimizer, scheduler,
                    args.iters, best_psnr, args)
    print(f"done: {out_dir}  best_psnr={best_psnr:.4f}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["B", "D", "H"], required=True)
    parser.add_argument("--train-dir", default="datasets")
    parser.add_argument("--benchmark-dir", default="datasets/benchmark")
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--scale", type=int, default=4)
    parser.add_argument("--patch-size", type=int, default=64, help="LR patch size; HR = patch*scale")
    parser.add_argument("--patch-cache", default="datasets/DIV2K_train_patches")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--iters", type=int, default=50000)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--eta-min", type=float, default=1e-6)
    parser.add_argument("--subset", type=int, default=400, help="use the first N DIV2K train images")
    parser.add_argument("--num-workers", type=int, default=0,
                        help="DataLoader workers; 0 is required under the Windows sandbox")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--save-every", type=int, default=10000)
    parser.add_argument("--val-every", type=int, default=5000)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--checkpoint", default=None)
    args = parser.parse_args()
    if args.out_dir is None:
        args.out_dir = f"runs/LSNet-{args.model}"

    if args.eval_only:
        if not args.checkpoint:
            parser.error("--eval-only requires --checkpoint")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = build_model(args.model, scale=args.scale).to(device)
        ckpt = torch.load(args.checkpoint, map_location="cpu")
        model.load_state_dict(ckpt["model"])
        metrics = evaluate(model, args.benchmark_dir, device, args.scale, args.scale)
        out = Path(args.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "eval.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        print(json.dumps(metrics, indent=2))
        return

    train(args)


if __name__ == "__main__":
    main()
