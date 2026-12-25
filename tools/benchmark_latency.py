"""Measure parameter count and single-image latency of trained checkpoints.

Run after training:
    python tools/benchmark_latency.py --runs runs
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models import build_model, count_parameters


def cuda_latency(model: torch.nn.Module, device: torch.device,
                 size: int = 64, iters: int = 100) -> float:
    x = torch.randn(1, 1, size, size, device=device)
    model.eval()
    with torch.inference_mode():
        for _ in range(10):
            model(x)
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            model(x)
        end.record()
        torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def cpu_latency(model: torch.nn.Module, size: int = 64, iters: int = 5) -> float:
    x = torch.randn(1, 1, size, size)
    model.eval()
    with torch.inference_mode():
        model(x)
        t0 = time.perf_counter()
        for _ in range(iters):
            model(x)
        return 1000.0 * (time.perf_counter() - t0) / iters


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", default="runs")
    parser.add_argument("--out", default="runs/latency.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    for name in ("LSNet-B", "LSNet-D", "LSNet-H"):
        ckpt_path = Path(args.runs) / name / "best.pth"
        if not ckpt_path.exists():
            print(f"skip {name}: no {ckpt_path}")
            continue
        model = build_model(name, scale=4).to(device)
        ckpt = torch.load(ckpt_path, map_location="cpu")
        model.load_state_dict(ckpt["model"])
        cpu_model = build_model(name, scale=4)
        cpu_model.load_state_dict(ckpt["model"])
        rows.append({
            "model": name,
            "params": count_parameters(model),
            "gpu_ms": round(cuda_latency(model, device), 3),
            "cpu_ms": round(cpu_latency(cpu_model, size=64, iters=5), 3),
            "fused": False,
        })
        if name == "LSNet-H":
            model.fuse()
            cpu_model.fuse()
            rows.append({
                "model": name + "-fused",
                "params": count_parameters(model),
                "gpu_ms": round(cuda_latency(model, device), 3),
                "cpu_ms": round(cpu_latency(cpu_model, size=64, iters=5), 3),
                "fused": True,
            })

    out = Path(args.out)
    out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(json.dumps(rows, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
