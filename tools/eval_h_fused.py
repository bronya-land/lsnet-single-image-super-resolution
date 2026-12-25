"""Evaluate LSNet-H before/after re-parameterization fusion."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models import build_model
from train import evaluate


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model("LSNet-H", scale=4).to(device)
    ckpt = torch.load(root / "runs" / "LSNet-H" / "best.pth", map_location="cpu")
    model.load_state_dict(ckpt["model"])
    model.eval()

    before = evaluate(model, root / "datasets" / "benchmark", device)
    model.eval()

    # pixel-level reference before fusion
    from train import load_y
    import torch.nn.functional as F
    hr = load_y(sorted((root / "datasets" / "benchmark" / "Set5" / "HR").glob("*.png"))[0])
    h, w = hr.shape
    lr = torch.from_numpy(hr).unsqueeze(0).unsqueeze(0)
    lr = F.interpolate(lr, size=(h // 4, w // 4), mode="bicubic",
                       align_corners=False).clamp(0, 1).to(device)
    with torch.inference_mode():
        ref = model(lr).clamp(0, 1)

    model.fuse()
    after = evaluate(model, root / "datasets" / "benchmark", device)
    with torch.inference_mode():
        fused = model(lr).clamp(0, 1)
    max_diff = float((fused - ref).abs().max())

    result = {"before": before, "after": after, "max_abs_diff": max_diff}
    out = root / "runs" / "h_fused_eval.json"
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
