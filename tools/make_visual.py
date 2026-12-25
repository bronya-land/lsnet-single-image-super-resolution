"""Create a qualitative comparison figure for the report/UI."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models import build_model

ROOT = Path(__file__).resolve().parents[1]
SCALE = 4


def load_model(name: str, device: torch.device):
    model = build_model(name, scale=SCALE).to(device)
    ckpt = torch.load(ROOT / "runs100k" / name / "best.pth", map_location="cpu")
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model


def sr_rgb(model, img: Image.Image, device: torch.device) -> Image.Image:
    ycbcr = np.array(img.convert("YCbCr"))
    y = torch.from_numpy(ycbcr[:, :, 0]).float().div(255).unsqueeze(0).unsqueeze(0)
    h, w = ycbcr.shape[:2]
    lr = F.interpolate(y, size=(h // SCALE, w // SCALE), mode="bicubic",
                       align_corners=False).clamp(0, 1).to(device)
    with torch.inference_mode():
        out = model(lr).clamp(0, 1).squeeze().cpu().numpy()
    out = (out * 255).round().astype(np.uint8)
    cb = Image.fromarray(ycbcr[:, :, 1]).resize((out.shape[1], out.shape[0]), Image.BICUBIC)
    cr = Image.fromarray(ycbcr[:, :, 2]).resize((out.shape[1], out.shape[0]), Image.BICUBIC)
    merged = np.stack([out, np.array(cb), np.array(cr)], axis=-1)
    return Image.fromarray(merged, mode="YCbCr").convert("RGB")


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    src = ROOT / "datasets" / "benchmark" / "Set5" / "HR" / "0001.png"
    gt = Image.open(src).convert("RGB")
    w, h = gt.size
    bicubic = gt.resize((w // SCALE, h // SCALE), Image.BICUBIC).resize((w, h), Image.BICUBIC)
    models = {name: load_model(name, device) for name in ("LSNet-B", "LSNet-D", "LSNet-H")}
    panels = [("GT", gt), ("Bicubic", bicubic)]
    for name, model in models.items():
        panels.append((name, sr_rgb(model, gt, device)))

    label_h = 32
    canvas = Image.new("RGB", (w * len(panels), h + label_h), "white")
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype(r"C:\Windows\Fonts\arial.ttf", 20)
    except OSError:
        font = ImageFont.load_default()
    for i, (label, im) in enumerate(panels):
        canvas.paste(im, (i * w, label_h))
        draw.text((i * w + 8, 6), label, fill="black", font=font)

    out_dir = ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    canvas.save(out_dir / "qualitative_Set5_0001.png")
    for label, im in panels:
        im.save(out_dir / f"panel_{label.lower().replace('-', '_')}.png")
    print(f"wrote {out_dir / 'qualitative_Set5_0001.png'} ({canvas.size})")


if __name__ == "__main__":
    main()
