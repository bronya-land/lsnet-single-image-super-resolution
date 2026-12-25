from __future__ import annotations

import csv
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(r"D:\intelligence_system\ClassDesign")
BENCH = ROOT / "datasets" / "benchmark"
OUT = ROOT / "test_images"
SCALE = 4

# 12 张覆盖人脸、毛发、文字、建筑线条与玻璃反光的测试图。
SELECTIONS = [
    ("Set5_0001", "Set5", "0001.png", "婴儿面部，皮肤与针织帽纹理"),
    ("Set5_0002", "Set5", "0002.png", "鸟喙与羽毛，细密边缘"),
    ("Set5_0003", "Set5", "0003.png", "蝴蝶翅膀，细线纹理"),
    ("Set5_0004", "Set5", "0004.png", "儿童面部与卷发"),
    ("Set5_0005", "Set5", "0005.png", "女性面部与花纹头巾"),
    ("Set14_0001", "Set14", "0001.png", "山魈面部，毛发与高饱和纹理"),
    ("Set14_0005", "Set14", "0005.png", "女孩面部与针织衣物纹理"),
    ("Set14_0013", "Set14", "0013.png", "文字与图标，检验边缘锐度"),
    ("Urban100_0001", "Urban100", "0001.png", "建筑立面，规则窗格线条"),
    ("Urban100_0002", "Urban100", "0002.png", "玻璃屋顶，密集斜线与反光"),
    ("Urban100_0005", "Urban100", "0005.png", "高层玻璃幕墙，透视线条"),
    ("BSD100_0007", "BSD100", "0007.png", "老虎毛发与草地纹理"),
]


def _font(size: int):
    for path in [r"C:\Windows\Fonts\arial.ttf", r"C:\Windows\Fonts\segoeui.ttf"]:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def make_contact_sheet(items: list[tuple[str, Path]], out_path: Path) -> None:
    cols = 4
    cell_w, cell_h, label_h = 280, 220, 30
    rows = (len(items) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * cell_w, rows * (cell_h + label_h) + 40), "white")
    draw = ImageDraw.Draw(sheet)
    font = _font(16)
    title_font = _font(22)
    draw.text((10, 8), "Manual test inputs (LR, before x4 upscaling)", fill="black", font=title_font)
    for i, (name, path) in enumerate(items):
        img = Image.open(path).convert("RGB")
        scale = min((cell_w - 16) / img.width, (cell_h - 12) / img.height)
        img = img.resize(
            (max(1, int(round(img.width * scale))), max(1, int(round(img.height * scale)))),
            Image.Resampling.LANCZOS,
        )
        x = (i % cols) * cell_w + (cell_w - img.width) // 2
        y = 40 + (i // cols) * (cell_h + label_h) + (cell_h - img.height) // 2
        sheet.paste(img, (x, y))
        draw.text(
            ((i % cols) * cell_w + 8, 40 + (i // cols) * (cell_h + label_h) + cell_h + 2),
            name,
            fill="black",
            font=font,
        )
    sheet.save(out_path)
    print(f"saved {out_path}")


def main() -> None:
    lr_dir = OUT / "LR"
    hr_dir = OUT / "HR"
    lr_dir.mkdir(parents=True, exist_ok=True)
    hr_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    lr_items = []
    for name, dataset, filename, note in SELECTIONS:
        src = BENCH / dataset / "HR" / filename
        img = Image.open(src).convert("RGB")
        w, h = img.size
        w4, h4 = (w // SCALE) * SCALE, (h // SCALE) * SCALE
        if (w4, h4) != (w, h):
            img = img.crop((0, 0, w4, h4))
        lr = img.resize((w4 // SCALE, h4 // SCALE), Image.Resampling.BICUBIC)
        hr_path = hr_dir / f"{name}.png"
        lr_path = lr_dir / f"{name}.png"
        img.save(hr_path)
        lr.save(lr_path)
        lr_items.append((name, lr_path))
        rows.append(
            {
                "name": name,
                "dataset": dataset,
                "source": str(src.relative_to(ROOT)),
                "hr_width": w4,
                "hr_height": h4,
                "lr_width": lr.width,
                "lr_height": lr.height,
                "note": note,
            }
        )

    with (OUT / "manifest.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["name", "dataset", "source", "hr_width", "hr_height", "lr_width", "lr_height", "note"],
        )
        writer.writeheader()
        writer.writerows(rows)

    make_contact_sheet(lr_items, OUT / "preview_LR.png")

    table = "\n".join(
        f"| `{r['name']}` | {r['dataset']} | {r['hr_width']}×{r['hr_height']} | {r['lr_width']}×{r['lr_height']} | {r['note']} |"
        for r in rows
    )
    readme = f"""# 手动降分辨率测试图

本文件夹用于测试 `LR → ×4 SR` 系统的实际清晰度。`LR/` 是输入，`HR/` 是原始高分辨率参考图，二者文件名一一对应。

## 生成方式

- 从 DIV2K 官方 benchmark 的 Set5 / Set14 / BSD100 / Urban100 中选 12 张。
- 若原图宽高不是 4 的倍数，先裁到 4 的倍数，再用 **Pillow BICUBIC** 将宽高各缩小到 1/4。
- 因此 `HR` 的尺寸恰好是 `LR` 的 4 倍，和模型训练时的 bicubic ×4 退化一致。
- 没有使用最近邻、双线性或真实相机模糊，避免引入训练分布之外的退化。

## 目录

```text
test_images/
├── LR/                 # 上传到系统的低分辨率输入
├── HR/                 # 对应的高分辨率参考图
├── preview_LR.png      # 12 张 LR 的缩略图
├── manifest.csv        # 文件名、来源、尺寸、内容说明
└── README.md
```

## 文件清单

| 文件名 | 数据集 | HR 尺寸 | LR 尺寸 | 内容 |
|---|---:|---:|---:|---|
{table}

## 使用方式

1. 打开系统 `http://127.0.0.1:8000`。
2. 上传 `LR/` 中的任意一张 PNG。
3. 系统会输出 4× 结果；将结果与 `HR/` 中同名图片对比。
4. 建议优先看：`Set14_0013`（文字边缘）、`Urban100_0002`（密集斜线）、`BSD100_0007`（毛发）、`Set5_0001`（皮肤与帽檐）。

## 说明

- 当前系统固定使用 LSNet-B（100k，×4，Y 通道超分，Cb/Cr 双三次上采样）。
- 这些 LR 输入边长在 80–256 之间，远小于系统 1024 的输入上限。
- 轻量模型对极细纹理可能偏平滑；这组图同时包含“容易”和“困难”样本，便于判断是模型能力问题还是单张图的内容/退化问题。
- 若要看真实手机/相机照片，建议直接用系统上传原图；本文件夹的 bicubic 退化与训练一致，不代表真实退化。
"""
    (OUT / "README.md").write_text(readme, encoding="utf-8")
    print(f"wrote {OUT / 'README.md'} ({len(rows)} images)")


if __name__ == "__main__":
    main()
