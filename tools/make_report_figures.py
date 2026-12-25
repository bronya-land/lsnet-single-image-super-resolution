import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
FONT = r"C:\Windows\Fonts\simhei.ttf"

def font(size):
    return ImageFont.truetype(FONT, size)

def center_text(d, box, text, f, fill=(30, 30, 30)):
    x0, y0, x1, y1 = box
    bbox = d.multiline_textbbox((0, 0), text, font=f, spacing=8)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    d.multiline_text(((x0 + x1 - tw) / 2, (y0 + y1 - th) / 2), text,
                     font=f, fill=fill, spacing=8, align="center")

def box(d, xy, text, fill, outline, f, width=3):
    d.rounded_rectangle(xy, radius=18, fill=fill, outline=outline, width=width)
    center_text(d, xy, text, f)

def arrow(d, p1, p2, color=(80, 80, 80), width=4):
    d.line([p1, p2], fill=color, width=width)
    # simple arrow head
    import math
    ang = math.atan2(p2[1] - p1[1], p2[0] - p1[0])
    L = 14
    for a in (ang + 2.6, ang - 2.6):
        d.line([p2, (p2[0] + L * math.cos(a), p2[1] + L * math.sin(a))], fill=color, width=width)

def make_arch():
    W, H = 1800, 980
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    f_title = font(34)
    f_box = font(26)
    f_small = font(21)
    d.text((70, 40), "轻量单图超分系统总体架构", font=f_title, fill=(20, 20, 20))

    blue = (232, 242, 255); blue_o = (70, 120, 200)
    green = (232, 248, 238); green_o = (50, 150, 90)
    orange = (255, 244, 228); orange_o = (210, 140, 40)
    gray = (244, 244, 246); gray_o = (130, 130, 140)

    browser = (70, 170, 560, 330)
    app = (690, 150, 1190, 370)
    model = (690, 470, 1190, 690)
    sqlite = (70, 470, 470, 690)
    outputs = (1330, 470, 1720, 690)
    data = (70, 760, 560, 910)
    train = (690, 760, 1190, 910)
    evalr = (1330, 760, 1720, 910)

    box(d, browser, "浏览器 UI\n上传 LR / 示例\nLR 与 HR 双栏\n下载 / 历史", blue, blue_o, f_box)
    box(d, app, "HTTP 服务 app.py\nGET /  /api/health  /api/info\nPOST /api/sr  /api/clear\nGET /api/history  /outputs/*", green, green_o, f_box)
    box(d, model, "ModelStore\nruns100k/LSNet-B/best.pth\nY 通道 ×4 推理\nwarmup 预热", orange, orange_o, f_box)
    box(d, sqlite, "SQLite\ndata/app.db\nhistory 表\n（旧表归档 legacy）", gray, gray_o, f_box)
    box(d, outputs, "outputs/\n时间戳_x4.png\n原图 + 重建结果", gray, gray_o, f_box)
    box(d, data, "datasets/\nDIV2K / Set5 / Set14\nBSD100 / Urban100\nsamples/lr_0001.png", blue, blue_o, f_small)
    box(d, train, "离线训练\ntrain.py + 6400 patch\nLSNet-B/D/H\n100k iters", orange, orange_o, f_small)
    box(d, evalr, "离线评测\ntools/benchmark_latency.py\ntools/compare_runs.py\nresults/", gray, gray_o, f_small)

    arrow(d, (560, 250), (690, 250))
    d.text((585, 210), "HTTP", font=f_small, fill=(80, 80, 80))
    arrow(d, (940, 370), (940, 470))
    d.text((955, 405), "load / infer", font=f_small, fill=(80, 80, 80))
    arrow(d, (690, 540), (470, 540))
    d.text((520, 500), "history", font=f_small, fill=(80, 80, 80))
    arrow(d, (1190, 560), (1330, 560))
    d.text((1225, 520), "save", font=f_small, fill=(80, 80, 80))
    arrow(d, (560, 835), (690, 835))
    d.text((590, 795), "离线", font=f_small, fill=(80, 80, 80))
    arrow(d, (1190, 835), (1330, 835))
    d.text((1220, 795), "checkpoint", font=f_small, fill=(80, 80, 80))

    d.text((70, 930), "说明：在线系统只做 LR→HR 重建，不在界面内做 B/D/H 或 Bicubic 对比；对比实验在报告第 7 章离线完成。",
           font=f_small, fill=(90, 90, 90))
    img.save(OUT / "fig_system_arch.png")

def make_networks():
    W, H = 1900, 1320
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    f_title = font(34)
    f_label = font(28)
    f_box = font(23)
    f_tiny = font(18)
    d.text((60, 30), "三种轻量超分网络结构（B / D / H）", font=f_title, fill=(20, 20, 20))

    colors = {
        "in": ((232, 242, 255), (70, 120, 200)),
        "block": ((255, 246, 230), (210, 140, 40)),
        "head": ((232, 248, 238), (50, 150, 90)),
        "out": ((245, 235, 250), (140, 90, 180)),
        "skip": ((244, 244, 246), (130, 130, 140)),
    }

    def row(y, label, boxes):
        d.text((70, y + 28), label, font=f_label, fill=(20, 20, 20))
        x = 230
        for i, (txt, kind, w) in enumerate(boxes):
            box(d, (x, y, x + w, y + 100), txt, colors[kind][0], colors[kind][1], f_box)
            if i < len(boxes) - 1:
                arrow(d, (x + w, y + 50), (x + w + 42, y + 50), width=3)
            x += w + 42

    row(100, "LSNet-B", [("输入 LR", "in", 150), ("Shallow\n3×3, 1→64", "block", 180),
                         ("RB × 3\n64→64", "block", 180), ("Head\n64→64→32→r×r", "head", 210),
                         ("Pixel\nShuffle", "head", 150), ("+ Bicubic\n全局残差", "skip", 180),
                         ("输出 HR", "out", 150)])
    row(370, "LSNet-D", [("输入 LR", "in", 150), ("Shallow\n3×3, 1→64", "block", 180),
                         ("PDB × 3\n半蒸馏", "block", 180), ("Head\n64→64→32→r×r", "head", 210),
                         ("Pixel\nShuffle", "head", 150), ("+ Bicubic\n全局残差", "skip", 180),
                         ("输出 HR", "out", 150)])
    row(640, "LSNet-H", [("输入 LR", "in", 150), ("Shallow\n3×3, 1→64", "block", 180),
                         ("HRFB × 4\n三分支", "block", 180), ("Concat\n256→64", "block", 180),
                         ("Head\n32→r×r", "head", 180), ("Pixel\nShuffle", "head", 150),
                         ("+ Bicubic", "skip", 150), ("输出 HR", "out", 140)])

    # PDB detail
    y0 = 890
    d.text((70, y0), "PDB 细节（LSNet-D）", font=f_label, fill=(20, 20, 20))
    pdb = (70, y0 + 50, 880, y0 + 380)
    d.rounded_rectangle(pdb, radius=14, outline=(180, 180, 190), width=2)
    d.text((95, y0 + 70), "h = Conv3×3 64→64 + ReLU\nsplit 32/32 → 16/16 → 8/8\nemit: 32, 16, 8, 8；concat = 64\n1×1 64→64 → SE(r=8) → + x",
           font=f_tiny, fill=(40, 40, 40), spacing=10)
    # tiny chain
    xs = 110
    for txt, w in [("32", 70), ("16", 70), ("8", 70), ("8", 70)]:
        box(d, (xs, y0 + 205, xs + w, y0 + 285), txt, colors["block"][0], colors["block"][1], f_tiny)
        xs += w + 35
    d.text((110, y0 + 305), "逐级减半，后段通道少、算力低；concat 宽度恒为 C。",
           font=f_tiny, fill=(80, 80, 80))

    # HRFB detail
    hr = (950, y0 + 50, 1830, y0 + 380)
    d.text((950, y0), "HRFB 细节（LSNet-H）", font=f_label, fill=(20, 20, 20))
    d.rounded_rectangle(hr, radius=14, outline=(180, 180, 190), width=2)
    d.text((975, y0 + 70), "Branch A: 1×1 64→32 → 3×3 32→32 → 1×1 32→64\nBranch B: 3×3 64→64 + 1×1 64→64 + identity（可融合）\nBranch C: DW7×7 64→64 → 1×1 64→64\n融合: 1×1 64→64，out = x + 0.2 · y",
           font=f_tiny, fill=(40, 40, 40), spacing=10)
    d.text((975, y0 + 310), "4 块输出 concat 256 → 1×1 256→64，再做 ×4 上采样。",
           font=f_tiny, fill=(80, 80, 80))

    img.save(OUT / "fig_networks.png")

def make_curves():
    import json, statistics
    series = {}
    for name in ["B", "D", "H"]:
        rows = {}
        roots = [
            ROOT / "runs100k" / f"LSNet-{name}",
            ROOT / "runs100k" / "seeds" / "seed1" / f"LSNet-{name}",
            ROOT / "runs100k" / "seeds" / "seed2" / f"LSNet-{name}",
        ]
        for root in roots:
            p = root / "metrics.jsonl"
            if not p.exists():
                continue
            for line in p.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                if "step" in r and "metrics" in r:
                    rows.setdefault(r["step"], []).append(r["metrics"]["average"]["psnr"])
        series[name] = [(step, statistics.mean(vals)) for step, vals in sorted(rows.items())
                        if len(vals) == 3]

    W, H = 1600, 900
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    f_title = font(32); f_axis = font(24); f_leg = font(24); f_tick = font(20)
    d.text((70, 35), "训练过程验证集平均 PSNR（三次种子均值，100k）", font=f_title, fill=(20, 20, 20))

    left, top, right, bottom = 130, 110, 1510, 760
    d.line([(left, top), (left, bottom)], fill=(50, 50, 50), width=3)
    d.line([(left, bottom), (right, bottom)], fill=(50, 50, 50), width=3)
    xmax = 100000
    ymin, ymax = 22.0, 23.7

    def X(v): return left + (right - left) * v / xmax
    def Y(v): return bottom - (bottom - top) * (v - ymin) / (ymax - ymin)

    for v in [22.0, 22.5, 23.0, 23.5]:
        y = Y(v)
        d.line([(left, y), (right, y)], fill=(225, 225, 230), width=1)
        d.text((70, y - 12), f"{v:.1f}", font=f_tick, fill=(80, 80, 80))
    for v in range(0, 100001, 20000):
        x = X(v)
        d.line([(x, top), (x, bottom)], fill=(235, 235, 240), width=1)
        d.text((x - 22, bottom + 12), f"{v//1000}k", font=f_tick, fill=(80, 80, 80))
    d.text((700, 825), "迭代次数", font=f_axis, fill=(60, 60, 60))
    d.text((25, 420), "PSNR / dB", font=f_axis, fill=(60, 60, 60))

    colors = {"B": (60, 120, 210), "D": (40, 160, 100), "H": (220, 130, 40)}
    for name, pts in series.items():
        if not pts:
            continue
        d.line([(X(x), Y(y)) for x, y in pts], fill=colors[name], width=5)
        for x, y in pts:
            d.ellipse((X(x) - 5, Y(y) - 5, X(x) + 5, Y(y) + 5), fill=colors[name])

    # legend
    lx, ly = 980, 560
    for i, name in enumerate(["B", "D", "H"]):
        d.line([(lx, ly + i * 45), (lx + 55, ly + i * 45)], fill=colors[name], width=6)
        d.text((lx + 70, ly + i * 45 - 14), f"LSNet-{name}", font=f_leg, fill=(50, 50, 50))

    # bicubic baseline
    yb = Y(22.1048)
    d.line([(left, yb), (right, yb)], fill=(150, 150, 150), width=3)
    d.text((left + 255, yb - 30), "Bicubic 22.1048", font=f_tick, fill=(110, 110, 110))

    img.save(OUT / "fig_training_curves.png")

if __name__ == "__main__":
    make_arch()
    make_networks()
    make_curves()
    print("figures written:", OUT)
