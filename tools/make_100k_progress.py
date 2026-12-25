"""Render a snapshot dashboard for the ongoing 100k runs with PIL only."""
from __future__ import annotations

import json
import re
import statistics
from datetime import datetime, timedelta
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs100k"
OUT = RUNS / "progress.png"
S = 2  # supersampling factor
W, H = 1800, 1150

BG = (245, 247, 251)
CARD = (255, 255, 255)
INK = (23, 32, 51)
MUTED = (100, 116, 139)
LINE = (226, 232, 240)
BLUE = (37, 99, 235)
ORANGE = (245, 158, 11)
PURPLE = (139, 92, 246)
GREEN = (16, 185, 129)
RED = (239, 68, 68)

MODELS = [
    ("B", "LSNet-B", "标准残差基线", "282,224", BLUE),
    ("D", "LSNet-D", "渐进半蒸馏", "260,120", ORANGE),
    ("H", "LSNet-H", "混合重参数融合", "304,368", PURPLE),
]


def pick_font(bold: bool = False) -> str:
    candidates = [
        r"C:\Windows\Fonts\msyhbd.ttc" if bold else r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
        r"C:\Windows\Fonts\arial.ttf",
    ]
    for p in candidates:
        if Path(p).exists():
            return p
    return r"C:\Windows\Fonts\arial.ttf"


def F(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(pick_font(bold), size * S)


def box(d: ImageDraw.ImageDraw, xy, fill=CARD, outline=None, radius=18, width=1):
    d.rounded_rectangle([v * S for v in xy], radius=radius * S, fill=fill,
                        outline=outline, width=width * S)


def text(d: ImageDraw.ImageDraw, xy, s, size=22, color=INK, bold=False,
         anchor="la", spacing=6):
    d.multiline_text((xy[0] * S, xy[1] * S), s, font=F(size, bold),
                     fill=color, anchor=anchor, spacing=spacing * S)


def pill(d: ImageDraw.ImageDraw, x, y, label, color, fill_alpha=True):
    f = F(16, True)
    tw = d.textlength(label, font=f) / S
    w = tw + 28
    h = 30
    fill = tuple(color) + (28,) if fill_alpha else CARD
    d.rounded_rectangle([x * S, y * S, (x + w) * S, (y + h) * S],
                        radius=15 * S, fill=fill, outline=color, width=1 * S)
    d.text(((x + 14) * S, (y + 15) * S), label, font=f, fill=color, anchor="lm")
    return w


def read_metrics(model: str):
    p = RUNS / f"LSNet-{model}" / "metrics.jsonl"
    if not p.exists():
        return []
    rows = []
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def log_info(model: str):
    p = RUNS / f"LSNet-{model}.log"
    if not p.exists():
        return {"step": 0, "ms": None, "loss": None}
    lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
    step, ms, loss = 0, None, None
    pat = re.compile(r"step\s+(\d+)/100000\s+loss=([\d.]+)\s+lr=.*?\s+([\d.]+) ms/step")
    speeds = []
    for line in lines[-300:]:
        m = pat.search(line)
        if m:
            step = int(m.group(1))
            loss = float(m.group(2))
            speeds.append(float(m.group(3)))
    if speeds:
        ms = statistics.median(speeds[-20:])
    return {"step": step, "ms": ms, "loss": loss}


def fmt_int(n: int) -> str:
    return f"{n:,}"


def main() -> None:
    now = datetime.now().replace(microsecond=0)
    data = {}
    for m, *_ in MODELS:
        rows = read_metrics(m)
        info = log_info(m)
        step = rows[-1]["step"] if rows else 0
        step = max(step, info["step"])
        last = rows[-1]["metrics"] if rows else None
        best = max(rows, key=lambda r: r["metrics"]["average"]["psnr"]) if rows else None
        data[m] = {"rows": rows, "info": info, "step": step, "last": last,
                   "last_step": rows[-1]["step"] if rows else 0, "best": best}

    # overall progress: B 100k + D current + H current, out of 300k
    done = sum(min(v["step"], 100000) for v in data.values())
    overall = done / 300000.0

    # ETA: remaining D + full H (H not started)
    d_step = data["D"]["step"]
    d_ms = data["D"]["info"]["ms"] or 48.0
    h_start = now + timedelta(milliseconds=max(0, 100000 - d_step) * d_ms)
    h_ms = data["H"]["info"]["ms"] or 70.0
    h_done = now + timedelta(milliseconds=max(0, 100000 - d_step) * d_ms
                             + max(0, 100000 - data["H"]["step"]) * h_ms)

    img = Image.new("RGB", (W * S, H * S), BG)
    d = ImageDraw.Draw(img)

    # header
    text(d, (60, 42), "LSNet 100k 训练进度", 42, INK, True)
    text(d, (60, 100), f"快照 {now:%Y-%m-%d %H:%M:%S}   ·   目标 100,000 步/模型   ·   DIV2K 400 张",
         18, MUTED)
    text(d, (1740, 50), f"总进度 {overall*100:.1f}%", 30, BLUE, True, anchor="ra")
    # overall bar
    x0, y0, x1 = 60, 135, 1740
    d.rounded_rectangle([x0 * S, y0 * S, x1 * S, (y0 + 12) * S], radius=6 * S, fill=(226, 232, 240))
    d.rounded_rectangle([x0 * S, y0 * S, (x0 + (x1 - x0) * overall) * S, (y0 + 12) * S],
                        radius=6 * S, fill=BLUE)

    # model cards
    card_y, card_h = 185, 205
    card_w = 540
    for i, (m, name, sub, params, color) in enumerate(MODELS):
        x = 60 + i * 570
        box(d, (x, card_y, x + card_w, card_y + card_h))
        d.rounded_rectangle([x * S, card_y * S, (x + 7) * S, (card_y + card_h) * S],
                            radius=3 * S, fill=color)
        v = data[m]
        step = v["step"]
        pct = min(step / 100000.0, 1.0)
        if step >= 100000:
            status, sc = "已完成", GREEN
        elif m == "H" and step == 0:
            status, sc = "排队中", MUTED
        else:
            status, sc = "训练中", color
        text(d, (x + 28, card_y + 22), name, 28, INK, True)
        pill(d, x + 190, card_y + 22, status, sc)
        text(d, (x + card_w - 24, card_y + 25), f"{pct*100:.1f}%", 28, sc, True, anchor="ra")
        text(d, (x + 28, card_y + 68), sub, 17, MUTED)
        text(d, (x + 28, card_y + 102), f"{fmt_int(step)} / 100,000", 21, INK, True)
        text(d, (x + card_w - 24, card_y + 102), f"参数 {params}", 17, MUTED, anchor="ra")
        # progress
        bx0, by0 = x + 28, card_y + 137
        bx1 = x + card_w - 28
        d.rounded_rectangle([bx0 * S, by0 * S, bx1 * S, (by0 + 10) * S], radius=5 * S,
                            fill=(241, 245, 249))
        d.rounded_rectangle([bx0 * S, by0 * S, (bx0 + (bx1 - bx0) * pct) * S, (by0 + 10) * S],
                            radius=5 * S, fill=color)
        if v["last"]:
            psnr = v["last"]["average"]["psnr"]
            ssim = v["last"]["average"]["ssim"]
            text(d, (x + 28, card_y + 162), f"验证 @{v['last_step']//1000}k：PSNR {psnr:.4f} / SSIM {ssim:.4f}",
                 16, MUTED)
        else:
            text(d, (x + 28, card_y + 162), "尚未产生验证指标", 16, MUTED)
        speed = v["info"]["ms"]
        text(d, (x + card_w - 24, card_y + 162), f"{speed:.1f} ms/step" if speed else "—",
             16, MUTED, anchor="ra")

    # left chart card
    cx, cy, cw, ch = 60, 420, 1100, 520
    box(d, (cx, cy, cx + cw, cy + ch))
    text(d, (cx + 30, cy + 24), "平均 PSNR 随训练步数变化", 26, INK, True)
    text(d, (cx + 30, cy + 62), "验证集：Set5 + Set14 + BSD100 + Urban100（219 张，Y 通道）",
         16, MUTED)

    # plot area
    px0, py0, px1, py1 = cx + 90, cy + 125, cx + cw - 40, cy + ch - 75
    # y range
    ymin, ymax = 22.95, 23.72
    def X(step):
        return px0 + (px1 - px0) * step / 100000.0
    def Y(psnr):
        return py1 - (py1 - py0) * (psnr - ymin) / (ymax - ymin)

    # grid + labels
    for tick in (0, 20000, 40000, 60000, 80000, 100000):
        xx = X(tick)
        d.line([xx * S, py0 * S, xx * S, py1 * S], fill=LINE, width=1 * S)
        text(d, (xx, py1 + 18), f"{tick//1000}k", 16, MUTED, anchor="ma")
    for val in (23.0, 23.2, 23.4, 23.6):
        yy = Y(val)
        d.line([px0 * S, yy * S, px1 * S, yy * S], fill=LINE, width=1 * S)
        text(d, (px0 - 18, yy), f"{val:.1f}", 16, MUTED, anchor="rm")
    text(d, (cx + 30, py0 - 10), "PSNR / dB", 15, MUTED)

    # curves
    for m, name, _sub, _params, color in MODELS:
        rows = data[m]["rows"]
        if not rows:
            continue
        pts = [(X(r["step"]), Y(r["metrics"]["average"]["psnr"])) for r in rows]
        if len(pts) > 1:
            d.line([(x * S, y * S) for x, y in pts], fill=color, width=3 * S, joint="curve")
        for x, y in pts:
            d.ellipse([(x - 3.2) * S, (y - 3.2) * S, (x + 3.2) * S, (y + 3.2) * S],
                      fill=CARD, outline=color, width=2 * S)
        lx, ly = pts[-1]
        psnr = data[m]["last"]["average"]["psnr"]
        if m == "B":
            text(d, (lx - 8, ly - 26), f"{name} {psnr:.3f}", 15, color, True, anchor="ra")
        elif m == "D":
            text(d, (lx - 8, ly + 10), f"{name} {psnr:.3f}", 15, color, True, anchor="ra")
        else:
            text(d, (lx - 8, ly + 10), f"{name} {psnr:.3f}", 15, color, True, anchor="ra")

    # 图例放在右下角空白处，避免压住曲线
    lx0, ly0 = px1 - 200, py1 - 92
    for i, (m, name, _sub, _params, color) in enumerate(MODELS):
        yy = ly0 + i * 26
        d.line([lx0 * S, yy * S, (lx0 + 26) * S, yy * S], fill=color, width=4 * S)
        d.ellipse([(lx0 + 10) * S, (yy - 4) * S, (lx0 + 18) * S, (yy + 4) * S], fill=color)
        suffix = "（已完成）" if data[m]["step"] >= 100000 else ("（训练中）" if data[m]["step"] > 0 else "（排队）")
        text(d, (lx0 + 38, yy - 9), name + suffix,
             15, INK if m != "H" or data[m]["step"] else MUTED)

    # right panel
    rx, ry, rw, rh = 1200, 420, 540, 520
    box(d, (rx, ry, rx + rw, ry + rh))
    text(d, (rx + 28, ry + 24), "最新验证平均 PSNR", 24, INK, True)
    text(d, (rx + 28, ry + 60), "Bicubic 基线 22.1048", 15, MUTED)
    # bars
    bx, bw = rx + 130, rw - 190
    base_val, max_val = 22.0, 23.75
    for i, (m, name, _sub, _params, color) in enumerate(MODELS):
        yy = ry + 120 + i * 78
        text(d, (rx + 28, yy + 14), name, 17, INK, True)
        d.rounded_rectangle([bx * S, (yy + 8) * S, (bx + bw) * S, (yy + 38) * S],
                            radius=8 * S, fill=(241, 245, 249))
        if data[m]["last"]:
            val = data[m]["last"]["average"]["psnr"]
            w = bw * (val - base_val) / (max_val - base_val)
            d.rounded_rectangle([bx * S, (yy + 8) * S, (bx + w) * S, (yy + 38) * S],
                                radius=8 * S, fill=color)
            text(d, (bx + w + 10, yy + 14), f"{val:.4f}", 17, color, True)
        else:
            text(d, (bx + 12, yy + 14), "等待 H 训练", 16, MUTED)
    # bicubic dashed line
    bxx = bx + bw * (22.1048 - base_val) / (max_val - base_val)
    for yy in range(int((ry + 110) * S), int((ry + 350) * S), 14 * S):
        d.line([bxx * S, yy, bxx * S, yy + 7 * S], fill=(148, 163, 184), width=1 * S)
    text(d, (bxx + 6, ry + 350), "Bicubic", 14, MUTED)

    # ETA box inside right panel
    box(d, (rx + 24, ry + 380, rx + rw - 24, ry + rh - 22), fill=(248, 250, 252), outline=LINE)
    all_done = all(v["step"] >= 100000 for v in data.values())
    if all_done:
        text(d, (rx + 44, ry + 398), "状态", 16, MUTED)
        text(d, (rx + 44, ry + 424), "全部完成", 34, GREEN, True)
        text(d, (rx + 220, ry + 430), "训练已结束", 17, MUTED)
        text(d, (rx + 44, ry + 468), "B / D / H 均已完成 100k", 15, MUTED)
    else:
        text(d, (rx + 44, ry + 398), "预计完成", 16, MUTED)
        text(d, (rx + 44, ry + 424), f"{h_done:%H:%M}", 34, INK, True)
        text(d, (rx + 180, ry + 430), f"还有约 {int((h_done-now).total_seconds()//60)} 分钟", 17, MUTED)
        text(d, (rx + 44, ry + 468), f"H 剩余 {max(0,100000-data['H']['step'])//1000:.0f}k 步 · D 已完成", 15, MUTED)

    # bottom notes
    if all_done:
        status_line = "当前：B / D / H 均已完成 100k；总进度 100.0%。"
        note_line = "注：所有模型已完成 100k；每 5k 步做一次 219 张验证，曲线在验证点更新。"
    else:
        status_line = f"当前：B 100k 完成；D 100k 完成；H {data['H']['step']/1000:.1f}k/100k 训练中。总进度按 300k 步计算为 {overall*100:.1f}%。"
        note_line = "注：H 的速度与 ETA 为当前日志估算；每 5k 步做一次 219 张验证，验证时速度会短暂下降。"
    text(d, (60, 980), status_line, 18, INK)
    text(d, (60, 1014), note_line, 15, MUTED)
    text(d, (60, 1046),
         "数据源：runs100k/LSNet-{B,D,H}/metrics.jsonl 与 runs100k/LSNet-{B,D,H}.log；脚本 tools/make_100k_progress.py",
         14, MUTED)

    img = img.resize((W, H), Image.LANCZOS)
    img.save(OUT)
    print(OUT)
    print(f"overall={overall*100:.1f}% B={data['B']['step']} D={d_step} H={data['H']['step']} ETA={h_done:%H:%M}")


if __name__ == "__main__":
    main()
