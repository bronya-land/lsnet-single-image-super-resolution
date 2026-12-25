# -*- coding: utf-8 -*-
"""Generate detailed architecture diagrams for LSNet-B / D / H."""
import math
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
FONT_PATH = r"C:\Windows\Fonts\simhei.ttf"

C_IN = ((232, 242, 255), (70, 120, 200))
C_BODY = ((255, 244, 228), (210, 140, 40))
C_HEAD = ((232, 248, 238), (50, 150, 90))
C_OUT = ((246, 238, 252), (130, 90, 170))
C_SKIP = ((244, 244, 246), (130, 130, 140))
C_ACC = ((253, 236, 236), (190, 80, 80))
TEXT = (30, 30, 30)
DIM = (90, 90, 100)
LINE = (90, 90, 100)


def font(size):
    return ImageFont.truetype(FONT_PATH, size)


def center_text(d, box, text, f, fill=TEXT, spacing=6, align="center"):
    x0, y0, x1, y1 = box
    bb = d.multiline_textbbox((0, 0), text, font=f, spacing=spacing, align=align)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    d.multiline_text(((x0 + x1 - tw) / 2, (y0 + y1 - th) / 2), text,
                     font=f, fill=fill, spacing=spacing, align=align)


def box(d, xy, text, colors=C_BODY, f=None, width=3, radius=16, fill=None, outline=None, text_fill=TEXT):
    if f is None:
        f = font(28)
    fill = fill or colors[0]
    outline = outline or colors[1]
    d.rounded_rectangle(xy, radius=radius, fill=fill, outline=outline, width=width)
    center_text(d, xy, text, f, fill=text_fill)


def arrow(d, p1, p2, color=LINE, width=4, head=14, dashed=False):
    x1, y1 = p1
    x2, y2 = p2
    if dashed:
        dash_line(d, p1, p2, color, width, dash=12, gap=9)
    else:
        d.line([p1, p2], fill=color, width=width)
    ang = math.atan2(y2 - y1, x2 - x1)
    for a in (ang + 2.65, ang - 2.65):
        d.line([p2, (x2 + head * math.cos(a), y2 + head * math.sin(a))], fill=color, width=width)


def dash_line(d, p1, p2, color=LINE, width=4, dash=12, gap=9):
    x1, y1 = p1
    x2, y2 = p2
    dx, dy = x2 - x1, y2 - y1
    length = math.hypot(dx, dy)
    if length == 0:
        return
    ux, uy = dx / length, dy / length
    pos = 0.0
    while pos < length:
        end = min(pos + dash, length)
        d.line([(x1 + ux * pos, y1 + uy * pos), (x1 + ux * end, y1 + uy * end)],
               fill=color, width=width)
        pos += dash + gap


def path_arrow(d, pts, color=LINE, width=4, head=14, dashed=False):
    for i in range(len(pts) - 2):
        if dashed:
            dash_line(d, pts[i], pts[i + 1], color, width)
        else:
            d.line([pts[i], pts[i + 1]], fill=color, width=width)
    arrow(d, pts[-2], pts[-1], color, width, head, dashed)


def plus_node(d, cx, cy, r=38, colors=C_SKIP):
    d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=colors[0], outline=colors[1], width=4)
    d.line([(cx - r * 0.45, cy), (cx + r * 0.45, cy)], fill=colors[1], width=5)
    d.line([(cx, cy - r * 0.45), (cx, cy + r * 0.45)], fill=colors[1], width=5)


def header(d, title, subtitle, meta):
    d.text((70, 42), title, font=font(48), fill=(15, 15, 15))
    d.text((70, 108), subtitle, font=font(27), fill=DIM)
    bb = d.textbbox((0, 0), meta, font=font(28))
    d.text((2320 - (bb[2] - bb[0]), 54), meta, font=font(28), fill=(120, 60, 40))
    d.line([(70, 158), (2320, 158)], fill=(190, 190, 200), width=2)


def main_row(d, model, body_text, head_text, y0=215, h=185):
    """Draw input -> shallow -> body -> head -> pixel shuffle -> add -> output."""
    x = [55, 285, 645, 965, 1385, 1640, 1715, 1800]
    w = [180, 300, 250, 350, 220, 0, 0, 250]
    # boxes
    box(d, (x[0], y0, x[0] + w[0], y0 + h), "输入 LR Y\n1×H×W", C_IN, font(28))
    box(d, (x[1], y0, x[1] + w[1], y0 + h), "Shallow\n3×3, 1→64\n+ ReLU", C_BODY, font(27))
    box(d, (x[2], y0, x[2] + w[2], y0 + h), body_text, C_BODY, font(25))
    box(d, (x[3], y0, x[3] + w[3], y0 + h), head_text, C_HEAD, font(23))
    box(d, (x[4], y0, x[4] + w[4], y0 + h), "PixelShuffle\n×4\n1×4H×4W", C_HEAD, font(25))
    plus_node(d, x[6], y0 + h // 2, 42)
    box(d, (x[7], y0, x[7] + w[7], y0 + h), "输出 HR Y\n1×4H×4W", C_OUT, font(27))
    # main arrows
    for a, b in [(x[0] + w[0], x[1]), (x[1] + w[1], x[2]), (x[2] + w[2], x[3]),
                 (x[3] + w[3], x[4])]:
        arrow(d, (a, y0 + h // 2), (b, y0 + h // 2))
    arrow(d, (x[4] + w[4], y0 + h // 2), (x[6] - 43, y0 + h // 2))
    arrow(d, (x[6] + 43, y0 + h // 2), (x[7], y0 + h // 2))
    # bicubic skip
    path_arrow(d, [(x[0] + w[0] // 2, y0 + h), (x[0] + w[0] // 2, y0 + h + 115),
                   (x[6], y0 + h + 115), (x[6], y0 + h // 2 + 43)],
               color=(120, 120, 130), dashed=True)
    d.text((620, y0 + h + 80), "双三次上采样 ×4（全局残差底图）", font=font(25), fill=(100, 100, 110))


def main_row_h(d, y0=215, h=185):
    """H has an explicit concat + 1x1 aggregate stage before the head."""
    x = [55, 285, 645, 935, 1145, 1410, 1700, 1955, 2005]
    w = [180, 300, 250, 170, 225, 250, 200, 0, 250]
    box(d, (x[0], y0, x[0] + w[0], y0 + h), "输入 LR Y\n1×H×W", C_IN, font(28))
    box(d, (x[1], y0, x[1] + w[1], y0 + h), "Shallow\n3×3, 1→64\n+ ReLU", C_BODY, font(27))
    box(d, (x[2], y0, x[2] + w[2], y0 + h), "HRFB × 4\n三分支融合\n块见下", C_BODY, font(25))
    box(d, (x[3], y0, x[3] + w[3], y0 + h), "Concat\n4×64\n= 256", C_ACC, font(23))
    box(d, (x[4], y0, x[4] + w[4], y0 + h), "1×1\n256→64\n+ ReLU", C_BODY, font(24))
    box(d, (x[5], y0, x[5] + w[5], y0 + h), "上采样头\n（无 fusion）\n3×3 64→32\n+ ReLU\n3×3 32→16", C_HEAD, font(21))
    box(d, (x[6], y0, x[6] + w[6], y0 + h), "PixelShuffle\n×4\n1×4H×4W", C_HEAD, font(24))
    plus_node(d, x[7], y0 + h // 2, 42)
    box(d, (x[8], y0, x[8] + w[8], y0 + h), "输出 HR Y\n1×4H×4W", C_OUT, font(27))
    for a, b in [(x[0] + w[0], x[1]), (x[1] + w[1], x[2]), (x[2] + w[2], x[3]),
                 (x[3] + w[3], x[4]), (x[4] + w[4], x[5]), (x[5] + w[5], x[6])]:
        arrow(d, (a, y0 + h // 2), (b, y0 + h // 2))
    arrow(d, (x[6] + w[6], y0 + h // 2), (x[7] - 43, y0 + h // 2))
    arrow(d, (x[7] + 43, y0 + h // 2), (x[8], y0 + h // 2))
    path_arrow(d, [(x[0] + w[0] // 2, y0 + h), (x[0] + w[0] // 2, y0 + h + 105),
                   (x[7], y0 + h + 105), (x[7], y0 + h // 2 + 43)],
               color=(120, 120, 130), dashed=True)
    d.text((620, y0 + h + 70), "双三次上采样 ×4（全局残差底图）", font=font(25), fill=(100, 100, 110))
    d.text((690, y0 + h + 8), "4 个块输出分别保留", font=font(20), fill=DIM)


def detail_frame(d, title, y0=560, y1=1430):
    d.rounded_rectangle((55, y0, 2340, y1), radius=20, fill=(250, 250, 253),
                        outline=(200, 200, 210), width=2)
    d.text((90, y0 + 24), title, font=font(33), fill=(35, 35, 45))


def footer(d, text, y=1405):
    d.line([(70, y - 16), (2330, y - 16)], fill=(220, 220, 228), width=2)
    d.text((70, y), text, font=font(24), fill=DIM)


def make_b():
    W, H = 2400, 1360
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    header(d, "LSNet-B：标准残差基线",
           "C=64，r=4，Y 通道，无 BatchNorm；输入 1×H×W，输出 1×4H×4W",
           "282,224 参数｜1,153.7M MACs")
    main_row(d, "B", "RB × 3\n64→64\n残差块见下", "上采样头\n3×3 64→64 + ReLU\n3×3 64→32 + ReLU\n3×3 32→16")
    detail_frame(d, "RB 残差块（Body 展开，重复 3 次；每块 73,856 参数）", 560, 1240)
    y0, y1 = 735, 930
    box(d, (100, y0, 255, y1), "x\n64×H×W", C_IN, font(28))
    box(d, (330, y0, 710, y1), "Conv 3×3\n64→64\n+ ReLU", C_BODY, font(29))
    box(d, (790, y0, 1170, y1), "Conv 3×3\n64→64", C_BODY, font(29))
    plus_node(d, 1295, (y0 + y1) // 2, 42)
    box(d, (1395, y0, 1700, y1), "RB 输出\n64×H×W", C_OUT, font(29))
    arrow(d, (255, (y0 + y1) // 2), (330, (y0 + y1) // 2))
    arrow(d, (710, (y0 + y1) // 2), (790, (y0 + y1) // 2))
    arrow(d, (1170, (y0 + y1) // 2), (1253, (y0 + y1) // 2))
    arrow(d, (1337, (y0 + y1) // 2), (1395, (y0 + y1) // 2))
    # identity skip, above the flow
    path_arrow(d, [(180, y0), (180, 690), (1295, 690), (1295, (y0 + y1) // 2 - 42)],
               color=(120, 120, 130), dashed=True)
    d.text((560, 650), "identity（恒等短路）", font=font(26), fill=(100, 100, 110))
    # formula / explanation at right
    d.text((1745, 735), "out = x + Conv(ReLU(Conv(x)))", font=font(27), fill=(45, 45, 55))
    d.multiline_text((1745, 795),
                     "残差相加后不接 ReLU，\n保持恒等路径语义；\n卷积 bias=True，same padding，\nReLU 只作用于卷积之后。",
                     font=font(24), fill=DIM, spacing=10)
    footer(d, "整体：LR → Shallow → RB×3 → 上采样头 → PixelShuffle ×4 → + Bicubic → HR；Shallow 640 + RB×3 221,568 + Head 60,016 = 282,224", y=1305)
    img.save(OUT / "fig_lsnet_b.png")


def stage_card(d, x0, x1, title, cin, emit_label, keep_label):
    """D detail: one PDB stage card.  Output boxes are drawn by make_d."""
    d.rounded_rectangle((x0, 650, x1, 1320), radius=16, fill=(255, 255, 255),
                        outline=(210, 210, 220), width=2)
    d.text((x0 + 22, 668), title, font=font(27), fill=(50, 50, 60))
    # split box
    box(d, (x0 + 25, 730, x1 - 25, 825), f"Split\nemit {emit_label} | keep {keep_label}", C_BODY, font(25))
    # emit path
    box(d, (x0 + 20, 875, x0 + 280, 990), f"Conv 3×3\n{emit_label}→{emit_label}\n+ ReLU", C_BODY, font(24))
    # keep path
    box(d, (x0 + 20, 1090, x0 + 280, 1205), f"Conv 3×3\n{keep_label}→{keep_label}\n+ ReLU", C_BODY, font(24))
    # emit arrow
    arrow(d, (x0 + 150, 825), (x0 + 150, 875))
    # keep arrow: route around the left of the emit branch
    path_arrow(d, [(x0 + 25, 778), (x0 + 8, 778), (x0 + 8, 1040),
                   (x0 + 140, 1040), (x0 + 140, 1090)],
               color=(160, 110, 40), width=3)
    d.text((x0 + 115, 1230), "keep", font=font(20), fill=(100, 100, 110))


def make_d():
    W, H = 2400, 1800
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    header(d, "LSNet-D：渐进半蒸馏网络",
           "C=64，r=4，Y 通道，无 BatchNorm；PDB 采用 32/32 → 16/16 → 8/8 逐级减半",
           "260,120 参数｜1,048.3M MACs")
    main_row(d, "D", "PDB × 3\n渐进半蒸馏\n块见下", "上采样头\n3×3 64→64 + ReLU\n3×3 64→32 + ReLU\n3×3 32→16")
    detail_frame(d, "PDB 渐进半蒸馏块（Body 展开，重复 3 次；每块 66,488 参数）", 560, 1650)
    # input x and h at left
    box(d, (95, 700, 250, 810), "x\n64×H×W", C_IN, font(27))
    box(d, (95, 875, 250, 1010), "h\n3×3 64→64\n+ ReLU", C_BODY, font(24))
    arrow(d, (172, 810), (172, 875))
    path_arrow(d, [(250, 942), (300, 942), (300, 778), (345, 778)],
               color=(160, 110, 40), width=3)
    # stage cards
    stage_card(d, 320, 880, "Stage 1（32/32）", 32, "32", "32")
    stage_card(d, 920, 1480, "Stage 2（16/16）", 16, "16", "16")
    stage_card(d, 1520, 2080, "Stage 3（8/8）", 8, "8", "8")
    # output boxes
    outs = [(630, 875, 860, 990), (1230, 875, 1460, 990), (1830, 875, 2060, 990), (1830, 1090, 2060, 1205)]
    for xy, text in zip(outs, ["out0\n32", "out1\n16", "out2\n8", "out3\n8"]):
        box(d, xy, text, C_OUT, font(25))
    # emit conv -> its output box
    for x0, out in [(320, outs[0]), (920, outs[1]), (1520, outs[2])]:
        arrow(d, (x0 + 280, 932), (out[0], 932))
    # keep output of stages 1/2 -> next split, stage 3 -> out3
    path_arrow(d, [(600, 1148), (620, 1148), (620, 850), (925, 850),
                   (925, 778), (945, 778)], color=(160, 110, 40), width=3)
    path_arrow(d, [(1200, 1148), (1220, 1148), (1220, 850), (1525, 850),
                   (1525, 778), (1545, 778)], color=(160, 110, 40), width=3)
    arrow(d, (1800, 1148), (1830, 1148), color=(160, 110, 40), width=3)
    # concat and tail
    box(d, (590, 1370, 1010, 1485), "Concat\n[out0,out1,out2,out3]\n32+16+8+8=64", C_ACC, font(24))
    box(d, (1070, 1370, 1310, 1485), "1×1\n64→64", C_BODY, font(26))
    box(d, (1370, 1370, 1610, 1485), "SE\nr=8", C_BODY, font(26))
    plus_node(d, 1685, 1427, 35)
    box(d, (1745, 1370, 2010, 1485), "PDB 输出\n64×H×W", C_OUT, font(24))
    arrow(d, (1010, 1427), (1070, 1427))
    arrow(d, (1310, 1427), (1370, 1427))
    arrow(d, (1610, 1427), (1650, 1427))
    arrow(d, (1720, 1427), (1745, 1427))
    # collect out boxes to concat; out2 routes left of out3 to avoid crossing it
    for i, xy in enumerate(outs):
        cx = (xy[0] + xy[2]) // 2
        if i == 2:
            path_arrow(d, [(cx, xy[3]), (1810, xy[3]), (1810, 1355),
                           (800, 1355), (800, 1370)],
                       color=(120, 120, 130), width=3)
        else:
            path_arrow(d, [(cx, xy[3]), (cx, 1355), (800, 1355), (800, 1370)],
                       color=(120, 120, 130), width=3)
    # residual x to final add
    path_arrow(d, [(172, 1010), (172, 1585), (1685, 1585), (1685, 1462)],
               color=(120, 120, 130), dashed=True)
    d.text((500, 1600), "x（恒等残差）", font=font(24), fill=(100, 100, 110))
    footer(d, "PDB 末尾：Concat(64) → 1×1 64→64 → SE(r=8) → + x；SE 参数 1,096；总参数 260,120", y=1700)
    img.save(OUT / "fig_lsnet_d.png")


def make_h():
    W, H = 2400, 1600
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    header(d, "LSNet-H：混合重参数融合网络",
           "C=64，r=4，Y 通道，无 BatchNorm；4 个 HRFB 输出拼接后聚合，再做轻量上采样",
           "304,368 参数（融合后 287,728）")
    main_row_h(d)
    detail_frame(d, "HRFB 混合重参数融合块（Body 展开，重复 4 次；每块 66,048 参数）", 560, 1450)
    # input x
    box(d, (95, 720, 250, 900), "x\n64×H×W", C_IN, font(28))
    # branch A
    d.text((270, 635), "Branch A：瓶颈蒸馏", font=font(24), fill=(45, 45, 55))
    box(d, (270, 670, 485, 790), "1×1\n64→32\n+ ReLU", C_BODY, font(23))
    box(d, (525, 670, 740, 790), "3×3\n32→32\n+ ReLU", C_BODY, font(23))
    box(d, (780, 670, 995, 790), "1×1\n32→64", C_BODY, font(24))
    arrow(d, (485, 730), (525, 730))
    arrow(d, (740, 730), (780, 730))
    # branch B (parallel, summarized)
    d.text((270, 850), "Branch B：可重参数化（并联）", font=font(24), fill=(45, 45, 55))
    box(d, (270, 890, 995, 1020), "3×3 64→64  +  1×1 64→64  +  identity", C_BODY, font(25))
    # branch C
    d.text((270, 1080), "Branch C：大核深度可分离", font=font(24), fill=(45, 45, 55))
    box(d, (270, 1110, 525, 1235), "DW 7×7\n64→64", C_BODY, font(25))
    box(d, (565, 1110, 815, 1235), "1×1\n64→64\n+ ReLU", C_BODY, font(24))
    arrow(d, (525, 1172), (565, 1172))
    # branch buses from x
    arrow(d, (250, 810), (250, 730))
    arrow(d, (250, 730), (270, 730))
    arrow(d, (250, 900), (270, 950))
    arrow(d, (250, 810), (250, 1172))
    arrow(d, (250, 1172), (270, 1172))
    # branch outputs to sum
    plus_node(d, 1100, 950, 38)
    arrow(d, (995, 730), (1100, 730))
    arrow(d, (1100, 730), (1100, 912))
    arrow(d, (995, 950), (1062, 950))
    arrow(d, (815, 1172), (1000, 1172))
    arrow(d, (1000, 1172), (1100, 1172))
    arrow(d, (1100, 1172), (1100, 988))
    # fuse, scale, add, out
    box(d, (1175, 890, 1450, 1010), "1×1\n64→64", C_BODY, font(25))
    box(d, (1505, 890, 1650, 1010), "× 0.2", C_ACC, font(27))
    plus_node(d, 1720, 950, 38)
    box(d, (1780, 890, 2040, 1010), "HRFB 输出\n64×H×W", C_OUT, font(24))
    arrow(d, (1138, 950), (1175, 950))
    arrow(d, (1450, 950), (1505, 950))
    arrow(d, (1650, 950), (1682, 950))
    arrow(d, (1758, 950), (1780, 950))
    # residual x path
    path_arrow(d, [(172, 900), (172, 1360), (1720, 1360), (1720, 988)],
               color=(120, 120, 130), dashed=True)
    d.text((600, 1375), "x（恒等残差，经 0.2 缩放后相加）", font=font(24), fill=(100, 100, 110))
    # notes
    d.multiline_text((1175, 1080),
                     "推理融合：Branch B 的 1×1 与 identity 并入 3×3；\n"
                     "1×1 核加到 3×3 中心，并加单位矩阵；偏置相加；b1→Identity。\n"
                     "融合后参数 287,728，MACs 约 1,171.5M，PSNR/SSIM 不变。",
                     font=font(23), fill=(90, 90, 100), spacing=9)
    footer(d, "整体：LR → Shallow → HRFB×4 → Concat(256) → 1×1 256→64 + ReLU → 轻量头（无 fusion）→ PixelShuffle → + Bicubic → HR", y=1510)
    img.save(OUT / "fig_lsnet_h.png")


if __name__ == "__main__":
    make_b()
    make_d()
    make_h()
    print("written:", OUT)
