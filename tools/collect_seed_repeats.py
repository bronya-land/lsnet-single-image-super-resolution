# -*- coding: utf-8 -*-
"""Collect the seed-0 and seed-1/2 100k runs and report mean +/- sample std."""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (0, 1, 2)
MODELS = ("B", "D", "H")
DATASETS = ("Set5", "Set14", "BSD100", "Urban100")
REQUIRED_STEP = 100000


def run_dir(model: str, seed: int) -> Path:
    if seed == 0:
        return ROOT / "runs100k" / f"LSNet-{model}"
    return ROOT / "runs100k" / "seeds" / f"seed{seed}" / f"LSNet-{model}"


def read_run(model: str, seed: int):
    path = run_dir(model, seed) / "metrics.jsonl"
    if not path.exists():
        return None
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    if not rows:
        return None
    rows.sort(key=lambda r: r.get("step", 0))
    final = rows[-1]
    best = max(rows, key=lambda r: r.get("metrics", {}).get("average", {}).get("psnr", -1.0))
    return {
        "status": "done" if final.get("step") == REQUIRED_STEP else "partial",
        "last_step": final.get("step"),
        "final": final["metrics"],
        "best_step": best.get("step"),
        "best": best["metrics"],
    }


def mean_std(values):
    values = [float(v) for v in values]
    if not values:
        return None
    mean = statistics.fmean(values)
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    return {"mean": mean, "std": std, "n": len(values)}


def fmt_ms(value, digits=4):
    return f"{value['mean']:.{digits}f}±{value['std']:.{digits}f}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", default="B,D,H",
                        help="comma-separated subset, e.g. B,D")
    parser.add_argument("--tag", default="seed_repeat",
                        help="output stem; default seed_repeat -> seed_repeat_summary.*")
    args = parser.parse_args()
    model_list = [m.strip().upper() for m in args.models.split(",") if m.strip()]
    if not model_list or any(m not in MODELS for m in model_list):
        raise SystemExit("models must be a subset of B,D,H")

    data = {m: {s: read_run(m, s) for s in SEEDS} for m in model_list}
    missing = [(m, s) for m in model_list for s in SEEDS if data[m][s] is None]
    incomplete = [(m, s) for m in model_list for s in SEEDS
                  if data[m][s] is not None and data[m][s]["status"] != "done"]
    if missing or incomplete:
        print("not complete yet:")
        for m, s in missing:
            print(f"  missing {m} seed {s}")
        for m, s in incomplete:
            print(f"  partial {m} seed {s}: step {data[m][s]['last_step']}")
        return

    out = ROOT / "runs100k" / "seeds"
    out.mkdir(parents=True, exist_ok=True)

    summary = {
        "seeds": list(SEEDS),
        "models_requested": model_list,
        "models": {},
        "differences": {},
        "std_note": "sample standard deviation (n-1) over seeds",
    }
    for m in model_list:
        runs = {str(s): data[m][s] for s in SEEDS if data[m][s] is not None}
        summary["models"][m] = {"runs": runs}
        if len(runs) == len(SEEDS):
            avg_psnr = [data[m][s]["final"]["average"]["psnr"] for s in SEEDS]
            avg_ssim = [data[m][s]["final"]["average"]["ssim"] for s in SEEDS]
            summary["models"][m]["average"] = {
                "psnr": mean_std(avg_psnr),
                "ssim": mean_std(avg_ssim),
            }
            summary["models"][m]["datasets"] = {
                ds: {
                    "psnr": mean_std([data[m][s]["final"][ds]["psnr"] for s in SEEDS]),
                    "ssim": mean_std([data[m][s]["final"][ds]["ssim"] for s in SEEDS]),
                }
                for ds in DATASETS
            }
            summary["models"][m]["seeds"] = {
                "psnr": avg_psnr,
                "ssim": avg_ssim,
            }

    for other in ("D", "H"):
        if other in model_list and "B" in model_list and all(
                data[m][s] is not None and data[m][s]["status"] == "done"
                for m in ("B", other) for s in SEEDS):
            diffs = {
                str(s): {
                    "psnr": data[other][s]["final"]["average"]["psnr"]
                    - data["B"][s]["final"]["average"]["psnr"],
                    "ssim": data[other][s]["final"]["average"]["ssim"]
                    - data["B"][s]["final"]["average"]["ssim"],
                }
                for s in SEEDS
            }
            summary["differences"][f"{other}-B"] = {
                "per_seed": diffs,
                "psnr": mean_std([diffs[str(s)]["psnr"] for s in SEEDS]),
                "ssim": mean_std([diffs[str(s)]["ssim"] for s in SEEDS]),
            }

    json_path = out / f"{args.tag}_summary.json"
    md_path = out / f"{args.tag}_summary.md"
    json_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = []
    lines.append("# 种子重复实验结果\n")
    lines.append("训练配置与 seed 0 的 100k 正式实验一致；seed 1、seed 2 为额外重复。")
    lines.append("表中数值为四个测试集上的最终平均 PSNR/SSIM；标准差为样本标准差（n−1）。\n")
    lines.append("## 各模型三次种子的平均指标\n")
    lines.append("| 模型 | seed 0 | seed 1 | seed 2 | 均值±标准差（PSNR / SSIM） |")
    lines.append("|---|---:|---:|---:|---|")
    for m in model_list:
        cells = []
        for s in SEEDS:
            r = data[m][s]
            if r is None or r["status"] != "done":
                cells.append("待完成")
            else:
                cells.append(
                    f"{r['final']['average']['psnr']:.4f} / {r['final']['average']['ssim']:.4f}")
        agg = summary["models"][m].get("average")
        if agg:
            mean_cell = f"{fmt_ms(agg['psnr'])} / {fmt_ms(agg['ssim'])}"
        else:
            mean_cell = "待完成"
        lines.append(f"| LSNet-{m} | " + " | ".join(cells) + f" | {mean_cell} |")

    lines.append("\n## 各测试集三次种子均值±标准差（PSNR / SSIM）\n")
    lines.append("| 模型 | Set5 | Set14 | BSD100 | Urban100 | 平均 |")
    lines.append("|---|---|---|---|---|---|")
    for m in model_list:
        agg = summary["models"][m].get("datasets")
        if not agg:
            lines.append(f"| LSNet-{m} | 待完成 | 待完成 | 待完成 | 待完成 | 待完成 |")
            continue
        cells = []
        for ds in DATASETS:
            cells.append(f"{fmt_ms(agg[ds]['psnr'])} / {fmt_ms(agg[ds]['ssim'])}")
        avg = summary["models"][m]["average"]
        cells.append(f"{fmt_ms(avg['psnr'])} / {fmt_ms(avg['ssim'])}")
        lines.append(f"| LSNet-{m} | " + " | ".join(cells) + " |")

    if summary["differences"]:
        lines.append("\n## 与 B 的逐种子差值\n")
        lines.append("| 对比 | PSNR 差值均值±标准差 | SSIM 差值均值±标准差 | 逐种子 PSNR 差值 |")
        lines.append("|---|---:|---:|---|")
        for name, d in summary["differences"].items():
            per = ", ".join(f"seed{s}: {d['per_seed'][str(s)]['psnr']:+.4f}" for s in SEEDS)
            lines.append(
                f"| {name} | {fmt_ms(d['psnr'])} | {fmt_ms(d['ssim'])} | {per} |")

    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", json_path)
    print("wrote", md_path)
    for m in model_list:
        a = summary["models"][m].get("average")
        if a:
            print(m, "PSNR", fmt_ms(a["psnr"]), "SSIM", fmt_ms(a["ssim"]))
    for name, d in summary["differences"].items():
        print(name, "PSNR diff", fmt_ms(d["psnr"]))


if __name__ == "__main__":
    main()
