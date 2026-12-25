"""Collect the latest metrics.jsonl from each run and print a Markdown table."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

MODELS = ("LSNet-B", "LSNet-D", "LSNet-H")
DATASETS = ("Set5", "Set14", "BSD100", "Urban100")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", default="runs")
    parser.add_argument("--out", default="runs/comparison.md")
    args = parser.parse_args()

    root = Path(args.runs)
    rows = []
    for model in MODELS:
        path = root / model / "metrics.jsonl"
        if not path.exists():
            continue
        lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines:
            continue
        last = json.loads(lines[-1])
        metrics = last["metrics"]
        avg = metrics.get("average", {})
        rows.append((model, last["step"], metrics, avg))

    if not rows:
        raise SystemExit("no metrics.jsonl found")

    header = ["model", "step", *DATASETS, "average", "SSIM"]
    print("| " + " | ".join(header) + " |")
    print("|" + "|".join(["---"] * len(header)) + "|")
    out_lines = ["| " + " | ".join(header) + " |",
                 "|" + "|".join(["---"] * len(header)) + "|"]
    for model, step, metrics, avg in rows:
        cells = [model, str(step)]
        for name in DATASETS:
            cells.append(f"{metrics.get(name, {}).get('psnr', float('nan')):.2f}")
        cells += [f"{avg.get('psnr', float('nan')):.4f}", f"{avg.get('ssim', float('nan')):.4f}"]
        line = "| " + " | ".join(cells) + " |"
        print(line)
        out_lines.append(line)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
