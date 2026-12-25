"""Collect 100k-run metrics without touching the report."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs100k"


def main() -> None:
    summary = {}
    for name in ("B", "D", "H"):
        path = RUNS / f"LSNet-{name}" / "metrics.jsonl"
        if not path.exists():
            summary[name] = {"status": "missing"}
            continue
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if not rows:
            summary[name] = {"status": "empty"}
            continue
        final = rows[-1]
        best = max(rows, key=lambda r: r["metrics"]["average"]["psnr"])
        summary[name] = {
            "status": "done" if final["step"] >= 100000 else "running",
            "last_step": final["step"],
            "final": final["metrics"],
            "best_step": best["step"],
            "best": best["metrics"],
        }
    out = RUNS / "summary_100k.json"
    out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(out)
    for name, item in summary.items():
        if item.get("status") == "missing":
            print(name, "missing")
            continue
        print(name, "step", item["last_step"], "final avg", item["final"]["average"]["psnr"],
              "best", item["best"]["average"]["psnr"], "at", item["best_step"])


if __name__ == "__main__":
    main()
