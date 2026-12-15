#!/usr/bin/env python3
"""Run controlled synthetic static vs adaptive comparison."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from microscientist_core.adaptive.synthetic_benchmark import run_synthetic_comparison

OUT = ROOT / "experiments" / "adaptive_measurement" / "synthetic"


def main() -> int:
    result = run_synthetic_comparison(
        OUT,
        test_seeds=(101, 102, 103, 104, 105),
        budget_k=5,
        side=24,
    )
    agg = result["aggregate"]
    # Figure: mean coverage by method at K=5
    methods = [a["method"] for a in agg]
    means = [a["mean_coverage"] for a in agg]
    stds = [a["std_coverage"] for a in agg]
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(methods))
    ax.bar(x, means, yerr=stds, capsize=3, color="#2dd4bf")
    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=30, ha="right")
    ax.set_ylabel("Mean top-decile coverage (K=5)")
    ax.set_title("Synthetic benchmark — static vs adaptive (test seeds)")
    ax.axhline(0, color="#64748b", lw=0.5)
    fig.tight_layout()
    fig_dir = ROOT / "results" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "synthetic_coverage_K5.png", dpi=140)
    fig.savefig(fig_dir / "adaptive_synthetic_coverage_K5.png", dpi=140)
    plt.close(fig)

    # Cumulative coverage curves
    from collections import defaultdict
    import csv

    by = defaultdict(lambda: defaultdict(list))
    with (OUT / "synthetic_method_comparison.csv").open() as f:
        for r in csv.DictReader(f):
            if "shift" in r["method"]:
                continue
            by[r["method"]][int(r["K"])].append(float(r["coverage"]))
    fig, ax = plt.subplots(figsize=(7, 4))
    for m, ks in sorted(by.items()):
        xs = sorted(ks)
        ys = [float(np.mean(ks[k])) for k in xs]
        ax.plot(xs, ys, marker="o", label=m)
    ax.set_xlabel("Budget K")
    ax.set_ylabel("Mean coverage")
    ax.set_title("Synthetic cumulative coverage")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "synthetic_cumulative_coverage.png", dpi=140)
    fig.savefig(fig_dir / "adaptive_synthetic_cumulative.png", dpi=140)
    plt.close(fig)

    print(json.dumps({"aggregate": agg, "out": str(OUT)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
