"""
Plot success rate vs obstacle density for all five round5 PIL Control variants.

Reads each variant's per-density metrics.json files and produces a single PNG
saved next to this script.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt

ROUND5 = Path(__file__).resolve().parent
GEN = ROUND5 / "generalizability"

DENSITIES = [0.01, 0.02, 0.04, 0.08, 0.16]
DENSITY_DIRS = ["intensity_0_01", "intensity_0_02", "intensity_0_04",
                "intensity_0_08", "intensity_0_16"]

# (label, results_dir, color, marker, linestyle)
VARIANTS = [
    ("① Plain MLP",            "pil_control",                          "#1f77b4", "o", "-"),
    ("③ MLP + MAF0",           "pil_control_maf0",                     "#2ca02c", "s", "-"),
    ("② MLP + Hist3",          "pil_control_actionhist3",              "#ff7f0e", "^", "-"),
    ("④ MLP + MAF0 + Hist3",   "pil_control_maf0_actionhist3",         "#d62728", "D", "-"),
    ("Attn + MAF0 + Hist3",    "pil_control_attention_maf0_actionhist3", "#9467bd", "*", "-"),
]


def load_success_rates(variant_dir: str) -> list[float]:
    rates = []
    for d in DENSITY_DIRS:
        with open(GEN / variant_dir / "density" / d / "metrics.json") as f:
            rates.append(json.load(f)["metrics"]["success_rate"] * 100)
    return rates


def main():
    fig, ax = plt.subplots(figsize=(8, 5.5))

    for label, variant_dir, color, marker, ls in VARIANTS:
        rates = load_success_rates(variant_dir)
        ax.plot(DENSITIES, rates,
                color=color, marker=marker, linestyle=ls,
                linewidth=2, markersize=9, label=label)

    ax.set_xscale("log")
    ax.set_xticks(DENSITIES)
    ax.set_xticklabels([str(d) for d in DENSITIES])
    ax.set_xlabel("Obstacle density (trees/m²)")
    ax.set_ylabel("Success rate (%)")
    ax.set_title("Round5 PIL Control: success rate vs obstacle density")
    ax.set_ylim(0, 105)
    ax.set_yticks(range(0, 101, 10))
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc="lower left", framealpha=0.95)

    fig.tight_layout()
    out = ROUND5 / "pil_control_density_comparison.png"
    fig.savefig(out, dpi=160)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
