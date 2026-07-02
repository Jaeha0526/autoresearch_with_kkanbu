"""
Generate V2 vs V3 density comparison plots.

Produces:
  - density_all_methods_v2_v3.png: Comparison of V2 (Round 3) vs V3 (Round 4) methods
  - density_v2_vs_v3_per_method.png: Side-by-side comparison per method type
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Base directories for V2 and V3 data
V2_BASE_DIR = Path("experiment_for_paper/round3/generalizability")
V3_BASE_DIR = Path("experiment_for_paper/round4-V3-env/generalizability")
OUT_DIR = V3_BASE_DIR / "comparison"


def load_metrics(method_dir, densities, has_baseline=False):
    """Load success/collision/timeout rates for each density."""
    results = {}
    for d in densities:
        d_str = f"intensity_{str(d).replace('.', '_')}"
        path = method_dir / "density" / d_str / "metrics.json"
        if path.exists():
            with open(path) as f:
                data = json.load(f)
            m = data.get("metrics", data)
            results[d] = {
                "success": m["success_rate"] * 100,
                "collision": m["collision_rate"] * 100,
                "timeout": m["timeout_rate"] * 100,
            }
    # Check for baseline (0.04)
    if has_baseline:
        for sub in ["baseline", "density/intensity_0_04"]:
            path = method_dir / sub / "metrics.json"
            if path.exists():
                with open(path) as f:
                    data = json.load(f)
                m = data.get("metrics", data)
                results[0.04] = {
                    "success": m["success_rate"] * 100,
                    "collision": m["collision_rate"] * 100,
                    "timeout": m["timeout_rate"] * 100,
                }
                break
    return results


DENSITIES = [0.01, 0.02, 0.04, 0.08, 0.16]

# Define V2 and V3 methods with consistent naming
V2_METHODS = {
    "PIL Control V2": {
        "dir": "pil_control", "color": "#4285F4", "marker": "s",
        "linestyle": "-", "has_baseline": True,
    },
    "PIL Trajectory V2": {
        "dir": "pil_trajectory", "color": "#34A853", "marker": "^",
        "linestyle": "-", "has_baseline": True,
    },
    "PIL Traj Attention V2": {
        "dir": "pil_trajectory_attention", "color": "#F4B400", "marker": "D",
        "linestyle": "-", "has_baseline": True,
    },
}

V3_METHODS = {
    "PIL Control V3": {
        "dir": "pil_control", "color": "#4285F4", "marker": "o",
        "linestyle": "--", "has_baseline": True,
    },
    "PIL Trajectory V3": {
        "dir": "pil_trajectory", "color": "#34A853", "marker": "v",
        "linestyle": "--", "has_baseline": True,
    },
    "PIL Traj Attention V3": {
        "dir": "pil_trajectory_attention", "color": "#F4B400", "marker": "P",
        "linestyle": "--", "has_baseline": True,
    },
    "PIL Traj Attn V3 MAF0+Hist3": {
        "dir": "pil_trajectory_attention_maf0_actionhist3", "color": "#F4B400",
        "marker": "*", "linestyle": ":", "has_baseline": False, "linewidth": 2.5,
    },
    "PIL Traj MLP V3 MAF0+Hist3": {
        "dir": "pil_trajectory_maf0_actionhist3", "color": "#34A853",
        "marker": "X", "linestyle": ":", "has_baseline": False, "linewidth": 2.5,
    },
}

# Load V2 data
v2_data = {}
for name, cfg in V2_METHODS.items():
    method_dir = V2_BASE_DIR / cfg["dir"]
    if method_dir.exists():
        data = load_metrics(method_dir, DENSITIES, cfg.get("has_baseline", False))
        if data:
            v2_data[name] = data

# Load V3 data  
v3_data = {}
for name, cfg in V3_METHODS.items():
    method_dir = V3_BASE_DIR / cfg["dir"]
    if method_dir.exists():
        data = load_metrics(method_dir, DENSITIES, cfg.get("has_baseline", False))
        if data:
            v3_data[name] = data

# Combine all data
all_data = {**v2_data, **v3_data}
all_methods = {**V2_METHODS, **V3_METHODS}

# ============================================================
# Plot 1: Full V2 vs V3 density comparison
# ============================================================
fig, ax = plt.subplots(1, 1, figsize=(14, 8))

x_densities = sorted(set(d for data in all_data.values() for d in data.keys()))

for name, data in all_data.items():
    cfg = all_methods[name]
    xs = sorted(data.keys())
    ys = [data[x]["success"] for x in xs]
    lw = cfg.get("linewidth", 2.0)
    ms = 10 if cfg["marker"] in ("*", "P", "X") else 8
    ax.plot(xs, ys, color=cfg["color"], marker=cfg["marker"], linestyle=cfg["linestyle"],
            linewidth=lw, markersize=ms, label=name, markeredgecolor="white", markeredgewidth=0.5)

# Training density line
ax.axvline(x=0.04, color="gray", linestyle=":", alpha=0.5, linewidth=1)
ax.text(0.042, 102, "training\ndensity", fontsize=8, color="gray", ha="left", va="bottom")

ax.set_xscale("log")
ax.set_xlabel("Obstacle Density (obstacles/m²)", fontsize=12)
ax.set_ylabel("Success Rate (%)", fontsize=12)
ax.set_title("V2 vs V3 Environment: Obstacle Density Generalization", fontsize=14, fontweight="bold")
ax.set_ylim(0, 105)
ax.set_xticks(x_densities)
ax.set_xticklabels([str(d) for d in x_densities])
ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
ax.legend(loc="lower left", fontsize=10, framealpha=0.9, ncol=2)
ax.grid(True, alpha=0.3)

plt.tight_layout()
fig.savefig(OUT_DIR / "density_all_methods_v2_v3.png", dpi=150, bbox_inches="tight")
print(f"Saved: {OUT_DIR / 'density_all_methods_v2_v3.png'}")
plt.close()

# ============================================================
# Plot 2: Per-method V2 vs V3 comparison
# ============================================================
# Create method pairs for direct comparison
method_pairs = [
    ("PIL Control V2", "PIL Control V3"),
    ("PIL Trajectory V2", "PIL Trajectory V3"), 
    ("PIL Traj Attention V2", "PIL Traj Attention V3"),
]

fig, axes = plt.subplots(1, 3, figsize=(18, 6))

for i, (v2_name, v3_name) in enumerate(method_pairs):
    ax = axes[i]
    
    # Plot V2 data
    if v2_name in all_data:
        v2_cfg = all_methods[v2_name]
        v2_xs = sorted(all_data[v2_name].keys())
        v2_ys = [all_data[v2_name][x]["success"] for x in v2_xs]
        ax.plot(v2_xs, v2_ys, color=v2_cfg["color"], marker=v2_cfg["marker"], 
                linestyle=v2_cfg["linestyle"], linewidth=2.0, markersize=8,
                label=v2_name, markeredgecolor="white", markeredgewidth=0.5)
    
    # Plot V3 data
    if v3_name in all_data:
        v3_cfg = all_methods[v3_name]
        v3_xs = sorted(all_data[v3_name].keys())
        v3_ys = [all_data[v3_name][x]["success"] for x in v3_xs]
        ax.plot(v3_xs, v3_ys, color=v3_cfg["color"], marker=v3_cfg["marker"],
                linestyle=v3_cfg["linestyle"], linewidth=2.0, markersize=8,
                label=v3_name, markeredgecolor="white", markeredgewidth=0.5)
    
    # Add best V3 variant if this is attention
    if "Attention" in v2_name:
        best_v3_name = "PIL Traj Attn V3 MAF0+Hist3"
        if best_v3_name in all_data:
            best_cfg = all_methods[best_v3_name]
            best_xs = sorted(all_data[best_v3_name].keys())
            best_ys = [all_data[best_v3_name][x]["success"] for x in best_xs]
            ax.plot(best_xs, best_ys, color=best_cfg["color"], marker=best_cfg["marker"],
                    linestyle=best_cfg["linestyle"], linewidth=2.5, markersize=10,
                    label="V3 MAF0+Hist3", markeredgecolor="white", markeredgewidth=0.5)
    
    # Formatting
    ax.axvline(x=0.04, color="gray", linestyle=":", alpha=0.5, linewidth=1)
    ax.set_xscale("log")
    ax.set_xlabel("Obstacle Density (obstacles/m²)", fontsize=11)
    ax.set_ylabel("Success Rate (%)", fontsize=11)
    ax.set_title(f"{v2_name.split(' V2')[0]}", fontsize=12, fontweight="bold")
    ax.set_ylim(0, 105)
    ax.set_xticks(DENSITIES)
    ax.set_xticklabels([str(d) for d in DENSITIES])
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.legend(loc="lower left", fontsize=9, framealpha=0.9)
    ax.grid(True, alpha=0.3)

fig.suptitle("V2 vs V3 Environment: Method-wise Comparison", fontsize=14, fontweight="bold")
plt.tight_layout()
fig.savefig(OUT_DIR / "density_v2_vs_v3_per_method.png", dpi=150, bbox_inches="tight")
print(f"Saved: {OUT_DIR / 'density_v2_vs_v3_per_method.png'}")
plt.close()

print("\nV2 vs V3 comparison plots generated successfully!")