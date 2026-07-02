"""
Generate density comparison plots including MAF0 + action history variants.

Produces:
  - density_comparison.png: All methods (original + MAF0 actionhist3)
  - density_maf0_comparison.png: MAF0 variants only (original vs EMA vs actionhist3)
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

BASE_DIR = Path("experiment_for_paper/round4-V3-env/generalizability")
OUT_DIR = BASE_DIR / "comparison" / "density"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_metrics(method_dir, densities, has_baseline=False):
    """Load success/collision/timeout/fall rates for each density."""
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
                "fall": m["fall_rate"] * 100,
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
                    "fall": m["fall_rate"] * 100,
                }
                break
    return results


DENSITIES = [0.01, 0.02, 0.08, 0.16]

# Define all methods
METHODS = {
    # Original methods (solid lines)
    "PIL Control": {
        "dir": "pil_control", "color": "#4285F4", "marker": "s",
        "linestyle": "-", "has_baseline": True,
    },
    "PIL Trajectory": {
        "dir": "pil_trajectory", "color": "#34A853", "marker": "^",
        "linestyle": "-", "has_baseline": True,
    },
    "PIL Traj Attention": {
        "dir": "pil_trajectory_attention", "color": "#F4B400", "marker": "D",
        "linestyle": "-", "has_baseline": True,
    },
    "Pure RL": {
        "dir": "pure_rl", "color": "#EA4335", "marker": "o",
        "linestyle": "--", "has_baseline": True,
    },
    "Privileged RL": {
        "dir": "privileged_rl", "color": "#9C27B0", "marker": "v",
        "linestyle": "--", "has_baseline": True,
    },
    # MAF0 + ActionHist3 variants (dotted, thicker)
    "PIL Traj Attn MAF0+Hist3": {
        "dir": "pil_trajectory_attention_maf0_actionhist3", "color": "#F4B400",
        "marker": "*", "linestyle": ":", "has_baseline": False, "linewidth": 2.5,
    },
    "PIL Traj MLP MAF0+Hist3": {
        "dir": "pil_trajectory_maf0_actionhist3", "color": "#34A853",
        "marker": "P", "linestyle": ":", "has_baseline": False, "linewidth": 2.5,
    },
}

# Load data
all_data = {}
for name, cfg in METHODS.items():
    method_dir = BASE_DIR / cfg["dir"]
    if method_dir.exists():
        data = load_metrics(method_dir, DENSITIES, cfg.get("has_baseline", False))
        if data:
            all_data[name] = data

# ============================================================
# Plot 1: Full density comparison (all methods)
# ============================================================
fig, ax = plt.subplots(1, 1, figsize=(12, 7))

x_densities = sorted(set(d for data in all_data.values() for d in data.keys()))

for name, data in all_data.items():
    cfg = METHODS[name]
    xs = sorted(data.keys())
    ys = [data[x]["success"] for x in xs]
    lw = cfg.get("linewidth", 1.8)
    ms = 10 if cfg["marker"] in ("*", "P") else 8
    ax.plot(xs, ys, color=cfg["color"], marker=cfg["marker"], linestyle=cfg["linestyle"],
            linewidth=lw, markersize=ms, label=name, markeredgecolor="white", markeredgewidth=0.5)

# Training density line
ax.axvline(x=0.04, color="gray", linestyle=":", alpha=0.5, linewidth=1)
ax.text(0.042, 102, "training\ndensity", fontsize=8, color="gray", ha="left", va="bottom")

ax.set_xscale("log")
ax.set_xlabel("Obstacle Density (obstacles/m²)", fontsize=12)
ax.set_ylabel("Success Rate (%)", fontsize=12)
ax.set_title("Generalizability: Obstacle Density", fontsize=14, fontweight="bold")
ax.set_ylim(0, 105)
ax.set_xticks(x_densities)
ax.set_xticklabels([str(d) for d in x_densities])
ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
ax.legend(loc="lower left", fontsize=9, framealpha=0.9)
ax.grid(True, alpha=0.3)

plt.tight_layout()
fig.savefig(OUT_DIR / "density_comparison.png", dpi=150, bbox_inches="tight")
print(f"Saved: {OUT_DIR / 'density_comparison.png'}")
plt.close()

# ============================================================
# Plot 2: MAF0 comparison (original vs EMA vs actionhist3)
# ============================================================
MAF0_METHODS = {
    "PIL Traj MLP (original)": {
        "dir": "pil_trajectory", "color": "#4285F4", "marker": "s", "linestyle": "-",
    },
    "PIL Traj MLP (maf0)": {
        "dir": "pil_trajectory_maf0", "color": "#4285F4", "marker": "s", "linestyle": "--",
    },
    "PIL Traj MLP MAF0+Hist3": {
        "dir": "pil_trajectory_maf0_actionhist3", "color": "#4285F4", "marker": "P",
        "linestyle": ":", "linewidth": 2.5,
    },
    "PIL Traj Attn (original)": {
        "dir": "pil_trajectory_attention", "color": "#EA4335", "marker": "D", "linestyle": "-",
    },
    "PIL Traj Attn (maf0)": {
        "dir": "pil_trajectory_attention_maf0", "color": "#EA4335", "marker": "D", "linestyle": "--",
    },
    "PIL Traj Attn MAF0+EMA": {
        "dir": "pil_trajectory_attention_maf0_ema", "color": "#EA4335", "marker": "x",
        "linestyle": "-.", "linewidth": 1.5,
    },
    "PIL Traj Attn MAF0+Hist3": {
        "dir": "pil_trajectory_attention_maf0_actionhist3", "color": "#EA4335", "marker": "*",
        "linestyle": ":", "linewidth": 2.5,
    },
}

fig, axes = plt.subplots(1, 3, figsize=(18, 6))
metric_keys = ["success", "collision", "timeout"]
metric_labels = ["Success Rate (%)", "Collision Rate (%)", "Timeout Rate (%)"]

for ax, metric, ylabel in zip(axes, metric_keys, metric_labels):
    for name, cfg in MAF0_METHODS.items():
        method_dir = BASE_DIR / cfg["dir"]
        if not method_dir.exists():
            continue
        data = load_metrics(method_dir, DENSITIES)
        if not data:
            continue
        xs = sorted(data.keys())
        ys = [data[x][metric] for x in xs]
        lw = cfg.get("linewidth", 1.8)
        ms = 10 if cfg["marker"] in ("*", "P", "x") else 8
        ax.plot(xs, ys, color=cfg["color"], marker=cfg["marker"], linestyle=cfg["linestyle"],
                linewidth=lw, markersize=ms, label=name, markeredgecolor="white", markeredgewidth=0.5)

    ax.axvline(x=0.04, color="gray", linestyle=":", alpha=0.5, linewidth=1)
    ax.set_xscale("log")
    ax.set_xlabel("Obstacle Density (obstacles/m²)", fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_xticks(DENSITIES)
    ax.set_xticklabels([str(d) for d in DENSITIES])
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 105)

axes[0].set_title("Success Rate", fontsize=12, fontweight="bold")
axes[1].set_title("Collision Rate", fontsize=12, fontweight="bold")
axes[2].set_title("Timeout Rate", fontsize=12, fontweight="bold")

# Single legend below
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=9,
           bbox_to_anchor=(0.5, -0.02), framealpha=0.9)

fig.suptitle("MAF0 Variants: Original vs EMA vs Action History (K=3)",
             fontsize=14, fontweight="bold", y=1.02)
plt.tight_layout()
fig.savefig(OUT_DIR / "density_maf0_comparison.png", dpi=150, bbox_inches="tight")
print(f"Saved: {OUT_DIR / 'density_maf0_comparison.png'}")
plt.close()

# ============================================================
# Plot 3: Pure vs Privileged RL comparison
# ============================================================
RL_METHODS = {
    "Pure RL": {
        "dir": "pure_rl", "color": "#EA4335", "marker": "o",
        "linestyle": "-", "has_baseline": True,
    },
    "Privileged RL": {
        "dir": "privileged_rl", "color": "#9C27B0", "marker": "v", 
        "linestyle": "-", "has_baseline": True,
    },
}

# Load RL data
rl_data = {}
for name, cfg in RL_METHODS.items():
    method_dir = BASE_DIR / cfg["dir"]
    if method_dir.exists():
        data = load_metrics(method_dir, DENSITIES, cfg.get("has_baseline", False))
        if data:
            rl_data[name] = data

if rl_data:
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    axes = axes.flatten()
    
    metrics = ["success", "collision", "timeout", "fall"]
    titles = ["Success Rate (%)", "Collision Rate (%)", "Timeout Rate (%)", "Fall Rate (%)"]
    y_limits = [(0, 100), (0, 60), (0, 25), (0, 10)]
    legend_positions = ["lower left", "upper left", "upper left", "upper left"]
    
    for i, (metric, title, ylim, legend_pos) in enumerate(zip(metrics, titles, y_limits, legend_positions)):
        ax = axes[i]
        
        for name, data in rl_data.items():
            cfg = RL_METHODS[name]
            xs = sorted(data.keys())
            ys = [data[x][metric] for x in xs]
            ax.plot(xs, ys, color=cfg["color"], marker=cfg["marker"], linestyle=cfg["linestyle"],
                    linewidth=2.5, markersize=10, label=name, markeredgecolor="white", markeredgewidth=0.5)
        
        ax.axvline(x=0.04, color="gray", linestyle=":", alpha=0.5, linewidth=1)
        if i == 0:  # Only label training density on first plot
            ax.text(0.042, ylim[1]-5, "training\ndensity", fontsize=8, color="gray", ha="left", va="top")
        
        ax.set_xscale("log")
        ax.set_xlabel("Obstacle Density (obstacles/m²)", fontsize=11)
        ax.set_ylabel(title, fontsize=11)
        ax.set_title(f"{title.split(' (')[0]}: Pure vs Privileged RL", fontsize=12, fontweight="bold")
        ax.set_ylim(ylim)
        ax.set_xticks(DENSITIES)
        ax.set_xticklabels([str(d) for d in DENSITIES])
        ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
        ax.legend(loc=legend_pos, fontsize=10, framealpha=0.9)
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    fig.suptitle("Pure vs Privileged RL: Obstacle Density Generalization", fontsize=14, fontweight="bold", y=1.02)
    fig.savefig(OUT_DIR / "density_pure_vs_privileged_rl.png", dpi=150, bbox_inches="tight")
    print(f"Saved: {OUT_DIR / 'density_pure_vs_privileged_rl.png'}")
    plt.close()

# ============================================================
# Plot 4: V2 vs V3 Density Comparison
# ============================================================
V2_BASE_DIR = Path("experiment_for_paper/round3/generalizability")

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

V3_METHODS_COMPARISON = {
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
for name, cfg in V3_METHODS_COMPARISON.items():
    method_dir = BASE_DIR / cfg["dir"]
    if method_dir.exists():
        data = load_metrics(method_dir, DENSITIES, cfg.get("has_baseline", False))
        if data:
            v3_data[name] = data

# Combine all data
all_v2v3_data = {**v2_data, **v3_data}
all_v2v3_methods = {**V2_METHODS, **V3_METHODS_COMPARISON}

if all_v2v3_data:
    fig, ax = plt.subplots(1, 1, figsize=(14, 8))

    x_densities_all = sorted(set(d for data in all_v2v3_data.values() for d in data.keys()))

    for name, data in all_v2v3_data.items():
        cfg = all_v2v3_methods[name]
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
    ax.set_xticks(x_densities_all)
    ax.set_xticklabels([str(d) for d in x_densities_all])
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.legend(loc="lower left", fontsize=10, framealpha=0.9, ncol=2)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "density_all_methods_v2_v3.png", dpi=150, bbox_inches="tight")
    print(f"Saved: {OUT_DIR / 'density_all_methods_v2_v3.png'}")
    plt.close()

print("\nDone! All density comparison plots saved to:", OUT_DIR)
