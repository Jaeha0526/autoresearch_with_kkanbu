"""
Generate room size comparison plots for all algorithms in round4-V3-env.

Produces:
  - room_size_comparison.png: All methods across different room sizes
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

BASE_DIR = Path("experiment_for_paper/round4-V3-env/generalizability")
OUT_DIR = BASE_DIR / "comparison" / "room_size"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_metrics_room_size(method_dir, room_sizes, has_baseline=False):
    """Load success/collision/timeout/fall rates for each room size."""
    results = {}
    for size in room_sizes:
        size_str = f"room_{size}x{size}"
        path = method_dir / "room_size" / size_str / "metrics.json"
        if path.exists():
            with open(path) as f:
                data = json.load(f)
            m = data.get("metrics", data)
            results[size] = {
                "success": m["success_rate"] * 100,
                "collision": m["collision_rate"] * 100,
                "timeout": m["timeout_rate"] * 100,
                "fall": m["fall_rate"] * 100,
            }
    # Check for baseline (30x30 is training size)
    if has_baseline:
        for sub in ["baseline", "baseline_default_obstacles", "room_size/room_30x30"]:
            path = method_dir / sub / "metrics.json"
            if path.exists():
                with open(path) as f:
                    data = json.load(f)
                m = data.get("metrics", data)
                results[30] = {
                    "success": m["success_rate"] * 100,
                    "collision": m["collision_rate"] * 100,
                    "timeout": m["timeout_rate"] * 100,
                    "fall": m["fall_rate"] * 100,
                }
                break
    return results


ROOM_SIZES = [10, 20, 40, 50]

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
        data = load_metrics_room_size(method_dir, ROOM_SIZES, cfg.get("has_baseline", False))
        if data:
            all_data[name] = data

# ============================================================
# Plot: Room size comparison (all methods)
# ============================================================
fig, ax = plt.subplots(1, 1, figsize=(12, 7))

x_room_sizes = sorted(set(d for data in all_data.values() for d in data.keys()))

for name, data in all_data.items():
    cfg = METHODS[name]
    xs = sorted(data.keys())
    ys = [data[x]["success"] for x in xs]
    lw = cfg.get("linewidth", 1.8)
    ms = 10 if cfg["marker"] in ("*", "P") else 8
    ax.plot(xs, ys, color=cfg["color"], marker=cfg["marker"], linestyle=cfg["linestyle"],
            linewidth=lw, markersize=ms, label=name, markeredgecolor="white", markeredgewidth=0.5)

# Training room size line
ax.axvline(x=30, color="gray", linestyle=":", alpha=0.5, linewidth=1)
ax.text(31, 102, "training\nroom size\n(30x30)", fontsize=8, color="gray", ha="left", va="bottom")

ax.set_xlabel("Room Size (meters)", fontsize=12)
ax.set_ylabel("Success Rate (%)", fontsize=12)
ax.set_title("Generalizability: Room Size", fontsize=14, fontweight="bold")
ax.set_ylim(0, 105)
ax.set_xticks(x_room_sizes)
ax.set_xticklabels([f"{size}x{size}" for size in x_room_sizes])
ax.legend(loc="lower left", fontsize=9, framealpha=0.9)
ax.grid(True, alpha=0.3)

plt.tight_layout()
fig.savefig(OUT_DIR / "room_size_comparison.png", dpi=150, bbox_inches="tight")
print(f"Saved: {OUT_DIR / 'room_size_comparison.png'}")
plt.close()

# ============================================================
# Plot 2: Pure vs Privileged RL comparison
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
        data = load_metrics_room_size(method_dir, ROOM_SIZES, cfg.get("has_baseline", False))
        if data:
            rl_data[name] = data

if rl_data:
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    axes = axes.flatten()
    
    metrics = ["success", "collision", "timeout", "fall"]
    titles = ["Success Rate (%)", "Collision Rate (%)", "Timeout Rate (%)", "Fall Rate (%)"]
    y_limits = [(0, 100), (0, 30), (0, 15), (0, 10)]
    legend_positions = ["lower left", "upper left", "upper left", "upper left"]
    
    x_room_sizes_rl = sorted(set(d for data in rl_data.values() for d in data.keys()))
    
    for i, (metric, title, ylim, legend_pos) in enumerate(zip(metrics, titles, y_limits, legend_positions)):
        ax = axes[i]
        
        for name, data in rl_data.items():
            cfg = RL_METHODS[name]
            xs = sorted(data.keys())
            ys = [data[x][metric] for x in xs]
            ax.plot(xs, ys, color=cfg["color"], marker=cfg["marker"], linestyle=cfg["linestyle"],
                    linewidth=2.5, markersize=10, label=name, markeredgecolor="white", markeredgewidth=0.5)

        # Training room size line
        ax.axvline(x=30, color="gray", linestyle=":", alpha=0.5, linewidth=1)
        if i == 0:  # Only label training room size on first plot
            ax.text(31, ylim[1]-5, "training\nroom size\n(30x30)", fontsize=8, color="gray", ha="left", va="top")

        ax.set_xlabel("Room Size (meters)", fontsize=11)
        ax.set_ylabel(title, fontsize=11)
        ax.set_title(f"{title.split(' (')[0]}: Pure vs Privileged RL", fontsize=12, fontweight="bold")
        ax.set_ylim(ylim)
        ax.set_xticks(x_room_sizes_rl)
        ax.set_xticklabels([f"{size}x{size}" for size in x_room_sizes_rl])
        ax.legend(loc=legend_pos, fontsize=10, framealpha=0.9)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.suptitle("Pure vs Privileged RL: Room Size Generalization", fontsize=14, fontweight="bold", y=1.02)
    fig.savefig(OUT_DIR / "room_size_pure_vs_privileged_rl.png", dpi=150, bbox_inches="tight")
    print(f"Saved: {OUT_DIR / 'room_size_pure_vs_privileged_rl.png'}")
    plt.close()

# ============================================================
# Plot 3: V2 vs V3 Room Size Comparison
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
}

# Load V2 data
v2_data = {}
for name, cfg in V2_METHODS.items():
    method_dir = V2_BASE_DIR / cfg["dir"]
    if method_dir.exists():
        data = load_metrics_room_size(method_dir, ROOM_SIZES, cfg.get("has_baseline", False))
        if data:
            v2_data[name] = data

# Load V3 data  
v3_data = {}
for name, cfg in V3_METHODS_COMPARISON.items():
    method_dir = BASE_DIR / cfg["dir"]
    if method_dir.exists():
        data = load_metrics_room_size(method_dir, ROOM_SIZES, cfg.get("has_baseline", False))
        if data:
            v3_data[name] = data

# Combine all data
all_v2v3_data = {**v2_data, **v3_data}
all_v2v3_methods = {**V2_METHODS, **V3_METHODS_COMPARISON}

if all_v2v3_data:
    fig, ax = plt.subplots(1, 1, figsize=(14, 8))

    x_room_sizes_all = sorted(set(d for data in all_v2v3_data.values() for d in data.keys()))

    for name, data in all_v2v3_data.items():
        cfg = all_v2v3_methods[name]
        xs = sorted(data.keys())
        ys = [data[x]["success"] for x in xs]
        lw = 2.5
        ms = 10 if cfg["marker"] in ("P",) else 8
        ax.plot(xs, ys, color=cfg["color"], marker=cfg["marker"], linestyle=cfg["linestyle"],
                linewidth=lw, markersize=ms, label=name, markeredgecolor="white", markeredgewidth=0.5)

    # Training room size line
    ax.axvline(x=30, color="gray", linestyle=":", alpha=0.5, linewidth=1)
    ax.text(31, 102, "training\nroom size\n(30x30)", fontsize=8, color="gray", ha="left", va="bottom")

    ax.set_xlabel("Room Size (meters)", fontsize=12)
    ax.set_ylabel("Success Rate (%)", fontsize=12)
    ax.set_title("V2 vs V3 Environment: Room Size Generalization", fontsize=14, fontweight="bold")
    ax.set_ylim(0, 105)
    ax.set_xticks(x_room_sizes_all)
    ax.set_xticklabels([f"{size}x{size}" for size in x_room_sizes_all])
    ax.legend(loc="lower left", fontsize=10, framealpha=0.9, ncol=2)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "room_size_v2_vs_v3_comparison.png", dpi=150, bbox_inches="tight")
    print(f"Saved: {OUT_DIR / 'room_size_v2_vs_v3_comparison.png'}")
    plt.close()

print("\nDone! All room size comparison plots saved to:", OUT_DIR)