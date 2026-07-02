"""
Generate obstacle radius (size) comparison plots across different algorithms.

Produces:
  - obstacle_radius_all_methods_v2_v3.png: Comparison of V2 vs V3 methods across obstacle radii
  - obstacle_radius_v2_vs_v3_per_method.png: Side-by-side comparison per method type
  - obstacle_radius_comparison_v3_only.png: V3 methods only including MAF0 variants
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Base directories for V2 and V3 data
V2_BASE_DIR = Path("experiment_for_paper/round3/generalizability")
V3_BASE_DIR = Path("experiment_for_paper/round4-V3-env/generalizability")
OUT_DIR = V3_BASE_DIR / "comparison" / "obstacle_radius"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_obstacle_size_metrics(method_dir, radii, has_baseline=False):
    """Load success/collision/timeout/fall rates for each obstacle radius."""
    results = {}
    for radius in radii:
        # Try both naming conventions: circle_radius_1_0 and circle_radius_1
        radius_str1 = f"circle_radius_{str(radius).replace('.', '_')}"
        radius_str2 = f"circle_radius_{int(radius)}" if radius.is_integer() else radius_str1
        
        path1 = method_dir / "obstacle_size" / radius_str1 / "metrics.json"
        path2 = method_dir / "obstacle_size" / radius_str2 / "metrics.json"
        
        path = path1 if path1.exists() else (path2 if path2.exists() else None)
        
        if path and path.exists():
            with open(path) as f:
                data = json.load(f)
            m = data.get("metrics", data)
            results[radius] = {
                "success": m["success_rate"] * 100,
                "collision": m["collision_rate"] * 100,
                "timeout": m["timeout_rate"] * 100,
                "fall": m["fall_rate"] * 100,
            }
    
    # Check for baseline (0.3m is training radius)
    if has_baseline:
        # Try different baseline directory patterns
        baseline_paths = [
            "baseline",
            "baseline_default_obstacles", 
            "obstacle_size/circle_radius_0_3",
            "obstacle_size/circle_radius_0.3"
        ]
        for sub in baseline_paths:
            path = method_dir / sub / "metrics.json"
            if path.exists():
                with open(path) as f:
                    data = json.load(f)
                m = data.get("metrics", data)
                results[0.3] = {
                    "success": m["success_rate"] * 100,
                    "collision": m["collision_rate"] * 100,
                    "timeout": m["timeout_rate"] * 100,
                    "fall": m["fall_rate"] * 100,
                }
                break
    return results


RADII = [0.1, 0.3, 0.5, 1.0]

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
}

# V3 only methods (including MAF0 variants)
V3_ALL_METHODS = {
    **V3_METHODS,
    "Pure RL V3": {
        "dir": "pure_rl", "color": "#EA4335", "marker": "o",
        "linestyle": ":", "has_baseline": True,
    },
    "Privileged RL V3": {
        "dir": "privileged_rl", "color": "#9C27B0", "marker": "v",
        "linestyle": ":", "has_baseline": True,
    },
    "PIL Traj Attn MAF0+Hist3": {
        "dir": "pil_trajectory_attention_maf0_actionhist3", "color": "#F4B400",
        "marker": "*", "linestyle": "-.", "has_baseline": False, "linewidth": 2.5,
    },
    "PIL Traj MLP MAF0+Hist3": {
        "dir": "pil_trajectory_maf0_actionhist3", "color": "#34A853",
        "marker": "X", "linestyle": "-.", "has_baseline": False, "linewidth": 2.5,
    },
}

# Load V2 data
v2_data = {}
for name, cfg in V2_METHODS.items():
    method_dir = V2_BASE_DIR / cfg["dir"]
    if method_dir.exists():
        data = load_obstacle_size_metrics(method_dir, RADII, cfg.get("has_baseline", False))
        if data:
            v2_data[name] = data

# Load V3 data  
v3_data = {}
for name, cfg in V3_METHODS.items():
    method_dir = V3_BASE_DIR / cfg["dir"]
    if method_dir.exists():
        data = load_obstacle_size_metrics(method_dir, RADII, cfg.get("has_baseline", False))
        if data:
            v3_data[name] = data

# Load V3 all methods data
v3_all_data = {}
for name, cfg in V3_ALL_METHODS.items():
    method_dir = V3_BASE_DIR / cfg["dir"]
    if method_dir.exists():
        data = load_obstacle_size_metrics(method_dir, RADII, cfg.get("has_baseline", False))
        if data:
            v3_all_data[name] = data

# ============================================================
# Plot 1: Full V2 vs V3 obstacle radius comparison
# ============================================================
all_data = {**v2_data, **v3_data}
all_methods = {**V2_METHODS, **V3_METHODS}

fig, ax = plt.subplots(1, 1, figsize=(12, 8))

x_radii = sorted(set(r for data in all_data.values() for r in data.keys()))

for name, data in all_data.items():
    cfg = all_methods[name]
    xs = sorted(data.keys())
    ys = [data[x]["success"] for x in xs]
    lw = cfg.get("linewidth", 2.0)
    ms = 10 if cfg["marker"] in ("*", "P", "X") else 8
    ax.plot(xs, ys, color=cfg["color"], marker=cfg["marker"], linestyle=cfg["linestyle"],
            linewidth=lw, markersize=ms, label=name, markeredgecolor="white", markeredgewidth=0.5)

# Training radius line (0.3m)
ax.axvline(x=0.3, color="gray", linestyle=":", alpha=0.5, linewidth=1)
ax.text(0.32, 102, "training\nradius\n(0.3m)", fontsize=8, color="gray", ha="left", va="bottom")

ax.set_xlabel("Obstacle Radius (meters)", fontsize=12)
ax.set_ylabel("Success Rate (%)", fontsize=12)
ax.set_title("V2 vs V3 Environment: Obstacle Size Generalization", fontsize=14, fontweight="bold")
ax.set_ylim(0, 105)
ax.set_xticks(x_radii)
ax.set_xticklabels([f"{r:.1f}m" for r in x_radii])
ax.legend(loc="lower left", fontsize=10, framealpha=0.9, ncol=2)
ax.grid(True, alpha=0.3)

plt.tight_layout()
fig.savefig(OUT_DIR / "obstacle_radius_all_methods_v2_v3.png", dpi=150, bbox_inches="tight")
print(f"Saved: {OUT_DIR / 'obstacle_radius_all_methods_v2_v3.png'}")
plt.close()

# ============================================================
# Plot 2: Per-method V2 vs V3 comparison
# ============================================================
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
    
    # Formatting
    ax.axvline(x=0.3, color="gray", linestyle=":", alpha=0.5, linewidth=1)
    ax.set_xlabel("Obstacle Radius (meters)", fontsize=11)
    ax.set_ylabel("Success Rate (%)", fontsize=11)
    ax.set_title(f"{v2_name.split(' V2')[0]}", fontsize=12, fontweight="bold")
    ax.set_ylim(0, 105)
    ax.set_xticks([0.1, 0.3, 0.5, 1.0])
    ax.set_xticklabels(["0.1m", "0.3m", "0.5m", "1.0m"])
    ax.legend(loc="lower left", fontsize=9, framealpha=0.9)
    ax.grid(True, alpha=0.3)

fig.suptitle("V2 vs V3 Environment: Obstacle Size Method-wise Comparison", fontsize=14, fontweight="bold")
plt.tight_layout()
fig.savefig(OUT_DIR / "obstacle_radius_v2_vs_v3_per_method.png", dpi=150, bbox_inches="tight")
print(f"Saved: {OUT_DIR / 'obstacle_radius_v2_vs_v3_per_method.png'}")
plt.close()

# ============================================================
# Plot 3: V3 only (including MAF0 variants)
# ============================================================
fig, ax = plt.subplots(1, 1, figsize=(12, 8))

x_radii_v3 = sorted(set(r for data in v3_all_data.values() for r in data.keys()))

for name, data in v3_all_data.items():
    cfg = V3_ALL_METHODS[name]
    xs = sorted(data.keys())
    ys = [data[x]["success"] for x in xs]
    lw = cfg.get("linewidth", 2.0)
    ms = 10 if cfg["marker"] in ("*", "P", "X") else 8
    ax.plot(xs, ys, color=cfg["color"], marker=cfg["marker"], linestyle=cfg["linestyle"],
            linewidth=lw, markersize=ms, label=name, markeredgecolor="white", markeredgewidth=0.5)

# Training radius line (0.3m)
ax.axvline(x=0.3, color="gray", linestyle=":", alpha=0.5, linewidth=1)
ax.text(0.32, 102, "training\nradius\n(0.3m)", fontsize=8, color="gray", ha="left", va="bottom")

ax.set_xlabel("Obstacle Radius (meters)", fontsize=12)
ax.set_ylabel("Success Rate (%)", fontsize=12)
ax.set_title("V3 Environment: Obstacle Size Generalization (All Methods)", fontsize=14, fontweight="bold")
ax.set_ylim(0, 105)
ax.set_xticks(x_radii_v3)
ax.set_xticklabels([f"{r:.1f}m" for r in x_radii_v3])
ax.legend(loc="lower left", fontsize=9, framealpha=0.9, ncol=2)
ax.grid(True, alpha=0.3)

plt.tight_layout()
fig.savefig(OUT_DIR / "obstacle_radius_comparison_v3_only.png", dpi=150, bbox_inches="tight")
print(f"Saved: {OUT_DIR / 'obstacle_radius_comparison_v3_only.png'}")
plt.close()

# ============================================================
# Plot 4: Pure vs Privileged RL comparison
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
    method_dir = V3_BASE_DIR / cfg["dir"]
    if method_dir.exists():
        data = load_obstacle_size_metrics(method_dir, RADII, cfg.get("has_baseline", False))
        if data:
            rl_data[name] = data

if rl_data:
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    axes = axes.flatten()
    
    metrics = ["success", "collision", "timeout", "fall"]
    titles = ["Success Rate (%)", "Collision Rate (%)", "Timeout Rate (%)", "Fall Rate (%)"]
    y_limits = [(50, 100), (0, 30), (0, 15), (0, 20)]
    legend_positions = ["lower left", "upper left", "upper left", "upper left"]
    
    for i, (metric, title, ylim, legend_pos) in enumerate(zip(metrics, titles, y_limits, legend_positions)):
        ax = axes[i]
        
        for name, data in rl_data.items():
            cfg = RL_METHODS[name]
            xs = sorted(data.keys())
            ys = [data[x][metric] for x in xs]
            ax.plot(xs, ys, color=cfg["color"], marker=cfg["marker"], linestyle=cfg["linestyle"],
                    linewidth=2.5, markersize=10, label=name, markeredgecolor="white", markeredgewidth=0.5)
        
        ax.axvline(x=0.3, color="gray", linestyle=":", alpha=0.5, linewidth=1)
        if i == 0:  # Only label training radius on first plot
            ax.text(0.32, ylim[1]-5, "training\nradius\n(0.3m)", fontsize=8, color="gray", ha="left", va="top")
        
        ax.set_xlabel("Obstacle Radius (meters)", fontsize=11)
        ax.set_ylabel(title, fontsize=11)
        ax.set_title(f"{title.split(' (')[0]}: Pure vs Privileged RL", fontsize=12, fontweight="bold")
        ax.set_ylim(ylim)
        ax.set_xticks(RADII)
        ax.set_xticklabels([f"{r:.1f}m" for r in RADII])
        ax.legend(loc=legend_pos, fontsize=10, framealpha=0.9)
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    fig.suptitle("Pure vs Privileged RL: Obstacle Size Generalization", fontsize=14, fontweight="bold", y=1.02)
    fig.savefig(OUT_DIR / "obstacle_radius_pure_vs_privileged_rl.png", dpi=150, bbox_inches="tight")
    print(f"Saved: {OUT_DIR / 'obstacle_radius_pure_vs_privileged_rl.png'}")
    plt.close()

print("\nObstacle radius comparison plots generated successfully!")
print(f"All plots saved to: {OUT_DIR}")
print(f"\nGenerated plots:")
print(f"1. obstacle_radius_all_methods_v2_v3.png - V2 vs V3 comparison")
print(f"2. obstacle_radius_v2_vs_v3_per_method.png - Method-wise V2 vs V3 comparison")
print(f"3. obstacle_radius_comparison_v3_only.png - V3 methods with MAF0 variants")
print(f"4. obstacle_radius_pure_vs_privileged_rl.png - Pure vs Privileged RL comparison")