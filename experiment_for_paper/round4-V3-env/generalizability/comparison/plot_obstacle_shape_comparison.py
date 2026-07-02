"""
Generate obstacle shape comparison plots across different algorithms.

Produces:
  - obstacle_shape_all_methods_v2_v3.png: Comparison of V2 vs V3 methods across obstacle shapes
  - obstacle_shape_v2_vs_v3_per_method.png: Side-by-side comparison per method type
  - obstacle_shape_comparison_v3_only.png: V3 methods only including MAF0 variants
  - obstacle_shape_pure_vs_privileged_rl.png: Pure vs Privileged RL comparison (4-panel grid)
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Base directories for V2 and V3 data
V2_BASE_DIR = Path("experiment_for_paper/round3/generalizability")
V3_BASE_DIR = Path("experiment_for_paper/round4-V3-env/generalizability")
OUT_DIR = V3_BASE_DIR / "comparison" / "obstacle_shape"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_obstacle_shape_metrics(method_dir, shapes, has_baseline=False):
    """Load success/collision/timeout/fall rates for each obstacle shape."""
    results = {}
    for shape in shapes:
        # Try both directory naming conventions
        path1 = method_dir / "shape" / shape / "metrics.json"  # Pure/Privileged RL format
        path2 = method_dir / "shape" / f"shape_{shape}" / "metrics.json"  # PIL methods format
        
        path = path1 if path1.exists() else (path2 if path2.exists() else None)
        
        if path and path.exists():
            with open(path) as f:
                data = json.load(f)
            m = data.get("metrics", data)
            results[shape] = {
                "success": m["success_rate"] * 100,
                "collision": m["collision_rate"] * 100,
                "timeout": m["timeout_rate"] * 100,
                "fall": m["fall_rate"] * 100,
            }
    
    # Check for baseline (circle is training shape)
    if has_baseline:
        baseline_paths = [
            "baseline",
            "baseline_default_obstacles", 
            "shape/circle",
            "shape/shape_circle"  # V2 format where circle was explicitly evaluated
        ]
        for sub in baseline_paths:
            path = method_dir / sub / "metrics.json"
            if path.exists():
                with open(path) as f:
                    data = json.load(f)
                m = data.get("metrics", data)
                results["circle"] = {
                    "success": m["success_rate"] * 100,
                    "collision": m["collision_rate"] * 100,
                    "timeout": m["timeout_rate"] * 100,
                    "fall": m["fall_rate"] * 100,
                }
                break
    return results


SHAPES = ["rectangle", "ellipse", "mixed"]  # circle will be loaded from baseline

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
        data = load_obstacle_shape_metrics(method_dir, SHAPES, cfg.get("has_baseline", False))
        if data:
            v2_data[name] = data

# Load V3 data  
v3_data = {}
for name, cfg in V3_METHODS.items():
    method_dir = V3_BASE_DIR / cfg["dir"]
    if method_dir.exists():
        data = load_obstacle_shape_metrics(method_dir, SHAPES, cfg.get("has_baseline", False))
        if data:
            v3_data[name] = data

# Load V3 all methods data
v3_all_data = {}
for name, cfg in V3_ALL_METHODS.items():
    method_dir = V3_BASE_DIR / cfg["dir"]
    if method_dir.exists():
        data = load_obstacle_shape_metrics(method_dir, SHAPES, cfg.get("has_baseline", False))
        if data:
            v3_all_data[name] = data

# ============================================================
# Plot 1: Full V2 vs V3 obstacle shape comparison
# ============================================================
all_data = {**v2_data, **v3_data}
all_methods = {**V2_METHODS, **V3_METHODS}

fig, ax = plt.subplots(1, 1, figsize=(12, 8))

# Use consistent shape order: circle (baseline), rectangle, ellipse, mixed
shape_order = ["circle", "rectangle", "ellipse", "mixed"]
shape_labels = ["Circle\n(baseline)", "Rectangle", "Ellipse", "Mixed"]

for name, data in all_data.items():
    cfg = all_methods[name]
    xs = []
    ys = []
    for shape in shape_order:
        if shape in data:
            xs.append(shape)
            ys.append(data[shape]["success"])
    
    if xs and ys:  # Only plot if we have data
        x_indices = [i for i, shape in enumerate(shape_order) if shape in xs]
        lw = cfg.get("linewidth", 2.0)
        ms = 10 if cfg["marker"] in ("*", "P", "X") else 8
        ax.plot(x_indices, ys, color=cfg["color"], marker=cfg["marker"], linestyle=cfg["linestyle"],
                linewidth=lw, markersize=ms, label=name, markeredgecolor="white", markeredgewidth=0.5)

ax.set_xlabel("Obstacle Shape", fontsize=12)
ax.set_ylabel("Success Rate (%)", fontsize=12)
ax.set_title("V2 vs V3 Environment: Obstacle Shape Generalization", fontsize=14, fontweight="bold")
ax.set_ylim(0, 105)
ax.set_xticks(range(len(shape_labels)))
ax.set_xticklabels(shape_labels)
ax.legend(loc="lower left", fontsize=10, framealpha=0.9, ncol=2)
ax.grid(True, alpha=0.3)

plt.tight_layout()
fig.savefig(OUT_DIR / "obstacle_shape_all_methods_v2_v3.png", dpi=150, bbox_inches="tight")
print(f"Saved: {OUT_DIR / 'obstacle_shape_all_methods_v2_v3.png'}")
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
        v2_xs = []
        v2_ys = []
        for shape in shape_order:
            if shape in all_data[v2_name]:
                v2_xs.append(shape)
                v2_ys.append(all_data[v2_name][shape]["success"])
        
        if v2_xs and v2_ys:
            x_indices = [i for i, shape in enumerate(shape_order) if shape in v2_xs]
            ax.plot(x_indices, v2_ys, color=v2_cfg["color"], marker=v2_cfg["marker"], 
                    linestyle=v2_cfg["linestyle"], linewidth=2.0, markersize=8,
                    label=v2_name, markeredgecolor="white", markeredgewidth=0.5)
    
    # Plot V3 data
    if v3_name in all_data:
        v3_cfg = all_methods[v3_name]
        v3_xs = []
        v3_ys = []
        for shape in shape_order:
            if shape in all_data[v3_name]:
                v3_xs.append(shape)
                v3_ys.append(all_data[v3_name][shape]["success"])
        
        if v3_xs and v3_ys:
            x_indices = [i for i, shape in enumerate(shape_order) if shape in v3_xs]
            ax.plot(x_indices, v3_ys, color=v3_cfg["color"], marker=v3_cfg["marker"],
                    linestyle=v3_cfg["linestyle"], linewidth=2.0, markersize=8,
                    label=v3_name, markeredgecolor="white", markeredgewidth=0.5)
    
    # Formatting
    ax.set_xlabel("Obstacle Shape", fontsize=11)
    ax.set_ylabel("Success Rate (%)", fontsize=11)
    ax.set_title(f"{v2_name.split(' V2')[0]}", fontsize=12, fontweight="bold")
    ax.set_ylim(0, 105)
    ax.set_xticks(range(len(shape_labels)))
    ax.set_xticklabels(shape_labels)
    ax.legend(loc="lower left", fontsize=9, framealpha=0.9)
    ax.grid(True, alpha=0.3)

fig.suptitle("V2 vs V3 Environment: Obstacle Shape Method-wise Comparison", fontsize=14, fontweight="bold")
plt.tight_layout()
fig.savefig(OUT_DIR / "obstacle_shape_v2_vs_v3_per_method.png", dpi=150, bbox_inches="tight")
print(f"Saved: {OUT_DIR / 'obstacle_shape_v2_vs_v3_per_method.png'}")
plt.close()

# ============================================================
# Plot 3: V3 only (including MAF0 variants)
# ============================================================
fig, ax = plt.subplots(1, 1, figsize=(12, 8))

for name, data in v3_all_data.items():
    cfg = V3_ALL_METHODS[name]
    xs = []
    ys = []
    for shape in shape_order:
        if shape in data:
            xs.append(shape)
            ys.append(data[shape]["success"])
    
    if xs and ys:  # Only plot if we have data
        x_indices = [i for i, shape in enumerate(shape_order) if shape in xs]
        lw = cfg.get("linewidth", 2.0)
        ms = 10 if cfg["marker"] in ("*", "P", "X") else 8
        ax.plot(x_indices, ys, color=cfg["color"], marker=cfg["marker"], linestyle=cfg["linestyle"],
                linewidth=lw, markersize=ms, label=name, markeredgecolor="white", markeredgewidth=0.5)

ax.set_xlabel("Obstacle Shape", fontsize=12)
ax.set_ylabel("Success Rate (%)", fontsize=12)
ax.set_title("V3 Environment: Obstacle Shape Generalization (All Methods)", fontsize=14, fontweight="bold")
ax.set_ylim(0, 105)
ax.set_xticks(range(len(shape_labels)))
ax.set_xticklabels(shape_labels)
ax.legend(loc="lower left", fontsize=9, framealpha=0.9, ncol=2)
ax.grid(True, alpha=0.3)

plt.tight_layout()
fig.savefig(OUT_DIR / "obstacle_shape_comparison_v3_only.png", dpi=150, bbox_inches="tight")
print(f"Saved: {OUT_DIR / 'obstacle_shape_comparison_v3_only.png'}")
plt.close()

# ============================================================
# Plot 4: Pure vs Privileged RL comparison (4-panel grid)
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
        data = load_obstacle_shape_metrics(method_dir, SHAPES, cfg.get("has_baseline", False))
        if data:
            rl_data[name] = data

if rl_data:
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    axes = axes.flatten()
    
    metrics = ["success", "collision", "timeout", "fall"]
    titles = ["Success Rate (%)", "Collision Rate (%)", "Timeout Rate (%)", "Fall Rate (%)"]
    y_limits = [(0, 100), (0, 30), (0, 10), (0, 10)]
    legend_positions = ["lower left", "upper left", "upper left", "upper left"]
    
    for i, (metric, title, ylim, legend_pos) in enumerate(zip(metrics, titles, y_limits, legend_positions)):
        ax = axes[i]
        
        for name, data in rl_data.items():
            cfg = RL_METHODS[name]
            xs = []
            ys = []
            for shape in shape_order:
                if shape in data:
                    xs.append(shape)
                    ys.append(data[shape][metric])
            
            if xs and ys:  # Only plot if we have data
                x_indices = [j for j, shape in enumerate(shape_order) if shape in xs]
                ax.plot(x_indices, ys, color=cfg["color"], marker=cfg["marker"], linestyle=cfg["linestyle"],
                        linewidth=2.5, markersize=10, label=name, markeredgecolor="white", markeredgewidth=0.5)
        
        ax.set_xlabel("Obstacle Shape", fontsize=11)
        ax.set_ylabel(title, fontsize=11)
        ax.set_title(f"{title.split(' (')[0]}: Pure vs Privileged RL", fontsize=12, fontweight="bold")
        ax.set_ylim(ylim)
        ax.set_xticks(range(len(shape_labels)))
        ax.set_xticklabels(shape_labels)
        ax.legend(loc=legend_pos, fontsize=10, framealpha=0.9)
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    fig.suptitle("Pure vs Privileged RL: Obstacle Shape Generalization", fontsize=14, fontweight="bold", y=1.02)
    fig.savefig(OUT_DIR / "obstacle_shape_pure_vs_privileged_rl.png", dpi=150, bbox_inches="tight")
    print(f"Saved: {OUT_DIR / 'obstacle_shape_pure_vs_privileged_rl.png'}")
    plt.close()

print("\nObstacle shape comparison plots generated successfully!")
print(f"All plots saved to: {OUT_DIR}")
print(f"\nGenerated plots:")
print(f"1. obstacle_shape_all_methods_v2_v3.png - V2 vs V3 comparison")
print(f"2. obstacle_shape_v2_vs_v3_per_method.png - Method-wise V2 vs V3 comparison")
print(f"3. obstacle_shape_comparison_v3_only.png - V3 methods with MAF0 variants")
print(f"4. obstacle_shape_pure_vs_privileged_rl.png - Pure vs Privileged RL comparison (4-panel grid)")