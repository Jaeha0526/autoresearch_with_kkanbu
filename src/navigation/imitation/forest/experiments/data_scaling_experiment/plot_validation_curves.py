#!/usr/bin/env python3
"""
Plot validation loss curves for data scaling experiment.

This script visualizes how validation loss changes with dataset size,
demonstrating the validation loss paradox: larger datasets lead to higher
validation loss but better task performance.
"""

import json
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# Configuration for all dataset sizes
dataset_configs = [
    {"episodes": 100, "dir": "bc_trajectory_training_20251116_232109", "color": "#1f77b4", "label": "100 episodes"},
    {"episodes": 200, "dir": "bc_trajectory_training_20251117_002800", "color": "#ff7f0e", "label": "200 episodes"},
    {"episodes": 400, "dir": "bc_trajectory_training_20251117_004336", "color": "#2ca02c", "label": "400 episodes"},
    {"episodes": 800, "dir": "bc_trajectory_training_20251117_010125", "color": "#d62728", "label": "800 episodes"},
    {"episodes": 1600, "dir": "bc_trajectory_training_20251117_052606", "color": "#9467bd", "label": "1,600 episodes"},
    {"episodes": 3200, "dir": "bc_trajectory_training_20251117_082359", "color": "#8c564b", "label": "3,200 episodes"},
    {"episodes": 5769, "dir": "bc_trajectory_training_20251117_045053", "color": "#e377c2", "label": "5,769 episodes"},
]

base_dir = Path("data/navigation/imitation/training/forest_trajectory/a_star/data_scaling")
output_dir = Path("src/navigation/imitation/forest/experiments/data_scaling_experiment")

# Load all training histories
training_data = []
for config in dataset_configs:
    summary_path = base_dir / config["dir"] / "training_summary.json"
    if not summary_path.exists():
        print(f"Warning: {summary_path} not found, skipping")
        continue

    with open(summary_path) as f:
        data = json.load(f)
        history = data["training_history"]
        config["steps"] = history["step"]
        config["val_loss"] = history["val_loss"]
        config["train_loss"] = history["train_loss"]
        training_data.append(config)

print(f"Loaded {len(training_data)} training runs")

# Calculate min and max validation losses for y-axis limits
all_val_losses = []
for data in training_data:
    all_val_losses.extend(data["val_loss"])
min_val_loss = min(all_val_losses)

# Y-axis limits: from 0.9 * min to 0.1 (fixed upper bound)
y_min = 0.9 * min_val_loss
y_max = 0.1

# Create figure with single plot
fig, ax = plt.subplots(1, 1, figsize=(10, 6))

# Validation loss curves (linear scale)
for data in training_data:
    ax.plot(data["steps"], data["val_loss"],
            color=data["color"], linewidth=2, label=data["label"])

ax.set_xlabel("Training Steps", fontsize=12)
ax.set_ylabel("Validation Loss (MSE)", fontsize=12)
ax.set_title("Validation Loss vs Training Steps", fontsize=14, fontweight='bold')
ax.legend(loc='upper right', fontsize=10)
ax.grid(True, alpha=0.3)
ax.set_xlim(left=0)
ax.set_ylim(y_min, y_max)

plt.tight_layout()
output_path = output_dir / "validation_loss_curves.png"
plt.savefig(output_path, dpi=150, bbox_inches='tight')
print(f"Saved: {output_path}")
plt.close()

# Create figure showing final validation loss vs dataset size
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

episodes = [d["episodes"] for d in training_data]
final_val_loss = [d["val_loss"][-1] for d in training_data]
best_val_loss = [min(d["val_loss"]) for d in training_data]

# Plot 1: Final validation loss vs dataset size
ax1.plot(episodes, final_val_loss, 'o-', color='#d62728', linewidth=2,
         markersize=10, label='Final validation loss')
ax1.plot(episodes, best_val_loss, 's-', color='#2ca02c', linewidth=2,
         markersize=8, label='Best validation loss')

ax1.set_xlabel("Dataset Size (episodes)", fontsize=12)
ax1.set_ylabel("Validation Loss (MSE)", fontsize=12)
ax1.set_title("Validation Loss vs Dataset Size\n(The Validation Loss Paradox)",
              fontsize=14, fontweight='bold')
ax1.legend(fontsize=11)
ax1.grid(True, alpha=0.3)
ax1.set_xscale('log')

# Add annotations for best validation losses
for i, (ep, val) in enumerate(zip(episodes, best_val_loss)):
    ax1.annotate(f'{val:.4f}',
                xy=(ep, val),
                xytext=(0, -15 if i % 2 == 0 else 15),
                textcoords='offset points',
                ha='center',
                fontsize=9,
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='gray', alpha=0.8))

# Plot 2: Scaling relationship
ax2.loglog(episodes, best_val_loss, 'o-', color='#9467bd', linewidth=2.5,
           markersize=10, label='Best validation loss')

ax2.set_xlabel("Dataset Size (episodes, log scale)", fontsize=12)
ax2.set_ylabel("Best Validation Loss (MSE, log scale)", fontsize=12)
ax2.set_title("Log-Log Scaling Relationship\n(Higher Data → Higher Loss)",
              fontsize=14, fontweight='bold')
ax2.legend(fontsize=11)
ax2.grid(True, alpha=0.3, which='both')

# Add trend line
log_episodes = np.log10(episodes)
log_val_loss = np.log10(best_val_loss)
coeffs = np.polyfit(log_episodes, log_val_loss, 1)
trend_x = np.array([min(episodes), max(episodes)])
trend_y = 10**(coeffs[0] * np.log10(trend_x) + coeffs[1])
ax2.plot(trend_x, trend_y, '--', color='gray', linewidth=1.5, alpha=0.7,
         label=f'Power law fit: slope={coeffs[0]:.2f}')
ax2.legend(fontsize=10)

plt.tight_layout()
output_path = output_dir / "validation_loss_convergence.png"
plt.savefig(output_path, dpi=150, bbox_inches='tight')
print(f"Saved: {output_path}")
plt.close()

# Print summary
print("\n" + "="*60)
print("VALIDATION LOSS SUMMARY")
print("="*60)
print(f"{'Dataset Size':<15} {'Best Val Loss':<15} {'Final Val Loss':<15}")
print("-"*60)
for data in training_data:
    best = min(data["val_loss"])
    final = data["val_loss"][-1]
    print(f"{data['episodes']:<15} {best:<15.4f} {final:<15.4f}")
print("="*60)
print("\nKEY FINDING: Validation loss INCREASES with dataset size!")
print("But task performance IMPROVES (see evaluation results).")
print("This is the VALIDATION LOSS PARADOX.")
print("="*60)
