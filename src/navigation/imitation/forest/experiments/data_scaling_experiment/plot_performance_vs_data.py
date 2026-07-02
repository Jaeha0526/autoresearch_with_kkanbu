#!/usr/bin/env python3
"""
Plot task performance vs dataset size for data scaling experiment.

Shows how success rate and collision rate change with amount of training data,
demonstrating that more data leads to dramatically better navigation performance.
"""

import json
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# Dataset sizes and their evaluation directories
eval_configs = [
    {"episodes": 100, "dir": "eval_100ep/forest_eval_trajectory_20251117_001702"},
    {"episodes": 200, "dir": "eval_200ep/forest_eval_trajectory_20251117_004031"},
    {"episodes": 400, "dir": "eval_400ep/forest_eval_trajectory_20251117_005812"},
    {"episodes": 800, "dir": "eval_800ep/forest_eval_trajectory_20251117_011349"},
    {"episodes": 1600, "dir": "eval_1600ep/forest_eval_trajectory_20251117_060012"},
    {"episodes": 3200, "dir": "eval_3200ep/forest_eval_trajectory_20251117_153359"},
    {"episodes": 5769, "dir": "eval_5769ep/forest_eval_trajectory_20251117_055742"},
]

base_dir = Path("data/navigation/imitation/evaluation/forest_trajectory/a_star/data_scaling")
output_dir = Path("src/navigation/imitation/forest/experiments/data_scaling_experiment")

# Load all evaluation results
eval_data = []
for config in eval_configs:
    eval_path = base_dir / config["dir"] / "evaluation_results.json"
    if not eval_path.exists():
        print(f"Warning: {eval_path} not found, skipping")
        continue

    with open(eval_path) as f:
        data = json.load(f)
        config["success_rate"] = data["metrics"]["success_rate"]
        config["collision_rate"] = data["metrics"]["collision_rate"]
        config["avg_steps"] = data["metrics"]["avg_steps_to_goal"]
        config["val_loss"] = data["student_metadata"]["final_loss"]
        eval_data.append(config)

print(f"Loaded {len(eval_data)} evaluation results")

# Extract data for plotting
episodes = [d["episodes"] for d in eval_data]
success_rate = [d["success_rate"] for d in eval_data]
collision_rate = [d["collision_rate"] for d in eval_data]
val_loss = [d["val_loss"] for d in eval_data]

# Create figure with 3 subplots
fig = plt.figure(figsize=(18, 5))

# Plot 1: Success Rate vs Dataset Size
ax1 = plt.subplot(1, 3, 1)
ax1.plot(episodes, success_rate, 'o-', color='#2ca02c', linewidth=3,
         markersize=10, label='Success Rate')
ax1.set_xlabel("Dataset Size (episodes)", fontsize=13, fontweight='bold')
ax1.set_ylabel("Success Rate (%)", fontsize=13, fontweight='bold')
ax1.set_title("Navigation Success Rate vs Data\n(More Data = Better Performance)",
              fontsize=14, fontweight='bold')
ax1.grid(True, alpha=0.3)
ax1.set_xscale('log')
ax1.set_ylim(0, 100)

# Add value annotations
for i, (ep, sr) in enumerate(zip(episodes, success_rate)):
    ax1.annotate(f'{sr:.1f}%',
                xy=(ep, sr),
                xytext=(0, 8),
                textcoords='offset points',
                ha='center',
                fontsize=9,
                fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='lightgreen', edgecolor='gray', alpha=0.8))

# Plot 2: Collision Rate vs Dataset Size
ax2 = plt.subplot(1, 3, 2)
ax2.plot(episodes, collision_rate, 'o-', color='#d62728', linewidth=3,
         markersize=10, label='Collision Rate')
ax2.set_xlabel("Dataset Size (episodes)", fontsize=13, fontweight='bold')
ax2.set_ylabel("Collision Rate (%)", fontsize=13, fontweight='bold')
ax2.set_title("Collision Rate vs Data\n(More Data = Safer Navigation)",
              fontsize=14, fontweight='bold')
ax2.grid(True, alpha=0.3)
ax2.set_xscale('log')
ax2.set_ylim(0, 100)

# Add value annotations
for i, (ep, cr) in enumerate(zip(episodes, collision_rate)):
    ax2.annotate(f'{cr:.1f}%',
                xy=(ep, cr),
                xytext=(0, -15),
                textcoords='offset points',
                ha='center',
                fontsize=9,
                fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='lightcoral', edgecolor='gray', alpha=0.8))

# Plot 3: Success vs Validation Loss (The Paradox)
ax3 = plt.subplot(1, 3, 3)
scatter = ax3.scatter(val_loss, success_rate, c=episodes, cmap='viridis',
                     s=200, alpha=0.7, edgecolors='black', linewidths=2)
ax3.set_xlabel("Validation Loss (MSE)", fontsize=13, fontweight='bold')
ax3.set_ylabel("Success Rate (%)", fontsize=13, fontweight='bold')
ax3.set_title("The Validation Loss Paradox\n(Higher Loss = Better Performance!)",
              fontsize=14, fontweight='bold')
ax3.grid(True, alpha=0.3)

# Add colorbar
cbar = plt.colorbar(scatter, ax=ax3)
cbar.set_label('Dataset Size (episodes)', fontsize=11, fontweight='bold')

# Add arrows showing paradox
ax3.annotate('', xy=(val_loss[-1], success_rate[-1]), xytext=(val_loss[0], success_rate[0]),
            arrowprops=dict(arrowstyle='->', lw=2.5, color='red', alpha=0.6))
ax3.text(0.03, 70, 'More data →\nHigher val loss\nBetter performance!',
        fontsize=10, fontweight='bold', color='red',
        bbox=dict(boxstyle='round,pad=0.5', facecolor='yellow', alpha=0.3))

plt.tight_layout()
output_path = output_dir / "performance_vs_dataset_size.png"
plt.savefig(output_path, dpi=150, bbox_inches='tight')
print(f"Saved: {output_path}")
plt.close()

# Create a second figure focusing on scaling relationship
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

# Plot 1: Linear scale with improvement bars
ax1.bar(range(len(episodes)), success_rate, color='#2ca02c', alpha=0.7, edgecolor='black', linewidth=1.5)
ax1.set_xlabel("Dataset Size", fontsize=13, fontweight='bold')
ax1.set_ylabel("Success Rate (%)", fontsize=13, fontweight='bold')
ax1.set_title("Success Rate Improvement with Data Scale\n(2.2x Improvement: 42.7% → 94.7%)",
              fontsize=14, fontweight='bold')
ax1.set_xticks(range(len(episodes)))
ax1.set_xticklabels([f'{ep}\neps' for ep in episodes], fontsize=10)
ax1.set_ylim(0, 100)
ax1.grid(True, alpha=0.3, axis='y')

# Add value labels on bars
for i, (ep, sr) in enumerate(zip(episodes, success_rate)):
    ax1.text(i, sr + 2, f'{sr:.1f}%', ha='center', fontsize=10, fontweight='bold')

# Plot 2: Log-log scaling relationship
ax2.loglog(episodes, success_rate, 'o-', color='#9467bd', linewidth=3,
          markersize=12, label='Measured Performance')

# Fit power law
log_episodes = np.log10(episodes)
log_success = np.log10(success_rate)
coeffs = np.polyfit(log_episodes, log_success, 1)
trend_x = np.array([min(episodes), max(episodes)])
trend_y = 10**(coeffs[0] * np.log10(trend_x) + coeffs[1])
ax2.plot(trend_x, trend_y, '--', color='gray', linewidth=2, alpha=0.7,
        label=f'Power law fit: y ∝ x^{coeffs[0]:.3f}')

ax2.set_xlabel("Dataset Size (episodes, log scale)", fontsize=13, fontweight='bold')
ax2.set_ylabel("Success Rate (%, log scale)", fontsize=13, fontweight='bold')
ax2.set_title("Logarithmic Scaling Relationship\n(Diminishing Returns with More Data)",
              fontsize=14, fontweight='bold')
ax2.legend(fontsize=11, loc='lower right')
ax2.grid(True, alpha=0.3, which='both')

plt.tight_layout()
output_path = output_dir / "performance_scaling_analysis.png"
plt.savefig(output_path, dpi=150, bbox_inches='tight')
print(f"Saved: {output_path}")
plt.close()

# Print summary table
print("\n" + "="*80)
print("TASK PERFORMANCE VS DATASET SIZE SUMMARY")
print("="*80)
print(f"{'Dataset Size':<15} {'Success Rate':<15} {'Collision Rate':<18} {'Val Loss':<12}")
print("-"*80)
for data in eval_data:
    print(f"{data['episodes']:<15} {data['success_rate']:<15.1f} {data['collision_rate']:<18.1f} {data['val_loss']:<12.4f}")
print("="*80)
print("\nKEY FINDINGS:")
print(f"  • Success rate improved 2.2x: {success_rate[0]:.1f}% → {success_rate[-1]:.1f}%")
print(f"  • Collision rate reduced 33x: {collision_rate[0]:.1f}% → {collision_rate[-1]:.1f}%")
print(f"  • But validation loss increased 7.5x: {val_loss[0]:.4f} → {val_loss[-1]:.4f}")
print(f"  • Power law scaling exponent: {coeffs[0]:.3f}")
print("="*80)
