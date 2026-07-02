#!/usr/bin/env python3
"""Analyze and visualize learning rate experiment results."""

import json
import os
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# Data from LR experiment
results = [
    {"name": "1e-2 constant", "lr": 0.01, "schedule": "constant", "warmup": 0, "success": 77.67, "collision": 22.33, "val_loss": 0.0403},
    {"name": "1e-2 cosine w1k", "lr": 0.01, "schedule": "cosine", "warmup": 1000, "success": 86.0, "collision": 12.67, "val_loss": 0.0377},
    {"name": "3e-3 constant", "lr": 0.003, "schedule": "constant", "warmup": 0, "success": 85.33, "collision": 14.67, "val_loss": 0.0259},
    {"name": "3e-3 cosine w2k", "lr": 0.003, "schedule": "cosine", "warmup": 2000, "success": 93.0, "collision": 7.0, "val_loss": 0.0149},
    {"name": "1e-3 cosine w1k", "lr": 0.001, "schedule": "cosine", "warmup": 1000, "success": 88.33, "collision": 11.67, "val_loss": 0.0195},
    {"name": "1e-3 cosine w5k", "lr": 0.001, "schedule": "cosine", "warmup": 5000, "success": 89.67, "collision": 10.33, "val_loss": 0.0205},
    {"name": "1e-3 plateau w5k", "lr": 0.001, "schedule": "plateau", "warmup": 5000, "success": 82.67, "collision": 17.33, "val_loss": 0.0557},
    {"name": "3e-3 plateau w5k (a)", "lr": 0.003, "schedule": "plateau", "warmup": 5000, "success": 87.0, "collision": 12.67, "val_loss": 0.0405},
    {"name": "3e-3 plateau w5k (b)", "lr": 0.003, "schedule": "plateau", "warmup": 5000, "success": 86.33, "collision": 13.67, "val_loss": 0.0211},
    {"name": "1e-2 plateau w3k", "lr": 0.01, "schedule": "plateau", "warmup": 3000, "success": 89.67, "collision": 10.33, "val_loss": 0.0260},
    {"name": "5e-3 cosine w3k", "lr": 0.005, "schedule": "cosine", "warmup": 3000, "success": 93.0, "collision": 6.67, "val_loss": 0.0133},
]

# Sort by success rate
results_sorted = sorted(results, key=lambda x: x["success"], reverse=True)

# Create figure with multiple subplots
fig = plt.figure(figsize=(16, 12))

# 1. Bar chart of success rates (sorted)
ax1 = fig.add_subplot(2, 2, 1)
names = [r["name"] for r in results_sorted]
success_rates = [r["success"] for r in results_sorted]
colors = []
for r in results_sorted:
    if r["schedule"] == "constant":
        colors.append("#e74c3c")  # red
    elif r["schedule"] == "cosine":
        colors.append("#3498db")  # blue
    else:
        colors.append("#2ecc71")  # green

bars = ax1.barh(names, success_rates, color=colors)
ax1.set_xlabel("Success Rate (%)")
ax1.set_title("Success Rate by LR Configuration (sorted)")
ax1.set_xlim(70, 100)
ax1.axvline(x=90, color='gray', linestyle='--', alpha=0.5, label='90% threshold')

# Add value labels
for bar, val in zip(bars, success_rates):
    ax1.text(val + 0.5, bar.get_y() + bar.get_height()/2, f'{val:.1f}%',
             va='center', fontsize=9)

# Legend for schedule types
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor='#e74c3c', label='Constant'),
    Patch(facecolor='#3498db', label='Cosine'),
    Patch(facecolor='#2ecc71', label='Plateau')
]
ax1.legend(handles=legend_elements, loc='lower right')

# 2. Success rate vs Learning Rate (scatter)
ax2 = fig.add_subplot(2, 2, 2)
for r in results:
    marker = 'o' if r["schedule"] == "constant" else ('s' if r["schedule"] == "cosine" else '^')
    color = '#e74c3c' if r["schedule"] == "constant" else ('#3498db' if r["schedule"] == "cosine" else '#2ecc71')
    ax2.scatter(r["lr"], r["success"], s=150, marker=marker, c=color, alpha=0.7, edgecolors='black')

ax2.set_xscale('log')
ax2.set_xlabel("Learning Rate (log scale)")
ax2.set_ylabel("Success Rate (%)")
ax2.set_title("Success Rate vs Learning Rate")
ax2.set_ylim(75, 95)
ax2.grid(True, alpha=0.3)

# Legend
from matplotlib.lines import Line2D
legend_elements = [
    Line2D([0], [0], marker='o', color='w', markerfacecolor='#e74c3c', markersize=10, label='Constant'),
    Line2D([0], [0], marker='s', color='w', markerfacecolor='#3498db', markersize=10, label='Cosine'),
    Line2D([0], [0], marker='^', color='w', markerfacecolor='#2ecc71', markersize=10, label='Plateau')
]
ax2.legend(handles=legend_elements)

# 3. Validation Loss vs Success Rate
ax3 = fig.add_subplot(2, 2, 3)
val_losses = [r["val_loss"] for r in results]
successes = [r["success"] for r in results]
schedules = [r["schedule"] for r in results]

for r in results:
    marker = 'o' if r["schedule"] == "constant" else ('s' if r["schedule"] == "cosine" else '^')
    color = '#e74c3c' if r["schedule"] == "constant" else ('#3498db' if r["schedule"] == "cosine" else '#2ecc71')
    ax3.scatter(r["val_loss"], r["success"], s=150, marker=marker, c=color, alpha=0.7, edgecolors='black')

ax3.set_xlabel("Best Validation Loss")
ax3.set_ylabel("Success Rate (%)")
ax3.set_title("Success Rate vs Validation Loss")
ax3.grid(True, alpha=0.3)

# Add correlation line
z = np.polyfit(val_losses, successes, 1)
p = np.poly1d(z)
x_line = np.linspace(min(val_losses), max(val_losses), 100)
ax3.plot(x_line, p(x_line), "r--", alpha=0.5, label=f'Trend (r={np.corrcoef(val_losses, successes)[0,1]:.2f})')
ax3.legend()

# 4. Grouped bar chart by schedule type
ax4 = fig.add_subplot(2, 2, 4)

# Group by schedule
schedule_groups = {"constant": [], "cosine": [], "plateau": []}
for r in results:
    schedule_groups[r["schedule"]].append(r["success"])

schedules_list = ["constant", "cosine", "plateau"]
means = [np.mean(schedule_groups[s]) for s in schedules_list]
stds = [np.std(schedule_groups[s]) for s in schedules_list]
maxs = [max(schedule_groups[s]) for s in schedules_list]
mins = [min(schedule_groups[s]) for s in schedules_list]

x = np.arange(len(schedules_list))
width = 0.6

bars = ax4.bar(x, means, width, yerr=stds, capsize=5,
               color=['#e74c3c', '#3498db', '#2ecc71'], alpha=0.7)

# Add individual points
for i, sched in enumerate(schedules_list):
    for val in schedule_groups[sched]:
        ax4.scatter(i + np.random.uniform(-0.1, 0.1), val, c='black', s=50, alpha=0.6, zorder=5)

ax4.set_xticks(x)
ax4.set_xticklabels(['Constant', 'Cosine', 'Plateau'])
ax4.set_ylabel("Success Rate (%)")
ax4.set_title("Success Rate by Schedule Type\n(bars=mean, dots=individual runs)")
ax4.set_ylim(70, 100)

# Add mean labels
for bar, mean in zip(bars, means):
    ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2, f'{mean:.1f}%',
             ha='center', fontsize=10, fontweight='bold')

plt.tight_layout()
plt.savefig('src/navigation/imitation/forest/experiments/lr_experiment/lr_experiment_analysis.png', dpi=150, bbox_inches='tight')
plt.savefig('data/navigation/imitation/evaluation/forest_trajectory/a_star/lr_experiment/lr_experiment_analysis.png', dpi=150, bbox_inches='tight')
print("Saved: lr_experiment_analysis.png")

# Also create a summary table
print("\n" + "="*80)
print("LEARNING RATE EXPERIMENT SUMMARY")
print("="*80)
print(f"\n{'Config':<25} {'LR':<10} {'Schedule':<12} {'Warmup':<8} {'Success':<10} {'Val Loss':<10}")
print("-"*80)
for r in results_sorted:
    print(f"{r['name']:<25} {r['lr']:<10} {r['schedule']:<12} {r['warmup']:<8} {r['success']:<10.1f} {r['val_loss']:<10.4f}")

print("\n" + "="*80)
print("KEY FINDINGS")
print("="*80)
print(f"\nBest configuration: {results_sorted[0]['name']} with {results_sorted[0]['success']:.1f}% success")
print(f"Worst configuration: {results_sorted[-1]['name']} with {results_sorted[-1]['success']:.1f}% success")
print(f"\nBy schedule type:")
for sched in schedules_list:
    vals = schedule_groups[sched]
    print(f"  {sched.capitalize()}: mean={np.mean(vals):.1f}%, best={max(vals):.1f}%, worst={min(vals):.1f}%")

# Correlation analysis
corr = np.corrcoef(val_losses, successes)[0, 1]
print(f"\nCorrelation between validation loss and success rate: {corr:.3f}")
