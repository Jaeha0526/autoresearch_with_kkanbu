#!/usr/bin/env python3
"""
Plot task performance vs LR configuration.

Loads evaluation results from each LR experiment and generates
comparison plots showing success rate, collision rate, and validation loss.

Usage:
    python plot_performance_vs_lr.py
    python plot_performance_vs_lr.py --output-dir ./custom_output
"""

import json
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import argparse

# LR experiment configurations
LR_CONFIGS = [
    {"name": "lr_1e4_constant", "label": "1e-4\n(const)", "color": "#1f77b4", "lr": 0.0001},
    {"name": "lr_1e3_constant", "label": "1e-3\n(const)", "color": "#ff7f0e", "lr": 0.001},
    {"name": "lr_3e3_constant", "label": "3e-3\n(const)", "color": "#2ca02c", "lr": 0.003},
    {"name": "lr_1e3_cosine_w1k", "label": "1e-3\n(cos,1k)", "color": "#d62728", "lr": 0.001},
    {"name": "lr_3e3_cosine_w2k", "label": "3e-3\n(cos,2k)", "color": "#9467bd", "lr": 0.003},
    {"name": "lr_1e3_cosine_w5k", "label": "1e-3\n(cos,5k)", "color": "#8c564b", "lr": 0.001},
]

# Base directories
TRAINING_BASE_DIR = Path("data/navigation/imitation/training/forest_trajectory/a_star/lr_experiment")
EVAL_BASE_DIR = Path("data/navigation/imitation/evaluation/forest_trajectory/a_star/lr_experiment")


def find_results():
    """Find training and evaluation results for each LR config."""
    results = {}

    for config in LR_CONFIGS:
        config_name = config["name"]
        results[config_name] = {
            "config": config,
            "training": None,
            "evaluation": None
        }

        # Find training results
        if TRAINING_BASE_DIR.exists():
            for train_dir in TRAINING_BASE_DIR.glob("bc_trajectory_training_*"):
                summary_path = train_dir / "training_summary.json"
                if summary_path.exists():
                    with open(summary_path) as f:
                        summary = json.load(f)

                    train_config = summary.get("training_config", {})
                    lr = train_config.get("learning_rate", 0)
                    schedule = train_config.get("lr_schedule", "constant")
                    warmup = train_config.get("warmup_steps", 0)

                    # Match config
                    if _matches_config(config_name, lr, schedule, warmup):
                        results[config_name]["training"] = summary

        # Find evaluation results
        eval_dir = EVAL_BASE_DIR / f"eval_{config_name}"
        if eval_dir.exists():
            for eval_run in eval_dir.glob("forest_eval_trajectory_*"):
                eval_path = eval_run / "evaluation_results.json"
                if eval_path.exists():
                    with open(eval_path) as f:
                        results[config_name]["evaluation"] = json.load(f)
                    break

    return results


def _matches_config(config_name, lr, schedule, warmup):
    """Check if training config matches expected LR config."""
    if config_name == "lr_1e4_constant":
        return lr == 0.0001 and schedule == "constant"
    elif config_name == "lr_1e3_constant":
        return lr == 0.001 and schedule == "constant" and warmup == 0
    elif config_name == "lr_3e3_constant":
        return lr == 0.003 and schedule == "constant"
    elif config_name == "lr_1e3_cosine_w1k":
        return lr == 0.001 and schedule == "cosine" and warmup == 1000
    elif config_name == "lr_3e3_cosine_w2k":
        return lr == 0.003 and schedule == "cosine" and warmup == 2000
    elif config_name == "lr_1e3_cosine_w5k":
        return lr == 0.001 and schedule == "cosine" and warmup == 5000
    return False


def plot_performance_comparison(results, output_dir):
    """Generate performance comparison plots."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Collect data for plotting
    names = []
    labels = []
    colors = []
    success_rates = []
    collision_rates = []
    val_losses = []

    for config in LR_CONFIGS:
        config_name = config["name"]
        if config_name in results:
            data = results[config_name]

            # Get success/collision from evaluation
            if data["evaluation"]:
                metrics = data["evaluation"].get("metrics", {})
                success_rate = metrics.get("success_rate", None)
                collision_rate = metrics.get("collision_rate", None)
            else:
                success_rate = None
                collision_rate = None

            # Get val loss from training
            if data["training"]:
                training_results = data["training"].get("training_results", {})
                val_loss = training_results.get("best_val_loss", None)
            else:
                val_loss = None

            names.append(config_name)
            labels.append(config["label"])
            colors.append(config["color"])
            success_rates.append(success_rate)
            collision_rates.append(collision_rate)
            val_losses.append(val_loss)

    # Plot 1: Success rate and collision rate comparison
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Success rate
    ax1 = axes[0]
    valid_success = [(l, s, c) for l, s, c in zip(labels, success_rates, colors) if s is not None]
    if valid_success:
        ls, ss, cs = zip(*valid_success)
        bars = ax1.bar(range(len(ls)), ss, color=cs)
        ax1.set_xticks(range(len(ls)))
        ax1.set_xticklabels(ls, fontsize=9)
        ax1.set_ylabel("Success Rate (%)", fontsize=12)
        ax1.set_title("Success Rate by LR Config", fontsize=14, fontweight="bold")
        ax1.set_ylim(0, 100)
        ax1.grid(True, alpha=0.3, axis="y")

        for bar, val in zip(bars, ss):
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                    f"{val:.1f}%", ha="center", va="bottom", fontsize=9)
    else:
        ax1.text(0.5, 0.5, "No evaluation data", ha="center", va="center", transform=ax1.transAxes)
        ax1.set_title("Success Rate by LR Config", fontsize=14, fontweight="bold")

    # Collision rate
    ax2 = axes[1]
    valid_collision = [(l, c, col) for l, c, col in zip(labels, collision_rates, colors) if c is not None]
    if valid_collision:
        lc, cc, colc = zip(*valid_collision)
        bars = ax2.bar(range(len(lc)), cc, color=colc)
        ax2.set_xticks(range(len(lc)))
        ax2.set_xticklabels(lc, fontsize=9)
        ax2.set_ylabel("Collision Rate (%)", fontsize=12)
        ax2.set_title("Collision Rate by LR Config", fontsize=14, fontweight="bold")
        ax2.set_ylim(0, 100)
        ax2.grid(True, alpha=0.3, axis="y")

        for bar, val in zip(bars, cc):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                    f"{val:.1f}%", ha="center", va="bottom", fontsize=9)
    else:
        ax2.text(0.5, 0.5, "No evaluation data", ha="center", va="center", transform=ax2.transAxes)
        ax2.set_title("Collision Rate by LR Config", fontsize=14, fontweight="bold")

    # Validation loss
    ax3 = axes[2]
    valid_val = [(l, v, c) for l, v, c in zip(labels, val_losses, colors) if v is not None]
    if valid_val:
        lv, vv, cv = zip(*valid_val)
        bars = ax3.bar(range(len(lv)), vv, color=cv)
        ax3.set_xticks(range(len(lv)))
        ax3.set_xticklabels(lv, fontsize=9)
        ax3.set_ylabel("Best Validation Loss", fontsize=12)
        ax3.set_title("Validation Loss by LR Config", fontsize=14, fontweight="bold")
        ax3.grid(True, alpha=0.3, axis="y")

        for bar, val in zip(bars, vv):
            ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                    f"{val:.4f}", ha="center", va="bottom", fontsize=8)
    else:
        ax3.text(0.5, 0.5, "No training data", ha="center", va="center", transform=ax3.transAxes)
        ax3.set_title("Validation Loss by LR Config", fontsize=14, fontweight="bold")

    plt.tight_layout()
    plt.savefig(output_dir / "performance_vs_lr.png", dpi=150)
    plt.close()
    print(f"Saved: {output_dir / 'performance_vs_lr.png'}")

    # Plot 2: Val loss vs success rate (paradox analysis)
    fig, ax = plt.subplots(figsize=(10, 8))

    valid_both = [(l, v, s, c) for l, v, s, c in zip(labels, val_losses, success_rates, colors)
                  if v is not None and s is not None]

    if valid_both:
        lb, vb, sb, cb = zip(*valid_both)

        scatter = ax.scatter(vb, sb, c=cb, s=200, edgecolors='black', linewidth=1.5)

        for i, (l, v, s) in enumerate(zip(lb, vb, sb)):
            ax.annotate(l.replace('\n', ' '), (v, s), textcoords="offset points",
                       xytext=(10, 5), fontsize=9)

        ax.set_xlabel("Best Validation Loss", fontsize=12)
        ax.set_ylabel("Success Rate (%)", fontsize=12)
        ax.set_title("Validation Loss vs Success Rate\n(The Paradox: Lower loss ≠ Better performance?)",
                    fontsize=14, fontweight="bold")
        ax.grid(True, alpha=0.3)

        # Add trend line
        if len(vb) > 2:
            z = np.polyfit(vb, sb, 1)
            p = np.poly1d(z)
            x_line = np.linspace(min(vb), max(vb), 100)
            ax.plot(x_line, p(x_line), "--", color="gray", alpha=0.5, label=f"Trend (slope={z[0]:.1f})")
            ax.legend()
    else:
        ax.text(0.5, 0.5, "Insufficient data for analysis", ha="center", va="center", transform=ax.transAxes)

    plt.tight_layout()
    plt.savefig(output_dir / "performance_scaling_analysis.png", dpi=150)
    plt.close()
    print(f"Saved: {output_dir / 'performance_scaling_analysis.png'}")


def print_results_table(results):
    """Print results as a formatted table."""
    print("\n" + "=" * 100)
    print("LR Experiment Results Summary")
    print("=" * 100)
    print(f"{'Config':<25} {'LR':<10} {'Schedule':<10} {'Val Loss':<12} {'Success':<10} {'Collision':<10}")
    print("-" * 100)

    for config in LR_CONFIGS:
        config_name = config["name"]
        if config_name in results:
            data = results[config_name]

            # Training info
            if data["training"]:
                train_config = data["training"].get("training_config", {})
                training_results = data["training"].get("training_results", {})
                lr = f"{train_config.get('learning_rate', 'N/A')}"
                schedule = train_config.get("lr_schedule", "N/A")
                val_loss = f"{training_results.get('best_val_loss', 0):.6f}"
            else:
                lr = "N/A"
                schedule = "N/A"
                val_loss = "N/A"

            # Evaluation info
            if data["evaluation"]:
                metrics = data["evaluation"].get("metrics", {})
                success = f"{metrics.get('success_rate', 0):.1f}%"
                collision = f"{metrics.get('collision_rate', 0):.1f}%"
            else:
                success = "N/A"
                collision = "N/A"

            print(f"{config_name:<25} {lr:<10} {schedule:<10} {val_loss:<12} {success:<10} {collision:<10}")

    print("=" * 100)


def main():
    parser = argparse.ArgumentParser(description="Plot LR experiment performance comparison")
    parser.add_argument("--output-dir", type=str,
                       default="src/navigation/imitation/forest/experiments/lr_experiment",
                       help="Output directory for plots")
    args = parser.parse_args()

    print("Loading results...")
    results = find_results()

    print_results_table(results)

    print("\nGenerating plots...")
    plot_performance_comparison(results, args.output_dir)

    print("\nDone!")


if __name__ == "__main__":
    main()
