#!/usr/bin/env python3
"""
Plot validation loss curves for PIL Control LR experiment (V3).

Loads training_summary.json from each experiment run and generates
comparison plots showing how different LR configurations affect convergence.

Usage:
    python plot_validation_curves.py
    python plot_validation_curves.py --output-dir ./custom_output
"""

import json
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import argparse

# LR experiment configurations (matches PIL Control configs)
LR_CONFIGS = [
    {"name": "lr_1e3_constant", "label": "LR=1e-3 (constant)", "color": "#1f77b4", "lr": 0.001, "schedule": "constant", "warmup": 0},
    {"name": "lr_1e3_cosine_w1k", "label": "LR=1e-3 (cosine, 1k)", "color": "#ff7f0e", "lr": 0.001, "schedule": "cosine", "warmup": 1000},
    {"name": "lr_3e3_constant", "label": "LR=3e-3 (constant)", "color": "#2ca02c", "lr": 0.003, "schedule": "constant", "warmup": 0},
    {"name": "lr_3e3_cosine_w2k", "label": "LR=3e-3 (cosine, 2k)", "color": "#d62728", "lr": 0.003, "schedule": "cosine", "warmup": 2000},
    {"name": "lr_5e3_cosine_w3k", "label": "LR=5e-3 (cosine, 3k)", "color": "#9467bd", "lr": 0.005, "schedule": "cosine", "warmup": 3000},
    {"name": "lr_5e3_cosine_w5k", "label": "LR=5e-3 (cosine, 5k)", "color": "#8c564b", "lr": 0.005, "schedule": "cosine", "warmup": 5000},
    {"name": "lr_1e2_cosine_w1k", "label": "LR=1e-2 (cosine, 1k)", "color": "#e377c2", "lr": 0.01, "schedule": "cosine", "warmup": 1000},
    {"name": "lr_3e3_plateau", "label": "LR=3e-3 (plateau)", "color": "#7f7f7f", "lr": 0.003, "schedule": "reduce_on_plateau", "warmup": 1000},
]

# Base directory for training results
BASE_DIR = Path("data/navigation/imitation/evaluation/forest/pil_control/lr_experiment")


def find_training_dirs():
    """Find training directories matching LR experiment configs."""
    results = {}

    if not BASE_DIR.exists():
        print(f"Warning: Base directory not found: {BASE_DIR}")
        return results

    # Search all training directories
    for train_dir in BASE_DIR.glob("bc_training_*"):
        summary_path = train_dir / "training_summary.json"
        if not summary_path.exists():
            continue

        with open(summary_path) as f:
            summary = json.load(f)

        # Match by LR, schedule, and warmup
        train_config = summary.get("training_config", {})
        lr = train_config.get("learning_rate", 0)
        schedule = train_config.get("lr_schedule", "constant")
        warmup = train_config.get("warmup_steps", 0)

        # Match to config
        for config in LR_CONFIGS:
            if (abs(lr - config["lr"]) < 1e-6 and
                schedule == config["schedule"] and
                warmup == config["warmup"]):
                results[config["name"]] = summary
                break

    return results


def plot_validation_curves(results, output_dir):
    """Generate validation loss curve comparison plots."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not results:
        print("No results found to plot!")
        return

    # Plot 1: All validation loss curves (linear and log scale)
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle("PIL Control - LR Experiment Validation Curves (V3)", fontsize=14, fontweight="bold")

    # Linear scale
    ax1 = axes[0]
    for config in LR_CONFIGS:
        name = config["name"]
        if name in results:
            history = results[name].get("training_history", {})
            steps = history.get("step", [])
            val_loss = history.get("val_loss", [])
            if steps and val_loss:
                ax1.plot(steps, val_loss, label=config["label"], color=config["color"], linewidth=1.5)

    ax1.set_xlabel("Training Step", fontsize=12)
    ax1.set_ylabel("Validation Loss (MSE)", fontsize=12)
    ax1.set_title("Linear Scale", fontsize=12)
    ax1.legend(loc="upper right", fontsize=8)
    ax1.grid(True, alpha=0.3)

    # Log scale
    ax2 = axes[1]
    for config in LR_CONFIGS:
        name = config["name"]
        if name in results:
            history = results[name].get("training_history", {})
            steps = history.get("step", [])
            val_loss = history.get("val_loss", [])
            if steps and val_loss:
                ax2.plot(steps, val_loss, label=config["label"], color=config["color"], linewidth=1.5)

    ax2.set_xlabel("Training Step", fontsize=12)
    ax2.set_ylabel("Validation Loss (MSE, log scale)", fontsize=12)
    ax2.set_yscale("log")
    ax2.set_title("Log Scale", fontsize=12)
    ax2.legend(loc="upper right", fontsize=8)
    ax2.grid(True, alpha=0.3, which="both")

    plt.tight_layout()
    plt.savefig(output_dir / "validation_loss_curves.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_dir / 'validation_loss_curves.png'}")

    # Plot 2: Convergence comparison (bar charts)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("PIL Control - LR Convergence Analysis (V3)", fontsize=14, fontweight="bold")

    # Best validation loss comparison
    ax1 = axes[0]
    names = []
    best_losses = []
    colors = []

    for config in LR_CONFIGS:
        name = config["name"]
        if name in results:
            training_results = results[name].get("training_results", {})
            best_loss = training_results.get("best_val_loss", None)
            if best_loss is not None:
                names.append(config["label"].replace(" ", "\n"))
                best_losses.append(best_loss)
                colors.append(config["color"])

    if names:
        bars = ax1.bar(range(len(names)), best_losses, color=colors)
        ax1.set_xticks(range(len(names)))
        ax1.set_xticklabels(names, fontsize=8)
        ax1.set_ylabel("Best Validation Loss", fontsize=12)
        ax1.set_title("Best Validation Loss by LR Config", fontsize=12)
        ax1.grid(True, alpha=0.3, axis="y")

        # Add value labels
        for bar, val in zip(bars, best_losses):
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                    f"{val:.4f}", ha="center", va="bottom", fontsize=7, rotation=45)

    # Training steps to best (early stopping analysis)
    ax2 = axes[1]
    names = []
    best_steps = []
    actual_steps = []
    colors = []

    for config in LR_CONFIGS:
        name = config["name"]
        if name in results:
            training_results = results[name].get("training_results", {})
            best_step = training_results.get("best_step", 0)
            actual_step = training_results.get("actual_steps_trained", 0)
            if best_step > 0:
                names.append(config["label"].replace(" ", "\n"))
                best_steps.append(best_step)
                actual_steps.append(actual_step)
                colors.append(config["color"])

    if names:
        x = np.arange(len(names))
        width = 0.35
        bars1 = ax2.bar(x - width/2, best_steps, width, label="Best Step", color=colors, alpha=0.8)
        bars2 = ax2.bar(x + width/2, actual_steps, width, label="Actual Steps", color=colors, alpha=0.4)

        ax2.set_xticks(x)
        ax2.set_xticklabels(names, fontsize=8)
        ax2.set_ylabel("Training Steps", fontsize=12)
        ax2.set_title("Training Steps Analysis (Early Stopping)", fontsize=12)
        ax2.legend()
        ax2.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig(output_dir / "validation_loss_convergence.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_dir / 'validation_loss_convergence.png'}")

    # Plot 3: LR schedule visualization
    fig, ax = plt.subplots(figsize=(12, 6))
    fig.suptitle("PIL Control - Learning Rate Schedules Comparison (V3)", fontsize=14, fontweight="bold")

    for config in LR_CONFIGS:
        name = config["name"]
        if name in results:
            history = results[name].get("training_history", {})
            steps = history.get("step", [])
            lr_values = history.get("learning_rate", [])
            if steps and lr_values:
                ax.plot(steps, lr_values, label=config["label"], color=config["color"], linewidth=1.5)

    ax.set_xlabel("Training Step", fontsize=12)
    ax.set_ylabel("Learning Rate", fontsize=12)
    ax.set_yscale("log")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.3, which="both")

    plt.tight_layout()
    plt.savefig(output_dir / "learning_rate_schedules.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_dir / 'learning_rate_schedules.png'}")


def main():
    parser = argparse.ArgumentParser(description="Plot PIL Control LR experiment validation curves (V3)")
    parser.add_argument("--output-dir", type=str,
                       default="src/navigation/imitation/forest/experiments/pil_control/lr_experiment",
                       help="Output directory for plots")
    args = parser.parse_args()

    print("Loading training results...")
    results = find_training_dirs()

    print(f"Found {len(results)} experiment results:")
    for name in results:
        config = results[name].get("training_config", {})
        training_results = results[name].get("training_results", {})
        best_loss = training_results.get('best_val_loss', None)
        loss_str = f"{best_loss:.6f}" if best_loss else "N/A"
        print(f"  - {name}: LR={config.get('learning_rate')}, "
              f"schedule={config.get('lr_schedule')}, "
              f"warmup={config.get('warmup_steps', 0)}, "
              f"best_loss={loss_str}")

    print("\nGenerating plots...")
    plot_validation_curves(results, args.output_dir)

    print("\nDone!")


if __name__ == "__main__":
    main()
