#!/usr/bin/env python3
"""
Plot validation loss curves for PIL Control architecture experiment (V3).

Loads training_summary.json from each experiment run and generates
comparison plots showing how different architectures affect convergence.

Usage:
    python plot_validation_curves.py
    python plot_validation_curves.py --output-dir ./custom_output
"""

import json
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import argparse

# Architecture configurations
ARCH_CONFIGS = {
    "256,128,64": {"name": "Smaller (~43K)", "color": "#3498db"},
    "512,256,128": {"name": "Baseline (~172K)", "color": "#2ecc71"},
    "1024,512,256": {"name": "Wider (~530K)", "color": "#e74c3c"},
    "512,512,256,128": {"name": "Deeper (~400K)", "color": "#9b59b6"},
}

# Base directory for training results
BASE_DIR = Path("data/navigation/imitation/evaluation/forest/pil_control/architecture_experiment")


def find_training_dirs():
    """Find training directories matching architecture experiment configs."""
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

        # Match by hidden_sizes (stored in network_config as list)
        network_config = summary.get("network_config", {})
        hidden_layer_sizes = network_config.get("hidden_layer_sizes", [])
        hidden_sizes = ",".join(str(x) for x in hidden_layer_sizes) if hidden_layer_sizes else ""

        if hidden_sizes in ARCH_CONFIGS:
            results[hidden_sizes] = summary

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
    fig.suptitle("PIL Control - Architecture Experiment Validation Curves (V3)", fontsize=14, fontweight="bold")

    # Linear scale
    ax1 = axes[0]
    for hidden_sizes, config in ARCH_CONFIGS.items():
        if hidden_sizes in results:
            history = results[hidden_sizes].get("training_history", {})
            steps = history.get("step", [])
            val_loss = history.get("val_loss", [])
            if steps and val_loss:
                ax1.plot(steps, val_loss, label=config["name"], color=config["color"], linewidth=2)

    ax1.set_xlabel("Training Step", fontsize=12)
    ax1.set_ylabel("Validation Loss (MSE)", fontsize=12)
    ax1.set_title("Linear Scale", fontsize=12)
    ax1.legend(loc="upper right", fontsize=10)
    ax1.grid(True, alpha=0.3)
    ax1.tick_params(labelsize=10)

    # Log scale
    ax2 = axes[1]
    for hidden_sizes, config in ARCH_CONFIGS.items():
        if hidden_sizes in results:
            history = results[hidden_sizes].get("training_history", {})
            steps = history.get("step", [])
            val_loss = history.get("val_loss", [])
            if steps and val_loss:
                ax2.plot(steps, val_loss, label=config["name"], color=config["color"], linewidth=2)

    ax2.set_xlabel("Training Step", fontsize=12)
    ax2.set_ylabel("Validation Loss (MSE, log scale)", fontsize=12)
    ax2.set_yscale("log")
    ax2.set_title("Log Scale", fontsize=12)
    ax2.legend(loc="upper right", fontsize=10)
    ax2.grid(True, alpha=0.3, which="both")
    ax2.tick_params(labelsize=10)

    plt.tight_layout()
    plt.savefig(output_dir / "arch_validation_curves.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_dir / 'arch_validation_curves.png'}")

    # Plot 2: Convergence comparison (bar charts)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("PIL Control - Architecture Convergence Analysis (V3)", fontsize=14, fontweight="bold")

    # Best validation loss comparison
    ax1 = axes[0]
    names = []
    best_losses = []
    colors = []

    for hidden_sizes, config in ARCH_CONFIGS.items():
        if hidden_sizes in results:
            training_results = results[hidden_sizes].get("training_results", {})
            best_loss = training_results.get("best_val_loss", None)
            if best_loss is not None:
                names.append(config["name"])
                best_losses.append(best_loss)
                colors.append(config["color"])

    if names:
        bars = ax1.bar(range(len(names)), best_losses, color=colors)
        ax1.set_xticks(range(len(names)))
        ax1.set_xticklabels(names, fontsize=10, rotation=15, ha='right')
        ax1.set_ylabel("Best Validation Loss", fontsize=12)
        ax1.set_title("Best Validation Loss by Architecture", fontsize=12)
        ax1.grid(True, alpha=0.3, axis="y")

        # Add value labels
        for bar, val in zip(bars, best_losses):
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                    f"{val:.5f}", ha="center", va="bottom", fontsize=9)

    # Training steps to best (early stopping analysis)
    ax2 = axes[1]
    names = []
    best_steps = []
    actual_steps = []
    colors = []

    for hidden_sizes, config in ARCH_CONFIGS.items():
        if hidden_sizes in results:
            training_results = results[hidden_sizes].get("training_results", {})
            best_step = training_results.get("best_step", 0)
            actual_step = training_results.get("actual_steps_trained", 0)
            if best_step > 0:
                names.append(config["name"])
                best_steps.append(best_step)
                actual_steps.append(actual_step)
                colors.append(config["color"])

    if names:
        x = np.arange(len(names))
        width = 0.35
        bars1 = ax2.bar(x - width/2, best_steps, width, label="Best Step", color=colors, alpha=0.8)
        bars2 = ax2.bar(x + width/2, actual_steps, width, label="Actual Steps", color=colors, alpha=0.4)

        ax2.set_xticks(x)
        ax2.set_xticklabels(names, fontsize=10, rotation=15, ha='right')
        ax2.set_ylabel("Training Steps", fontsize=12)
        ax2.set_title("Training Steps Analysis (Early Stopping)", fontsize=12)
        ax2.legend()
        ax2.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig(output_dir / "arch_convergence_analysis.png", dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_dir / 'arch_convergence_analysis.png'}")


def main():
    parser = argparse.ArgumentParser(description="Plot PIL Control architecture experiment validation curves (V3)")
    parser.add_argument("--output-dir", type=str,
                       default="src/navigation/imitation/forest/experiments/pil_control/architecture_experiment",
                       help="Output directory for plots")
    args = parser.parse_args()

    print("Loading training results...")
    results = find_training_dirs()

    print(f"Found {len(results)} experiment results:")
    for hidden_sizes in results:
        config = ARCH_CONFIGS.get(hidden_sizes, {})
        training_results = results[hidden_sizes].get("training_results", {})
        best_loss = training_results.get('best_val_loss', None)
        loss_str = f"{best_loss:.6f}" if best_loss else "N/A"
        print(f"  - {config.get('name', hidden_sizes)}: best_loss={loss_str}")

    print("\nGenerating plots...")
    plot_validation_curves(results, args.output_dir)

    print("\nDone!")


if __name__ == "__main__":
    main()
