#!/usr/bin/env python3
"""
Analyze and visualize PIL Control architecture experiment results (V3).

Reads training_summary.json files and evaluation results to generate
comparison plots for different network architectures.

Usage:
    python analyze_arch_results.py
    python analyze_arch_results.py --training-dir /custom/path --eval-dir /custom/eval/path
"""

import json
import os
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import argparse

# Architecture configurations
ARCH_CONFIGS = {
    "256,128,64": {"name": "Smaller", "params": "~43K", "color": "#3498db"},
    "512,256,128": {"name": "Baseline", "params": "~172K", "color": "#2ecc71"},
    "1024,512,256": {"name": "Wider", "params": "~530K", "color": "#e74c3c"},
    "512,512,256,128": {"name": "Deeper", "params": "~400K", "color": "#9b59b6"},
}


def load_results(training_dir, eval_dir):
    """Load training and evaluation results from directories."""
    training_dir = Path(training_dir)
    eval_dir = Path(eval_dir)

    results = []

    if not training_dir.exists():
        print(f"Warning: Training directory not found: {training_dir}")
        return results

    # Find all training runs
    for run_dir in sorted(training_dir.glob("bc_training_*")):
        summary_path = run_dir / "training_summary.json"
        if not summary_path.exists():
            continue

        with open(summary_path) as f:
            summary = json.load(f)

        # Extract config info
        train_config = summary.get("training_config", {})
        train_results = summary.get("training_results", {})
        network_config = summary.get("network_config", {})

        # Get hidden sizes from network_config (stored as list)
        hidden_layer_sizes = network_config.get("hidden_layer_sizes", [])
        hidden_sizes = ",".join(str(x) for x in hidden_layer_sizes) if hidden_layer_sizes else ""

        val_loss = train_results.get("best_val_loss", None)
        best_step = train_results.get("best_step", None)

        # Match to known architecture
        arch_info = ARCH_CONFIGS.get(hidden_sizes, {})
        if not arch_info:
            continue

        result = {
            "name": arch_info.get("name", hidden_sizes),
            "hidden_sizes": hidden_sizes,
            "params": arch_info.get("params", "?"),
            "color": arch_info.get("color", "#666666"),
            "run_name": run_dir.name,
            "val_loss": val_loss,
            "best_step": best_step,
            "success": None,
            "collision": None,
            "conditions": {},
        }

        # Try to load evaluation results from V3 eval pipeline
        eval_run_dir = eval_dir / run_dir.name

        # Check for a single flat metrics.json first
        metrics_path = eval_run_dir / "metrics.json"
        if metrics_path.exists():
            with open(metrics_path) as f:
                metrics_data = json.load(f)
            # Handle both flat and nested JSON formats
            m = metrics_data.get("metrics", metrics_data)
            result["success"] = m.get("success_rate", 0) * 100
            result["collision"] = m.get("collision_rate", 0) * 100
        else:
            # Load all nested metrics.json files (multi-condition eval)
            for candidate in sorted(eval_run_dir.glob("**/metrics.json")):
                rel = candidate.relative_to(eval_run_dir)
                # Condition name = parent dirs, e.g. "room_size/room_30x30" or "intensity_0_04"
                condition_name = str(rel.parent)
                with open(candidate) as f:
                    metrics_data = json.load(f)
                m = metrics_data.get("metrics", metrics_data)
                result["conditions"][condition_name] = {
                    "success_rate": m.get("success_rate", 0),
                    "collision_rate": m.get("collision_rate", 0),
                }

            # Compute aggregate success/collision as mean across conditions (as %)
            if result["conditions"]:
                all_success = [v["success_rate"] * 100 for v in result["conditions"].values()]
                all_collision = [v["collision_rate"] * 100 for v in result["conditions"].values()]
                result["success"] = np.mean(all_success)
                result["collision"] = np.mean(all_collision)

        results.append(result)

    return results


def plot_results(results, output_dir):
    """Generate analysis plots."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not results:
        print("No results to plot!")
        return

    # Sort by success rate (or val_loss if no success data)
    if any(r["success"] is not None for r in results):
        results_sorted = sorted(results, key=lambda x: x["success"] or 0, reverse=True)
    else:
        results_sorted = sorted(results, key=lambda x: x["val_loss"] or float('inf'))

    # Check if we have per-condition data
    has_conditions = any(r.get("conditions") for r in results)

    # Create figure with subplots - use 3x2 grid if we have conditions, else 2x2
    if has_conditions:
        fig = plt.figure(figsize=(22, 22))
        fig.suptitle("PIL Control - Architecture Experiment Analysis (V3)", fontsize=18, fontweight='bold', y=0.98)
    else:
        fig = plt.figure(figsize=(18, 14))
        fig.suptitle("PIL Control - Architecture Experiment Analysis (V3)", fontsize=18, fontweight='bold', y=0.98)

    # Grid layout: 3x2 if conditions, else 2x2
    nrows = 3 if has_conditions else 2

    # 1. Success rate comparison (horizontal bar)
    ax1 = fig.add_subplot(nrows, 2, 1)
    names = [f"{r['name']}\n({r['params']})" for r in results_sorted]
    colors = [r["color"] for r in results_sorted]

    if any(r["success"] is not None for r in results_sorted):
        values = [r["success"] or 0 for r in results_sorted]
        bars = ax1.barh(names, values, color=colors, height=0.6)
        ax1.set_xlabel("Success Rate (%)", fontsize=12)
        ax1.set_title("Success Rate by Architecture (sorted)", fontsize=14, fontweight='bold')
        ax1.set_xlim(0, 100)
        ax1.tick_params(axis='y', labelsize=11)
        for bar, val in zip(bars, values):
            if val > 0:
                ax1.text(val + 1, bar.get_y() + bar.get_height()/2, f'{val:.1f}%',
                        va='center', fontsize=12, fontweight='bold')
    else:
        values = [r["val_loss"] or 0 for r in results_sorted]
        bars = ax1.barh(names, values, color=colors, height=0.6)
        ax1.set_xlabel("Validation Loss", fontsize=12)
        ax1.set_title("Validation Loss by Architecture", fontsize=14, fontweight='bold')

    ax1.grid(True, alpha=0.3, axis='x')

    # 2. Parameters vs Success Rate (scatter)
    ax2 = fig.add_subplot(nrows, 2, 2)

    # Extract parameter counts (approximate)
    param_map = {"~43K": 43, "~172K": 172, "~400K": 400, "~530K": 530}

    for r in results:
        if r["success"] is not None:
            params = param_map.get(r["params"], 100)
            ax2.scatter(params, r["success"], s=300, c=r["color"],
                       edgecolors='black', linewidth=2, alpha=0.8)
            ax2.annotate(r["name"], (params, r["success"]),
                        textcoords="offset points", xytext=(10, 5), fontsize=11)

    ax2.set_xlabel("Parameters (thousands)", fontsize=12)
    ax2.set_ylabel("Success Rate (%)", fontsize=12)
    ax2.set_title("Success Rate vs Model Size", fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.tick_params(labelsize=11)

    # 3. Validation Loss vs Success Rate
    ax3 = fig.add_subplot(nrows, 2, 3)
    results_with_both = [r for r in results if r["val_loss"] and r["success"]]

    if results_with_both:
        for r in results_with_both:
            ax3.scatter(r["val_loss"], r["success"], s=300, c=r["color"],
                       edgecolors='black', linewidth=2, alpha=0.8)
            ax3.annotate(f"{r['name']}\n({r['params']})", (r["val_loss"], r["success"]),
                        textcoords="offset points", xytext=(8, 0), fontsize=10)

        ax3.set_xlabel("Best Validation Loss", fontsize=12)
        ax3.set_ylabel("Success Rate (%)", fontsize=12)
        ax3.set_title("Success Rate vs Validation Loss", fontsize=14, fontweight='bold')
        ax3.grid(True, alpha=0.3)
        ax3.tick_params(labelsize=11)

        # Add correlation line if enough data
        if len(results_with_both) > 2:
            val_losses = [r["val_loss"] for r in results_with_both]
            successes = [r["success"] for r in results_with_both]
            z = np.polyfit(val_losses, successes, 1)
            p = np.poly1d(z)
            x_line = np.linspace(min(val_losses), max(val_losses), 100)
            corr = np.corrcoef(val_losses, successes)[0, 1]
            ax3.plot(x_line, p(x_line), "r--", alpha=0.5, linewidth=2,
                    label=f'Trend (r={corr:.2f})')
            ax3.legend(fontsize=11)
    else:
        ax3.text(0.5, 0.5, "Evaluation data not available\nRun evaluation first",
                ha='center', va='center', transform=ax3.transAxes, fontsize=14)
        ax3.set_title("Success Rate vs Validation Loss", fontsize=14, fontweight='bold')

    # 4. Collision rate comparison
    ax4 = fig.add_subplot(nrows, 2, 4)

    if any(r["collision"] is not None for r in results_sorted):
        collision_values = [r["collision"] or 0 for r in results_sorted]
        success_values = [r["success"] or 0 for r in results_sorted]

        x = np.arange(len(names))
        width = 0.35

        bars1 = ax4.bar(x - width/2, success_values, width, label='Success',
                       color=[r["color"] for r in results_sorted], alpha=0.8)
        bars2 = ax4.bar(x + width/2, collision_values, width, label='Collision',
                       color=[r["color"] for r in results_sorted], alpha=0.4)

        ax4.set_xticks(x)
        ax4.set_xticklabels([r["name"] for r in results_sorted], fontsize=11)
        ax4.set_ylabel("Rate (%)", fontsize=12)
        ax4.set_title("Success vs Collision Rate by Architecture", fontsize=14, fontweight='bold')
        ax4.legend(fontsize=11)
        ax4.grid(True, alpha=0.3, axis='y')
        ax4.tick_params(labelsize=11)

        # Add value labels
        for bar, val in zip(bars1, success_values):
            ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                    f'{val:.0f}%', ha='center', fontsize=9, fontweight='bold')
    else:
        ax4.text(0.5, 0.5, "Evaluation data not available\nRun evaluation first",
                ha='center', va='center', transform=ax4.transAxes, fontsize=14)
        ax4.set_title("Success vs Collision Rate", fontsize=14, fontweight='bold')

    # 5. Per-condition heatmap (if we have multi-condition data)
    if has_conditions:
        ax5 = fig.add_subplot(nrows, 2, (5, 6))  # Span both columns

        # Collect all condition names across all results
        all_conditions = set()
        for r in results_sorted:
            all_conditions.update(r.get("conditions", {}).keys())

        if all_conditions:
            # Sort conditions: room sizes first, then densities
            room_conditions = sorted([c for c in all_conditions if c.startswith("room_size")])
            density_conditions = sorted([c for c in all_conditions if c.startswith("intensity")])
            condition_order = room_conditions + density_conditions

            # Build heatmap data
            model_names = [f"{r['name']} ({r['params']})" for r in results_sorted]
            heatmap_data = np.full((len(results_sorted), len(condition_order)), np.nan)

            for i, r in enumerate(results_sorted):
                for j, cond in enumerate(condition_order):
                    if cond in r.get("conditions", {}):
                        heatmap_data[i, j] = r["conditions"][cond]["success_rate"] * 100

            # Create short column labels
            col_labels = []
            for c in condition_order:
                if "room_" in c:
                    col_labels.append(c.split("/")[-1].replace("room_", ""))
                elif "intensity" in c:
                    val = c.replace("intensity_", "").replace("_", ".")
                    col_labels.append(f"d={val}")
                else:
                    col_labels.append(c)

            im = ax5.imshow(heatmap_data, aspect='auto', cmap='RdYlGn', vmin=0, vmax=100)
            ax5.set_xticks(range(len(col_labels)))
            ax5.set_xticklabels(col_labels, fontsize=11, fontweight='bold')
            ax5.set_yticks(range(len(model_names)))
            ax5.set_yticklabels(model_names, fontsize=11)
            ax5.set_title("Success Rate by Condition (%)", fontsize=14, fontweight='bold')

            # Add text annotations
            for i in range(len(results_sorted)):
                for j in range(len(condition_order)):
                    val = heatmap_data[i, j]
                    if not np.isnan(val):
                        text_color = 'white' if val < 40 or val > 85 else 'black'
                        ax5.text(j, i, f'{val:.1f}', ha='center', va='center',
                                fontsize=11, fontweight='bold', color=text_color)

            fig.colorbar(im, ax=ax5, label='Success Rate (%)', shrink=0.8)

    plt.tight_layout(rect=[0, 0, 1, 0.96])

    # Save plot
    output_path = output_dir / "arch_experiment_analysis.png"
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Saved: {output_path}")

    # Print summary table
    print("\n" + "="*130)
    print("PIL CONTROL - ARCHITECTURE EXPERIMENT SUMMARY (V3)")
    print("="*130)

    # Collect condition columns for the table
    all_conditions = set()
    for r in results_sorted:
        all_conditions.update(r.get("conditions", {}).keys())

    room_conditions = sorted([c for c in all_conditions if c.startswith("room_size")])
    density_conditions = sorted([c for c in all_conditions if c.startswith("intensity")])
    condition_order = room_conditions + density_conditions

    if condition_order:
        # Short column headers
        cond_headers = []
        for c in condition_order:
            if "room_" in c:
                cond_headers.append(c.split("/")[-1].replace("room_", ""))
            elif "intensity" in c:
                val = c.replace("intensity_", "").replace("_", ".")
                cond_headers.append(f"d={val}")
            else:
                cond_headers.append(c[:10])

        header_parts = [f"{'Architecture':<15}", f"{'Hidden Sizes':<20}", f"{'Params':<10}", f"{'ValLoss':<10}", f"{'Avg%':<8}"]
        header_parts += [f"{h:>8}" for h in cond_headers]
        print(f"\n{''.join(header_parts)}")
        print("-"*130)

        for r in results_sorted:
            val_loss_str = f"{r['val_loss']:.4f}" if r['val_loss'] else "N/A"
            success_str = f"{r['success']:.1f}" if r['success'] is not None else "N/A"
            parts = [f"{r['name']:<15}", f"{r['hidden_sizes']:<20}", f"{r['params']:<10}", f"{val_loss_str:<10}", f"{success_str:>5}%  "]
            for cond in condition_order:
                cond_data = r.get("conditions", {}).get(cond)
                if cond_data:
                    parts.append(f"{cond_data['success_rate']*100:>7.1f}%")
                else:
                    parts.append(f"{'N/A':>8}")
            print("".join(parts))
    else:
        # Fallback: no conditions, simple table
        print(f"\n{'Architecture':<15} {'Hidden Sizes':<20} {'Params':<10} {'Val Loss':<12} {'Success':<10} {'Collision':<10}")
        print("-"*95)
        for r in results_sorted:
            val_loss_str = f"{r['val_loss']:.6f}" if r['val_loss'] else "N/A"
            success_str = f"{r['success']:.1f}%" if r['success'] is not None else "N/A"
            collision_str = f"{r['collision']:.1f}%" if r['collision'] is not None else "N/A"
            print(f"{r['name']:<15} {r['hidden_sizes']:<20} {r['params']:<10} {val_loss_str:<12} {success_str:<10} {collision_str:<10}")

    if results_sorted and results_sorted[0]["success"] is not None:
        best = results_sorted[0]
        print(f"\nBest architecture: {best['name']} ({best['params']}) with {best['success']:.1f}% avg success")


def main():
    parser = argparse.ArgumentParser(description="Analyze PIL Control architecture experiment results (V3)")
    parser.add_argument("--training-dir", type=str,
                       default="data/navigation/imitation/evaluation/forest/pil_control/architecture_experiment",
                       help="Directory containing training results")
    parser.add_argument("--eval-dir", type=str,
                       default="data/navigation/imitation/evaluation/forest/pil_control/architecture_experiment/eval",
                       help="Directory containing evaluation results")
    parser.add_argument("--output-dir", type=str,
                       default="src/navigation/imitation/forest/experiments/pil_control/architecture_experiment",
                       help="Directory to save analysis plots")

    args = parser.parse_args()

    print("Loading results...")
    results = load_results(args.training_dir, args.eval_dir)
    print(f"Found {len(results)} training runs")

    plot_results(results, args.output_dir)


if __name__ == "__main__":
    main()
