#!/usr/bin/env python3
"""
Comprehensive V5 vs V3 Algorithm Comparison Script

This script generates detailed comparison plots between:
- Round5 V5 Environment: Privileged RL (506M), Pure RL (298M), Pure RL (402M)
- Round4 V3 Environment: Privileged RL, Pure RL baseline

Compares performance across:
1. Room sizes (spatial generalization)
2. Obstacle shapes (shape generalization) 
3. Baseline 30x30 performance metrics
4. Algorithm training efficiency

Output: Comprehensive comparison plots in experiment_for_paper/round5-V5-env/generalizability/comparison/
"""

import json
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path
import seaborn as sns
from typing import Dict, List, Tuple, Optional

# Set style for better plots
plt.style.use('seaborn-v0_8')

# Define distinct colors for each algorithm
ALGORITHM_COLORS = {
    'V3 Pure RL': '#1f77b4',           # Blue
    'V3 Privileged RL': '#ff7f0e',     # Orange  
    'V5 Pure RL (Extended)': '#d62728',    # Red
    'V5 Pure RL (Standard)': '#9467bd',    # Purple  
    'V5 Privileged RL': '#2ca02c'  # Green
}

# Data paths
V3_BASE = Path("experiment_for_paper/round4-V3-env/generalizability")
V5_BASE = Path("experiment_for_paper/round5-V5-env/generalizability")
OUTPUT_DIR = Path("experiment_for_paper/round5-V5-env/generalizability/comparison")

def load_metrics(metrics_path: Path) -> Optional[Dict]:
    """Load metrics from JSON file."""
    try:
        with open(metrics_path, 'r') as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError) as e:
        print(f"Warning: Could not load {metrics_path}: {e}")
        return None

def extract_success_rate(metrics: Dict) -> float:
    """Extract success rate from metrics."""
    return metrics.get('metrics', {}).get('success_rate', 0.0)

def extract_time_to_goal(metrics: Dict) -> float:
    """Extract average time to goal from metrics."""
    return metrics.get('metrics', {}).get('time_to_goal', {}).get('mean', 0.0)

def extract_collision_rate(metrics: Dict) -> float:
    """Extract collision rate from metrics."""
    return metrics.get('metrics', {}).get('collision_rate', 0.0)

def extract_fall_rate(metrics: Dict) -> float:
    """Extract fall rate from metrics."""
    return metrics.get('metrics', {}).get('fall_rate', 0.0)

def extract_path_efficiency(metrics: Dict) -> float:
    """Extract average path efficiency from metrics."""
    return metrics.get('metrics', {}).get('path_efficiency', {}).get('mean', 0.0)

def load_room_size_data() -> pd.DataFrame:
    """Load room size comparison data for all algorithms."""
    room_sizes = ['10x10', '20x20', '30x30', '40x40', '50x50']
    data = []
    
    # Algorithm configurations with generic labels for plots
    algorithms = {
        'V3 Pure RL': V3_BASE / 'pure_rl' / 'room_size',
        'V3 Privileged RL': V3_BASE / 'privileged_rl' / 'room_size', 
        'V5 Pure RL (Extended)': V5_BASE / 'pure_rl_20260409_164236' / 'room_size',
        'V5 Pure RL (Standard)': V5_BASE / 'pure_rl_20260409_025321' / 'room_size',
        'V5 Privileged RL': V5_BASE / 'privileged_rl_20260409_164235' / 'room_size',
    }
    
    for algo_name, base_path in algorithms.items():
        for room_size in room_sizes:
            metrics_path = base_path / f'room_{room_size}' / 'metrics.json'
            metrics = load_metrics(metrics_path)
            
            if metrics:
                data.append({
                    'Algorithm': algo_name,
                    'Room Size': room_size,
                    'Success Rate': extract_success_rate(metrics),
                    'Time to Goal': extract_time_to_goal(metrics),
                    'Collision Rate': extract_collision_rate(metrics),
                    'Fall Rate': extract_fall_rate(metrics),
                    'Path Efficiency': extract_path_efficiency(metrics)
                })
            else:
                print(f"Missing data: {algo_name} - {room_size}")
    
    return pd.DataFrame(data)

def load_shape_data() -> pd.DataFrame:
    """Load shape comparison data for algorithms that have it."""
    shapes = ['rectangle', 'ellipse', 'mixed']
    data = []
    
    # Only algorithms with shape evaluation data
    algorithms = {
        'V3 Pure RL': V3_BASE / 'pure_rl' / 'shape',
        'V3 Privileged RL': V3_BASE / 'privileged_rl' / 'shape',
        'V5 Pure RL (Extended)': V5_BASE / 'pure_rl_20260409_164236' / 'shape', 
        'V5 Privileged RL': V5_BASE / 'privileged_rl_20260409_164235' / 'shape',
    }
    
    for algo_name, base_path in algorithms.items():
        for shape in shapes:
            metrics_path = base_path / shape / 'metrics.json'
            metrics = load_metrics(metrics_path)
            
            if metrics:
                data.append({
                    'Algorithm': algo_name,
                    'Shape': shape,
                    'Success Rate': extract_success_rate(metrics),
                    'Collision Rate': extract_collision_rate(metrics),
                    'Time to Goal': extract_time_to_goal(metrics)
                })
    
    return pd.DataFrame(data)

def plot_room_size_comparison(df: pd.DataFrame, output_dir: Path):
    """Create comprehensive room size comparison plots."""
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('V5 vs V3 Room Size Generalization Comparison', fontsize=16, fontweight='bold')
    
    # Success Rate
    ax1 = axes[0, 0]
    for algo in df['Algorithm'].unique():
        algo_data = df[df['Algorithm'] == algo]
        color = ALGORITHM_COLORS.get(algo, '#000000')
        ax1.plot(algo_data['Room Size'], algo_data['Success Rate'] * 100, 
                marker='o', linewidth=3, markersize=8, label=algo, color=color)
    ax1.set_title('Success Rate by Room Size', fontweight='bold')
    ax1.set_ylabel('Success Rate (%)')
    ax1.set_xlabel('Room Size')
    ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(0, 100)
    
    # Time to Goal
    ax2 = axes[0, 1]
    for algo in df['Algorithm'].unique():
        algo_data = df[df['Algorithm'] == algo]
        color = ALGORITHM_COLORS.get(algo, '#000000')
        ax2.plot(algo_data['Room Size'], algo_data['Time to Goal'], 
                marker='s', linewidth=3, markersize=8, label=algo, color=color)
    ax2.set_title('Average Time to Goal', fontweight='bold')
    ax2.set_ylabel('Time to Goal (timesteps)')
    ax2.set_xlabel('Room Size')
    ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax2.grid(True, alpha=0.3)
    
    # Collision Rate
    ax3 = axes[1, 0]
    for algo in df['Algorithm'].unique():
        algo_data = df[df['Algorithm'] == algo]
        color = ALGORITHM_COLORS.get(algo, '#000000')
        ax3.plot(algo_data['Room Size'], algo_data['Collision Rate'] * 100, 
                marker='^', linewidth=3, markersize=8, label=algo, color=color)
    ax3.set_title('Collision Rate by Room Size', fontweight='bold')
    ax3.set_ylabel('Collision Rate (%)')
    ax3.set_xlabel('Room Size')
    ax3.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax3.grid(True, alpha=0.3)
    
    # Path Efficiency
    ax4 = axes[1, 1]
    for algo in df['Algorithm'].unique():
        algo_data = df[df['Algorithm'] == algo]
        color = ALGORITHM_COLORS.get(algo, '#000000')
        ax4.plot(algo_data['Room Size'], algo_data['Path Efficiency'], 
                marker='d', linewidth=3, markersize=8, label=algo, color=color)
    ax4.set_title('Path Efficiency by Room Size', fontweight='bold')
    ax4.set_ylabel('Path Efficiency')
    ax4.set_xlabel('Room Size')
    ax4.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax4.grid(True, alpha=0.3)
    ax4.set_ylim(0.7, 1.0)
    
    plt.tight_layout()
    output_path = output_dir / 'comprehensive_room_size_v5_vs_v3_comparison.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✅ Room size comparison saved to: {output_path}")
    plt.close()

def plot_shape_comparison(df: pd.DataFrame, output_dir: Path):
    """Create shape generalization comparison plots."""
    if df.empty:
        print("No shape data available for plotting")
        return
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle('V5 vs V3 Shape Generalization Comparison', fontsize=16, fontweight='bold')
    
    # Success Rate by Shape
    ax1 = axes[0]
    shape_pivot = df.pivot(index='Shape', columns='Algorithm', values='Success Rate')
    shape_pivot.plot(kind='bar', ax=ax1, width=0.8)
    ax1.set_title('Success Rate by Obstacle Shape', fontweight='bold')
    ax1.set_ylabel('Success Rate')
    ax1.set_xlabel('Obstacle Shape')
    ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax1.set_xticklabels(ax1.get_xticklabels(), rotation=45)
    ax1.grid(True, alpha=0.3)
    
    # Collision Rate by Shape
    ax2 = axes[1]
    collision_pivot = df.pivot(index='Shape', columns='Algorithm', values='Collision Rate')
    collision_pivot.plot(kind='bar', ax=ax2, width=0.8)
    ax2.set_title('Collision Rate by Obstacle Shape', fontweight='bold')
    ax2.set_ylabel('Collision Rate')
    ax2.set_xlabel('Obstacle Shape')
    ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax2.set_xticklabels(ax2.get_xticklabels(), rotation=45)
    ax2.grid(True, alpha=0.3)
    
    # Time to Goal by Shape
    ax3 = axes[2]
    time_pivot = df.pivot(index='Shape', columns='Algorithm', values='Time to Goal')
    time_pivot.plot(kind='bar', ax=ax3, width=0.8)
    ax3.set_title('Time to Goal by Obstacle Shape', fontweight='bold')
    ax3.set_ylabel('Time to Goal (timesteps)')
    ax3.set_xlabel('Obstacle Shape')
    ax3.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax3.set_xticklabels(ax3.get_xticklabels(), rotation=45)
    ax3.grid(True, alpha=0.3)
    
    plt.tight_layout()
    output_path = output_dir / 'comprehensive_shape_v5_vs_v3_comparison.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✅ Shape comparison saved to: {output_path}")
    plt.close()

def plot_baseline_performance_comparison(df: pd.DataFrame, output_dir: Path):
    """Create baseline performance comparison for 30x30 room."""
    # Filter for 30x30 room
    baseline_df = df[df['Room Size'] == '30x30'].copy()
    
    if baseline_df.empty:
        print("No 30x30 baseline data available")
        return
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('V5 vs V3 Baseline Performance (30×30 Room)', fontsize=16, fontweight='bold')
    
    metrics = ['Success Rate', 'Time to Goal', 'Collision Rate', 'Fall Rate', 'Path Efficiency']
    positions = [(0,0), (0,1), (0,2), (1,0), (1,1)]
    
    for i, metric in enumerate(metrics):
        if i < len(positions):
            ax = axes[positions[i]]
            
            # Create bar plot with distinct colors
            colors = [ALGORITHM_COLORS.get(algo, '#000000') for algo in baseline_df['Algorithm']]
            bars = ax.bar(baseline_df['Algorithm'], baseline_df[metric], color=colors)
            
            # Add value labels on bars
            for bar, value in zip(bars, baseline_df[metric]):
                height = bar.get_height()
                if metric == 'Time to Goal':
                    ax.text(bar.get_x() + bar.get_width()/2., height + max(baseline_df[metric])*0.01,
                           f'{value:.1f}', ha='center', va='bottom', fontweight='bold')
                else:
                    ax.text(bar.get_x() + bar.get_width()/2., height + max(baseline_df[metric])*0.01,
                           f'{value:.3f}', ha='center', va='bottom', fontweight='bold')
            
            ax.set_title(f'{metric} Comparison', fontweight='bold')
            ax.set_ylabel(metric)
            ax.set_xticklabels(baseline_df['Algorithm'], rotation=45, ha='right')
            ax.grid(True, alpha=0.3)
    
    # Hide the last subplot
    axes[1, 2].axis('off')
    
    plt.tight_layout()
    output_path = output_dir / 'baseline_performance_v5_vs_v3_comparison.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✅ Baseline performance comparison saved to: {output_path}")
    plt.close()

def generate_summary_table(room_df: pd.DataFrame, shape_df: pd.DataFrame, output_dir: Path):
    """Generate a summary comparison table."""
    # Get 30x30 baseline data
    baseline_df = room_df[room_df['Room Size'] == '30x30'].copy()
    
    print("\n" + "="*80)
    print("COMPREHENSIVE V5 vs V3 ALGORITHM COMPARISON SUMMARY")
    print("="*80)
    
    print("\n🏠 BASELINE PERFORMANCE (30×30 Room):")
    print("-" * 50)
    for _, row in baseline_df.iterrows():
        print(f"{row['Algorithm']:<25}: Success {row['Success Rate']:.1%}, "
              f"Time {row['Time to Goal']:.0f}s, "
              f"Collision {row['Collision Rate']:.1%}, "
              f"Fall {row['Fall Rate']:.1%}")
    
    print("\n📊 KEY FINDINGS:")
    if not baseline_df.empty:
        best_success = baseline_df.loc[baseline_df['Success Rate'].idxmax()]
        fastest = baseline_df.loc[baseline_df['Time to Goal'].idxmin()]
        safest = baseline_df.loc[baseline_df['Collision Rate'].idxmin()]
        
        print(f"• Best Success Rate: {best_success['Algorithm']} ({best_success['Success Rate']:.1%})")
        print(f"• Fastest to Goal: {fastest['Algorithm']} ({fastest['Time to Goal']:.0f} timesteps)")
        print(f"• Lowest Collision Rate: {safest['Algorithm']} ({safest['Collision Rate']:.1%})")
    
    # V3 vs V5 comparison
    v3_pure = baseline_df[baseline_df['Algorithm'] == 'V3 Pure RL']['Success Rate'].iloc[0] if not baseline_df[baseline_df['Algorithm'] == 'V3 Pure RL'].empty else 0
    v5_pure_best = baseline_df[baseline_df['Algorithm'].str.contains('V5 Pure RL')]['Success Rate'].max() if not baseline_df[baseline_df['Algorithm'].str.contains('V5 Pure RL')].empty else 0
    
    if v3_pure > 0 and v5_pure_best > 0:
        performance_diff = ((v5_pure_best - v3_pure) / v3_pure) * 100
        print(f"\n🔄 V3 → V5 ENVIRONMENT IMPACT:")
        print(f"• Pure RL Performance Change: {performance_diff:+.1f}%")
        print(f"  V3 Pure RL: {v3_pure:.1%}")
        print(f"  V5 Pure RL (Best): {v5_pure_best:.1%}")
    
    if not shape_df.empty:
        print(f"\n🔺 SHAPE GENERALIZATION:")
        print("Average success rates for non-circle obstacles:")
        for algo in shape_df['Algorithm'].unique():
            avg_success = shape_df[shape_df['Algorithm'] == algo]['Success Rate'].mean()
            print(f"• {algo}: {avg_success:.1%}")

def main():
    """Generate comprehensive V5 vs V3 comparison plots."""
    print("🚀 Generating comprehensive V5 vs V3 algorithm comparison...")
    
    # Ensure output directory exists
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # Load data
    print("📊 Loading room size data...")
    room_df = load_room_size_data()
    
    print("🔺 Loading shape generalization data...")
    shape_df = load_shape_data()
    
    if room_df.empty:
        print("❌ No room size data found. Check data paths.")
        return 1
    
    # Generate plots
    print("📈 Generating room size comparison plots...")
    plot_room_size_comparison(room_df, OUTPUT_DIR)
    
    print("🔺 Generating shape comparison plots...")
    plot_shape_comparison(shape_df, OUTPUT_DIR)
    
    print("📋 Generating baseline performance comparison...")
    plot_baseline_performance_comparison(room_df, OUTPUT_DIR)
    
    # Generate summary
    generate_summary_table(room_df, shape_df, OUTPUT_DIR)
    
    print(f"\n✅ All comparison plots generated successfully!")
    print(f"📂 Output directory: {OUTPUT_DIR}")
    print(f"📁 Generated files:")
    print(f"   • comprehensive_room_size_v5_vs_v3_comparison.png")
    print(f"   • comprehensive_shape_v5_vs_v3_comparison.png") 
    print(f"   • baseline_performance_v5_vs_v3_comparison.png")
    
    return 0

if __name__ == "__main__":
    exit_code = main()
    exit(exit_code)