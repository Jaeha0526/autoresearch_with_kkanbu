#!/usr/bin/env python3
"""
Circle Radii Generalization Comparison Script

This script generates detailed comparison plots between V3 and V5 models
for different obstacle circle radii (0.1m, 0.5m, 1.0m).

Compares performance across:
- V3 Pure RL & Privileged RL
- V5 Pure RL (two models with different training dates)
- V5 Privileged RL

Output: Circle radii comparison plots in experiment_for_paper/round5-V5-env/generalizability/comparison/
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

def load_circle_radii_data() -> pd.DataFrame:
    """Load circle radii comparison data for all algorithms."""
    circle_radii = ['0_1', '0_5', '1']  # 0.1m, 0.5m, 1.0m
    circle_labels = ['0.1m', '0.5m', '1.0m']
    data = []
    
    # Algorithm configurations with generic labels for plots
    algorithms = {
        'V3 Pure RL': V3_BASE / 'pure_rl' / 'obstacle_size',
        'V3 Privileged RL': V3_BASE / 'privileged_rl' / 'obstacle_size', 
        'V5 Pure RL (Extended)': V5_BASE / 'pure_rl_20260409_164236' / 'obstacle_size',
        'V5 Pure RL (Standard)': V5_BASE / 'pure_rl_20260409_025321' / 'obstacle_size',
        'V5 Privileged RL': V5_BASE / 'privileged_rl_20260409_164235' / 'obstacle_size',
    }
    
    for algo_name, base_path in algorithms.items():
        for radius, label in zip(circle_radii, circle_labels):
            metrics_path = base_path / f'circle_radius_{radius}' / 'metrics.json'
            metrics = load_metrics(metrics_path)
            
            if metrics:
                data.append({
                    'Algorithm': algo_name,
                    'Circle Radius': label,
                    'Success Rate': extract_success_rate(metrics),
                    'Time to Goal': extract_time_to_goal(metrics),
                    'Collision Rate': extract_collision_rate(metrics),
                    'Fall Rate': extract_fall_rate(metrics),
                    'Path Efficiency': extract_path_efficiency(metrics)
                })
            else:
                print(f"Missing data: {algo_name} - {label}")
    
    return pd.DataFrame(data)

def plot_circle_radii_comparison(df: pd.DataFrame, output_dir: Path):
    """Create comprehensive circle radii comparison plots."""
    if df.empty:
        print("No circle radii data available for plotting")
        return
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('V5 vs V3 Circle Radii Generalization Comparison', fontsize=16, fontweight='bold')
    
    # Success Rate
    ax1 = axes[0, 0]
    for algo in df['Algorithm'].unique():
        algo_data = df[df['Algorithm'] == algo]
        color = ALGORITHM_COLORS.get(algo, '#000000')
        ax1.plot(algo_data['Circle Radius'], algo_data['Success Rate'] * 100, 
                marker='o', linewidth=3, markersize=8, label=algo, color=color)
    ax1.set_title('Success Rate by Circle Radius', fontweight='bold')
    ax1.set_ylabel('Success Rate (%)')
    ax1.set_xlabel('Circle Radius (meters)')
    ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(0, 100)
    
    # Time to Goal
    ax2 = axes[0, 1]
    for algo in df['Algorithm'].unique():
        algo_data = df[df['Algorithm'] == algo]
        color = ALGORITHM_COLORS.get(algo, '#000000')
        ax2.plot(algo_data['Circle Radius'], algo_data['Time to Goal'], 
                marker='s', linewidth=3, markersize=8, label=algo, color=color)
    ax2.set_title('Average Time to Goal', fontweight='bold')
    ax2.set_ylabel('Time to Goal (timesteps)')
    ax2.set_xlabel('Circle Radius (meters)')
    ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax2.grid(True, alpha=0.3)
    
    # Collision Rate
    ax3 = axes[1, 0]
    for algo in df['Algorithm'].unique():
        algo_data = df[df['Algorithm'] == algo]
        color = ALGORITHM_COLORS.get(algo, '#000000')
        ax3.plot(algo_data['Circle Radius'], algo_data['Collision Rate'] * 100, 
                marker='^', linewidth=3, markersize=8, label=algo, color=color)
    ax3.set_title('Collision Rate by Circle Radius', fontweight='bold')
    ax3.set_ylabel('Collision Rate (%)')
    ax3.set_xlabel('Circle Radius (meters)')
    ax3.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax3.grid(True, alpha=0.3)
    
    # Path Efficiency
    ax4 = axes[1, 1]
    for algo in df['Algorithm'].unique():
        algo_data = df[df['Algorithm'] == algo]
        color = ALGORITHM_COLORS.get(algo, '#000000')
        ax4.plot(algo_data['Circle Radius'], algo_data['Path Efficiency'], 
                marker='d', linewidth=3, markersize=8, label=algo, color=color)
    ax4.set_title('Path Efficiency by Circle Radius', fontweight='bold')
    ax4.set_ylabel('Path Efficiency')
    ax4.set_xlabel('Circle Radius (meters)')
    ax4.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax4.grid(True, alpha=0.3)
    ax4.set_ylim(0.7, 1.0)
    
    plt.tight_layout()
    output_path = output_dir / 'circle_radii_v5_vs_v3_comparison.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✅ Circle radii comparison saved to: {output_path}")
    plt.close()

def plot_circle_radii_bar_comparison(df: pd.DataFrame, output_dir: Path):
    """Create bar chart comparison for circle radii."""
    if df.empty:
        print("No circle radii data available for bar plotting")
        return
    
    fig, axes = plt.subplots(2, 2, figsize=(18, 12))
    fig.suptitle('V5 vs V3 Circle Radii Performance (Bar Comparison)', fontsize=16, fontweight='bold')
    
    metrics = ['Success Rate', 'Time to Goal', 'Collision Rate', 'Path Efficiency']
    positions = [(0,0), (0,1), (1,0), (1,1)]
    
    for i, metric in enumerate(metrics):
        ax = axes[positions[i]]
        
        # Create pivot table for bar plotting
        if metric == 'Success Rate' or metric == 'Collision Rate':
            pivot_data = df.pivot(index='Circle Radius', columns='Algorithm', values=metric) * 100
            ylabel = f'{metric} (%)'
        else:
            pivot_data = df.pivot(index='Circle Radius', columns='Algorithm', values=metric)
            if metric == 'Time to Goal':
                ylabel = f'{metric} (timesteps)'
            else:
                ylabel = metric
        
        # Plot bars with custom colors
        bar_plot = pivot_data.plot(kind='bar', ax=ax, width=0.8, rot=0)
        
        # Apply custom colors to bars
        for j, (algo, color) in enumerate(ALGORITHM_COLORS.items()):
            if algo in pivot_data.columns:
                col_idx = list(pivot_data.columns).index(algo)
                for k, bar in enumerate(bar_plot.containers[col_idx]):
                    bar.set_color(color)
        
        ax.set_title(f'{metric} by Circle Radius', fontweight='bold')
        ax.set_ylabel(ylabel)
        ax.set_xlabel('Circle Radius (meters)')
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    output_path = output_dir / 'circle_radii_bar_v5_vs_v3_comparison.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✅ Circle radii bar comparison saved to: {output_path}")
    plt.close()

def generate_circle_radii_summary(df: pd.DataFrame):
    """Generate summary statistics for circle radii comparison."""
    if df.empty:
        print("No data available for summary")
        return
    
    print("\n" + "="*80)
    print("CIRCLE RADII GENERALIZATION COMPARISON SUMMARY")
    print("="*80)
    
    # Show performance by circle radius for each algorithm
    print("\n🔵 SUCCESS RATE BY CIRCLE RADIUS:")
    print("-" * 60)
    for radius in ['0.1m', '0.5m', '1.0m']:
        print(f"\n{radius} Circle Radius:")
        radius_data = df[df['Circle Radius'] == radius].sort_values('Success Rate', ascending=False)
        for _, row in radius_data.iterrows():
            print(f"  {row['Algorithm']:<25}: {row['Success Rate']:.1%}")
    
    print(f"\n⏱️  TIME TO GOAL BY CIRCLE RADIUS:")
    print("-" * 60)
    for radius in ['0.1m', '0.5m', '1.0m']:
        print(f"\n{radius} Circle Radius:")
        radius_data = df[df['Circle Radius'] == radius].sort_values('Time to Goal')
        for _, row in radius_data.iterrows():
            print(f"  {row['Algorithm']:<25}: {row['Time to Goal']:.0f} timesteps")
    
    print(f"\n💥 COLLISION RATE BY CIRCLE RADIUS:")
    print("-" * 60)
    for radius in ['0.1m', '0.5m', '1.0m']:
        print(f"\n{radius} Circle Radius:")
        radius_data = df[df['Circle Radius'] == radius].sort_values('Collision Rate')
        for _, row in radius_data.iterrows():
            print(f"  {row['Algorithm']:<25}: {row['Collision Rate']:.1%}")
    
    print(f"\n📈 KEY INSIGHTS:")
    print("-" * 40)
    
    # Find trends
    for algo in df['Algorithm'].unique():
        algo_data = df[df['Algorithm'] == algo].sort_values('Circle Radius')
        if len(algo_data) >= 3:
            success_trend = "↗️" if algo_data['Success Rate'].iloc[-1] > algo_data['Success Rate'].iloc[0] else "↘️"
            collision_trend = "↗️" if algo_data['Collision Rate'].iloc[-1] > algo_data['Collision Rate'].iloc[0] else "↘️"
            print(f"• {algo}")
            print(f"  Success Rate: {success_trend} ({algo_data['Success Rate'].iloc[0]:.1%} → {algo_data['Success Rate'].iloc[-1]:.1%})")
            print(f"  Collision Rate: {collision_trend} ({algo_data['Collision Rate'].iloc[0]:.1%} → {algo_data['Collision Rate'].iloc[-1]:.1%})")

def main():
    """Generate circle radii comparison plots."""
    print("🔵 Generating V5 vs V3 circle radii comparison...")
    
    # Ensure output directory exists
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # Load data
    print("📊 Loading circle radii data...")
    df = load_circle_radii_data()
    
    if df.empty:
        print("❌ No circle radii data found. Check data paths.")
        return 1
    
    print(f"✅ Loaded data for {len(df)} evaluations across {len(df['Algorithm'].unique())} algorithms")
    
    # Generate plots
    print("📈 Generating line plot comparison...")
    plot_circle_radii_comparison(df, OUTPUT_DIR)
    
    print("📊 Generating bar chart comparison...")
    plot_circle_radii_bar_comparison(df, OUTPUT_DIR)
    
    # Generate summary
    generate_circle_radii_summary(df)
    
    print(f"\n✅ All circle radii comparison plots generated successfully!")
    print(f"📂 Output directory: {OUTPUT_DIR}")
    print(f"📁 Generated files:")
    print(f"   • circle_radii_v5_vs_v3_comparison.png")
    print(f"   • circle_radii_bar_v5_vs_v3_comparison.png")
    
    return 0

if __name__ == "__main__":
    exit_code = main()
    exit(exit_code)