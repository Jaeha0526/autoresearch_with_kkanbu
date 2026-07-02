import os
import json
import time
import importlib
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from datetime import datetime

import jax
import jax.numpy as jp
import numpy as np
from flax import linen as nn
from orbax import checkpoint as ocp
import matplotlib.pyplot as plt
import seaborn as sns
from ml_collections import config_dict

class NavigationVisualizer:
    """Creates visualization plots for navigation evaluation."""
    
    @staticmethod
    def plot_trajectory_heatmap(
        trajectories: np.ndarray,
        goal_positions: np.ndarray,
        successes: np.ndarray,
        save_path: Optional[str] = None
    ):
        """Create 2D heatmap of robot trajectories."""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Plot all trajectories
        all_positions = []
        successful_positions = []
        failed_positions = []
        
        for traj, success in zip(trajectories, successes):
            positions = traj[:, :2]  # Extract x, y positions
            all_positions.extend(positions)
            
            if success:
                successful_positions.extend(positions)
            else:
                failed_positions.extend(positions)
        
        all_positions = np.array(all_positions)
        
        # All trajectories heatmap
        if len(all_positions) > 0:
            ax1.hexbin(all_positions[:, 0], all_positions[:, 1], 
                      gridsize=30, cmap='YlOrRd', mincnt=1)
            ax1.set_title('All Trajectories Heatmap', fontsize=14, fontweight='bold')
            ax1.set_xlabel('X Position (m)')
            ax1.set_ylabel('Y Position (m)')
            ax1.set_xlim(-5, 5)
            ax1.set_ylim(-5, 5)
            ax1.grid(True, alpha=0.3)
            
            # Add room boundaries
            ax1.axhline(y=4.5, color='red', linestyle='--', alpha=0.5, label='Walls')
            ax1.axhline(y=-4.5, color='red', linestyle='--', alpha=0.5)
            ax1.axvline(x=4.5, color='red', linestyle='--', alpha=0.5)
            ax1.axvline(x=-4.5, color='red', linestyle='--', alpha=0.5)
        
        # Success vs failure comparison
        if len(successful_positions) > 0:
            successful_positions = np.array(successful_positions)
            ax2.scatter(successful_positions[:, 0], successful_positions[:, 1], 
                       c='green', alpha=0.1, s=4, label='Successful')
        
        if len(failed_positions) > 0:
            failed_positions = np.array(failed_positions)
            ax2.scatter(failed_positions[:, 0], failed_positions[:, 1], 
                       c='red', alpha=0.2, s=4, label='Failed')
        
        # Plot goals
        for goal in goal_positions:
            ax2.scatter(goal[0], goal[1], c='gold', s=100, marker='*', 
                       edgecolor='black', linewidth=1, zorder=5)
        
        ax2.set_title('Success vs Failure Trajectories', fontsize=14, fontweight='bold')
        ax2.set_xlabel('X Position (m)')
        ax2.set_ylabel('Y Position (m)')
        ax2.set_xlim(-5, 5)
        ax2.set_ylim(-5, 5)
        ax2.grid(True, alpha=0.3)
        ax2.legend()
        
        # Add room boundaries
        ax2.axhline(y=4.5, color='red', linestyle='--', alpha=0.5)
        ax2.axhline(y=-4.5, color='red', linestyle='--', alpha=0.5)
        ax2.axvline(x=4.5, color='red', linestyle='--', alpha=0.5)
        ax2.axvline(x=-4.5, color='red', linestyle='--', alpha=0.5)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close()
        else:
            plt.show()
    
    @staticmethod
    def plot_success_by_distance(
        success_by_distance: Dict,
        save_path: Optional[str] = None
    ):
        """Plot success rate by initial distance bins."""
        fig, ax = plt.subplots(figsize=(10, 6))
        
        bins = list(success_by_distance.keys())
        success_rates = [v["success_rate"] for v in success_by_distance.values()]
        totals = [v["total"] for v in success_by_distance.values()]
        
        colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(bins)))
        bars = ax.bar(bins, success_rates, color=colors, edgecolor='black', linewidth=1.5)
        
        # Add value labels on bars
        for bar, rate, total in zip(bars, success_rates, totals):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + 1,
                   f'{rate:.1f}%\n(n={total})',
                   ha='center', va='bottom', fontsize=10)
        
        ax.set_xlabel('Initial Distance Range', fontsize=12, fontweight='bold')
        ax.set_ylabel('Success Rate (%)', fontsize=12, fontweight='bold')
        ax.set_title('Navigation Success Rate by Initial Distance', 
                    fontsize=14, fontweight='bold')
        ax.set_ylim(0, 110)
        ax.grid(True, axis='y', alpha=0.3)
        
        # Add reference line at 100%
        ax.axhline(y=100, color='green', linestyle='--', alpha=0.5, label='Perfect')
        ax.legend()
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close()
        else:
            plt.show()
    
    @staticmethod
    def plot_time_distribution(
        steps_to_goal: np.ndarray,
        successes: np.ndarray,
        max_steps: int,
        save_path: Optional[str] = None
    ):
        """Plot distribution of time to reach goal."""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
        
        # Filter for successful episodes
        successful_times = steps_to_goal[successes > 0]
        
        if len(successful_times) > 0:
            # Histogram of time to goal
            ax1.hist(successful_times, bins=30, color='skyblue', 
                    edgecolor='black', alpha=0.7)
            ax1.axvline(np.mean(successful_times), color='red', 
                       linestyle='--', linewidth=2, label=f'Mean: {np.mean(successful_times):.1f}')
            ax1.set_xlabel('Steps to Goal', fontsize=12)
            ax1.set_ylabel('Number of Episodes', fontsize=12)
            ax1.set_title('Distribution of Time to Goal (Successful Episodes)', 
                         fontsize=14, fontweight='bold')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
        
        # Cumulative success over time
        time_points = np.arange(0, max_steps, 10)
        cumulative_success = []
        
        for t in time_points:
            success_by_time = np.sum((steps_to_goal <= t) & (successes > 0))
            cumulative_success.append(success_by_time / len(successes) * 100)
        
        ax2.plot(time_points, cumulative_success, 'b-', linewidth=2, marker='o', markersize=4)
        ax2.fill_between(time_points, cumulative_success, alpha=0.3)
        ax2.set_xlabel('Steps', fontsize=12)
        ax2.set_ylabel('Cumulative Success Rate (%)', fontsize=12)
        ax2.set_title('Cumulative Success Rate Over Time', 
                     fontsize=14, fontweight='bold')
        ax2.grid(True, alpha=0.3)
        ax2.set_ylim(0, 105)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close()
        else:
            plt.show()
    
    @staticmethod
    def plot_command_distributions(
        commands: np.ndarray,
        save_path: Optional[str] = None
    ):
        """Plot distribution of velocity commands."""
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        labels = ['Forward Velocity (vx)', 'Lateral Velocity (vy)', 'Angular Velocity (vyaw)']
        colors = ['blue', 'green', 'red']
        
        for i, (ax, label, color) in enumerate(zip(axes, labels, colors)):
            # Flatten commands for this dimension
            dim_commands = commands[:, :, i].flatten()
            
            ax.hist(dim_commands, bins=50, color=color, alpha=0.6, 
                   edgecolor='black', density=True)
            ax.set_xlabel(label, fontsize=11)
            ax.set_ylabel('Density', fontsize=11)
            ax.set_title(f'{label} Distribution', fontsize=12, fontweight='bold')
            ax.grid(True, alpha=0.3)
            
            # Add statistics
            mean_val = np.mean(dim_commands)
            std_val = np.std(dim_commands)
            ax.axvline(mean_val, color='black', linestyle='--', 
                      label=f'Mean: {mean_val:.3f}')
            ax.axvspan(mean_val - std_val, mean_val + std_val, 
                      alpha=0.2, color='gray', label=f'Std: {std_val:.3f}')
            ax.legend(loc='upper right')
        
        plt.suptitle('Velocity Command Distributions', fontsize=14, fontweight='bold', y=1.02)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close()
        else:
            plt.show()
