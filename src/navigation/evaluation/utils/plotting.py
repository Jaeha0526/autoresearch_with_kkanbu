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
from matplotlib.patches import Circle, Rectangle, Ellipse, Polygon, Ellipse
from matplotlib.lines import Line2D
from ml_collections import config_dict

def _add_obstacle_to_plot(ax, obstacle_pos, shape_info, orientation, shape_type, color='gray', alpha=0.5):
    """Add a single obstacle to the plot with proper shape and orientation."""
    # Ensure all values are Python scalars
    x, y = float(obstacle_pos[0]), float(obstacle_pos[1])
    
    # Extract shape parameters and convert to Python scalars
    circle_radius = float(shape_info[3])
    rectangle_width = float(shape_info[4])
    rectangle_length = float(shape_info[5])
    ellipse_semi_major = float(shape_info[6])
    ellipse_semi_minor = float(shape_info[7])
    
    # Ensure orientation and shape_type are Python scalars
    orientation = float(orientation)
    shape_type = int(shape_type)
    
    # Use actual shape type instead of probabilities
    if shape_type == 0:  # Circle
        patch = Circle((x, y), circle_radius, color=color, alpha=alpha)
    elif shape_type == 1:  # Rectangle
        patch = Rectangle(
            (x - rectangle_width/2, y - rectangle_length/2),
            rectangle_width, 
            rectangle_length,
            angle=np.degrees(orientation),
            color=color, 
            alpha=alpha
        )
    else:  # Ellipse (shape_type == 2)
        patch = Ellipse(
            (x, y),
            ellipse_semi_major * 2, 
            ellipse_semi_minor * 2,
            angle=np.degrees(orientation),
            color=color, 
            alpha=alpha
        )
    
    ax.add_patch(patch)
    return patch

def plot_trajectories(
    trajectories, 
    goal_positions, 
    successes, 
    collisions, 
    obstacle_positions,
    obstacle_shape_info,
    obstacle_orientations,
    obstacle_shape_types,
    room_size,
    plot_dir: str,
    seed: int,
    filename: Optional[str] = "trajectories.png",
    num_trajectories_to_plot=12,
    waypoints: Optional[np.ndarray] = None,
) -> None:
    # Dynamically determine grid shape
    ncols = int(np.ceil(np.sqrt(num_trajectories_to_plot)))
    nrows = int(np.ceil(num_trajectories_to_plot / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(10, 10))
    if num_trajectories_to_plot == 1:
        axes = np.array([axes])
    else:
        axes = axes.flatten()
    
    num_episodes = len(trajectories)
    # Set random seed for deterministic trajectory selection
    np.random.seed(seed)
    indices = np.random.choice(num_episodes, min(num_episodes, num_trajectories_to_plot), replace=False)
    
    if not (len(trajectories) == len(goal_positions) == len(successes) == len(collisions)):
        raise ValueError("Input arrays must have the same length.")

    for idx in indices:
        # Convert JAX arrays to NumPy arrays
        traj = np.array(trajectories[idx])
        goal_pos = np.array(goal_positions[idx])
        success = bool(successes[idx])
        collision = bool(collisions[idx])
        subplot_idx = np.where(indices == idx)[0][0]
        color = 'green' if success else ('red' if collision else 'orange')
        axes[subplot_idx].plot(traj[:, 0], traj[:, 1], color=color, alpha=0.7)
        axes[subplot_idx].scatter(traj[0, 0], traj[0, 1], color='blue', marker='o', s=100, label='Start' if idx == indices[0] else "")
        axes[subplot_idx].scatter(
            goal_pos[0], 
            goal_pos[1], 
            color='gold', 
            marker='*', 
            s=150, 
            edgecolor='black', 
            linewidth=1,
            label='Goal' if idx == indices[0] else ""
        )
        if obstacle_positions is not None and obstacle_positions[idx] is not None:
            for i, obs_pos in enumerate(obstacle_positions[idx]):
                # Convert JAX arrays to NumPy arrays and handle different shapes
                shape_info_arr = np.array(obstacle_shape_info) if obstacle_shape_info is not None else None
                # Handle different array shapes - extract shape info robustly
                default_shape_info = np.array([0, 0, 0, 0.3, 0.3, 0.6, 0.3, 0.15])
                if shape_info_arr is None or shape_info_arr.ndim == 0:
                    # Scalar or None - use default circle radius
                    shape_info = default_shape_info
                elif shape_info_arr.ndim == 1:
                    shape_info = shape_info_arr if len(shape_info_arr) >= 8 else default_shape_info
                elif shape_info_arr.ndim >= 2:
                    # Get first element, flattening as needed
                    shape_info = shape_info_arr.flatten()[:8] if shape_info_arr.size >= 8 else default_shape_info
                else:
                    shape_info = default_shape_info

                # Safely get orientation
                orientation = 0.0
                if obstacle_orientations is not None and obstacle_orientations[idx] is not None:
                    if i < len(obstacle_orientations[idx]):
                        orientation = float(obstacle_orientations[idx][i])

                # Safely get shape type
                shape_type = 0
                if obstacle_shape_types is not None and obstacle_shape_types[idx] is not None:
                    if i < len(obstacle_shape_types[idx]):
                        shape_type = int(obstacle_shape_types[idx][i])

                obs_pos_np = np.array(obs_pos)
                _add_obstacle_to_plot(axes[subplot_idx], obs_pos_np, shape_info, orientation, shape_type)
        
        # Plot waypoints if available
        if waypoints is not None and idx < len(waypoints):
            episode_waypoints = waypoints[idx]
            if episode_waypoints is not None and len(episode_waypoints) > 0:
                # Convert to numpy and filter out invalid waypoints (marked with -1000)
                episode_waypoints = np.array(episode_waypoints)
                valid_waypoints = np.all(episode_waypoints >= -999, axis=1)
                valid_waypoint_positions = episode_waypoints[valid_waypoints]
                
                if len(valid_waypoint_positions) > 0:
                    # Plot waypoint path
                    axes[subplot_idx].plot(
                        valid_waypoint_positions[:, 0], 
                        valid_waypoint_positions[:, 1], 
                        'r--', 
                        linewidth=2, 
                        alpha=0.8, 
                        label='A* Path' if idx == indices[0] else ""
                    )
                    
                    # Plot individual waypoints
                    axes[subplot_idx].scatter(
                        valid_waypoint_positions[:, 0], 
                        valid_waypoint_positions[:, 1], 
                        color='red', 
                        marker='x', 
                        s=40, 
                        linewidth=2, 
                        alpha=0.8,
                        label='Waypoints' if idx == indices[0] else ""
                    )
                    
    room_xdim, room_ydim = room_size
    for i in range(num_trajectories_to_plot):
        axes[i].set_xlim(-room_xdim/2, room_xdim/2)
        axes[i].set_ylim(-room_ydim/2, room_ydim/2)
        axes[i].set_title(f'Trajectory {i+1}', fontsize=10)
        axes[i].set_xlabel('X Position (m)')
        axes[i].set_ylabel('Y Position (m)')
        axes[i].grid(True, alpha=0.3)
        if i == 0:
            axes[i].legend()
    
    plt.tight_layout()
    
    path = f"{plot_dir}/{filename}"
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()

def plot_heatmap(
    trajectories: np.ndarray, 
    room_size: Tuple[float, float],
    plot_dir: str,
    filename: Optional[str] = "heatmap.png"
) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    all_positions = trajectories.reshape(-1, 2)
    
    # Use hexbin for better visualization (like eval_forest_student.py)
    ax.hexbin(all_positions[:, 0], all_positions[:, 1], 
              gridsize=40, cmap='YlOrRd', mincnt=1)
    ax.set_title('All Trajectories Heatmap (Forest Navigation)', fontsize=14, fontweight='bold')
    ax.set_xlabel('X Position (m)')
    ax.set_ylabel('Y Position (m)')
    room_xdim, room_ydim = room_size
    ax.set_xlim(-room_xdim/2, room_xdim/2)
    ax.set_ylim(-room_ydim/2, room_ydim/2)
    ax.grid(True, alpha=0.3)

    # Add room boundaries
    ax.axhline(y=room_ydim/2-1, color='red', linestyle='--', alpha=0.5, label='Walls')
    ax.axhline(y=-room_ydim/2+1, color='red', linestyle='--', alpha=0.5)
    ax.axvline(x=room_xdim/2-1, color='red', linestyle='--', alpha=0.5)
    ax.axvline(x=-room_xdim/2+1, color='red', linestyle='--', alpha=0.5)
    ax.legend()

    path = f"{plot_dir}/{filename}"
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_trajectory_comparison(
    trajectories, 
    goal_positions,
    successes: np.ndarray,
    collisions: np.ndarray,
    room_size: Tuple[float, float],
    plot_dir: str,
    filename: Optional[str] = "trajectory_comparison.png",
    seed: int = 42
) -> None:
    """
    Create side-by-side comparison: hex heatmap and success vs failure trajectories.
    
    Args:
        trajectories: Either List of trajectory arrays from evaluator batches OR concatenated trajectory array
        goal_positions: Either List of goal position arrays from evaluator batches OR concatenated goal array  
        successes: Flattened success array
        collisions: Flattened collision array
        room_size: (width, height) tuple
        plot_dir: Directory to save plot
        filename: Output filename
        seed: Random seed for downsampling
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 8))
    
    # Flatten trajectories and separate by outcome
    all_positions = []
    successful_positions = []
    failed_positions = []
    collision_positions = []
    all_goals = []
    all_spawn_positions = []
    
    # Check if data is already concatenated (single array) or batch format (list of arrays)
    if isinstance(trajectories, list):
        # Process batch data structure from evaluator
        episode_idx = 0
        for batch_idx in range(len(trajectories)):
            batch_trajectories = trajectories[batch_idx]
            batch_goals = goal_positions[batch_idx]
            
            for env_idx in range(batch_trajectories.shape[0]):
                traj = np.array(batch_trajectories[env_idx])
                goal = np.array(batch_goals[env_idx])
                success = bool(successes[episode_idx])
                collided = bool(collisions[episode_idx])
                
                positions = traj[:, :2]  # Extract x,y positions
                spawn_pos = traj[0, :2]  # First position is spawn
                all_positions.extend(positions)
                all_goals.append(goal)
                all_spawn_positions.append(spawn_pos)
                
                if success:
                    successful_positions.extend(positions)
                else:
                    failed_positions.extend(positions)
                    
                if collided:
                    collision_positions.extend(positions)
                    
                episode_idx += 1
    else:
        # Handle concatenated data format
        trajectories = np.array(trajectories)
        goal_positions = np.array(goal_positions)
        
        for episode_idx in range(trajectories.shape[0]):
            traj = trajectories[episode_idx]
            goal = goal_positions[episode_idx]
            success = bool(successes[episode_idx])
            collided = bool(collisions[episode_idx])
            
            positions = traj[:, :2]  # Extract x,y positions
            spawn_pos = traj[0, :2]  # First position is spawn
            all_positions.extend(positions)
            all_goals.append(goal)
            all_spawn_positions.append(spawn_pos)
            
            if success:
                successful_positions.extend(positions)
            else:
                failed_positions.extend(positions)
                
            if collided:
                collision_positions.extend(positions)
    
    all_positions = np.array(all_positions)
    room_xdim, room_ydim = room_size
    
    # Plot 1: Hex heatmap of all trajectories
    if len(all_positions) > 0:
        ax1.hexbin(all_positions[:, 0], all_positions[:, 1],
                  gridsize=40, cmap='YlOrRd', mincnt=1)
        ax1.set_title('All Trajectories Heatmap (Forest Navigation)', fontsize=14, fontweight='bold')
        ax1.set_xlabel('X Position (m)')
        ax1.set_ylabel('Y Position (m)')
        ax1.set_xlim(-room_xdim/2, room_xdim/2)
        ax1.set_ylim(-room_ydim/2, room_ydim/2)
        ax1.grid(True, alpha=0.3)

        # Add room boundaries
        ax1.axhline(y=room_ydim/2-1, color='red', linestyle='--', alpha=0.5, label='Walls')
        ax1.axhline(y=-room_ydim/2+1, color='red', linestyle='--', alpha=0.5)
        ax1.axvline(x=room_xdim/2-1, color='red', linestyle='--', alpha=0.5)
        ax1.axvline(x=-room_xdim/2+1, color='red', linestyle='--', alpha=0.5)
        ax1.legend(loc='upper right')

    # Plot 2: Success vs failure comparison
    # Downsample for performance when plotting many points
    max_points = 50000  # Limit total points to avoid slow rendering
    np.random.seed(seed)  # Deterministic downsampling

    if len(successful_positions) > 0:
        successful_positions = np.array(successful_positions)
        if len(successful_positions) > max_points:
            indices = np.random.choice(len(successful_positions), max_points, replace=False)
            successful_positions = successful_positions[indices]
        ax2.scatter(successful_positions[:, 0], successful_positions[:, 1],
                   c='green', alpha=0.05, s=1, label='Successful', rasterized=True)

    if len(failed_positions) > 0:
        failed_positions = np.array(failed_positions)
        if len(failed_positions) > max_points:
            indices = np.random.choice(len(failed_positions), max_points, replace=False)
            failed_positions = failed_positions[indices]
        ax2.scatter(failed_positions[:, 0], failed_positions[:, 1],
                   c='red', alpha=0.1, s=1, label='Failed', rasterized=True)

    if len(collision_positions) > 0:
        collision_positions = np.array(collision_positions)
        if len(collision_positions) > max_points:
            indices = np.random.choice(len(collision_positions), max_points, replace=False)
            collision_positions = collision_positions[indices]
        ax2.scatter(collision_positions[:, 0], collision_positions[:, 1],
                   c='orange', alpha=0.2, s=1, label='Collision', rasterized=True)

    # Plot goals
    for goal in all_goals:
        ax2.scatter(goal[0], goal[1], c='gold', s=100, marker='*',
                   edgecolor='black', linewidth=1, zorder=5)
    
    # Plot spawn positions
    if len(all_spawn_positions) > 0:
        all_spawn_positions = np.array(all_spawn_positions)
        ax2.scatter(all_spawn_positions[:, 0], all_spawn_positions[:, 1], 
                   c='blue', s=20, marker='o', alpha=0.6, 
                   edgecolor='darkblue', linewidth=0.5, zorder=5, label='Spawn Points')

    ax2.set_title('Success vs Failure Trajectories', fontsize=14, fontweight='bold')
    ax2.set_xlabel('X Position (m)')
    ax2.set_ylabel('Y Position (m)')
    ax2.set_xlim(-room_xdim/2, room_xdim/2)
    ax2.set_ylim(-room_ydim/2, room_ydim/2)
    ax2.grid(True, alpha=0.3)
    # Create custom legend with more visible markers
    legend_elements = []
    
    # Add legend entries for trajectory types that have data
    if len(successful_positions) > 0:
        legend_elements.append(Line2D([0], [0], marker='o', color='w', markerfacecolor='green', 
                                     markersize=8, label='Successful', alpha=1.0))
    if len(failed_positions) > 0:
        legend_elements.append(Line2D([0], [0], marker='o', color='w', markerfacecolor='red', 
                                     markersize=8, label='Failed', alpha=1.0))
    if len(collision_positions) > 0:
        legend_elements.append(Line2D([0], [0], marker='o', color='w', markerfacecolor='orange', 
                                     markersize=8, label='Collision', alpha=1.0))
    if len(all_spawn_positions) > 0:
        legend_elements.append(Line2D([0], [0], marker='o', color='w', markerfacecolor='blue', 
                                     markeredgecolor='darkblue', markersize=8, label='Spawn Points', alpha=1.0))
    
    ax2.legend(handles=legend_elements, loc='upper right')

    # Add room boundaries to second plot too
    ax2.axhline(y=room_ydim/2-1, color='red', linestyle='--', alpha=0.5)
    ax2.axhline(y=-room_ydim/2+1, color='red', linestyle='--', alpha=0.5)
    ax2.axvline(x=room_xdim/2-1, color='red', linestyle='--', alpha=0.5)
    ax2.axvline(x=-room_xdim/2+1, color='red', linestyle='--', alpha=0.5)

    plt.tight_layout()
    path = f"{plot_dir}/{filename}"
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_success_by_distance(
    success_by_distance: Dict,
    plot_dir: str,
    filename: Optional[str] = "success_by_distance.png",
) -> None:
    """Plot success rate by initial distance – perfectly centred labels."""
    # --------------------------------------------------------------- data
    bin_labels = list(success_by_distance.keys())                 # e.g. "0‑5m"
    success_rates = [v["success_rate"] for v in success_by_distance.values()]
    totals        = [v["total"]       for v in success_by_distance.values()]

    # --------------------------------------------------------------- layout
    fig, ax = plt.subplots(figsize=(20, 12))

    bar_width = 1
    x_pos = np.arange(len(bin_labels))                            # numeric positions

    colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(bin_labels)))
    bars = ax.bar(
        x_pos, success_rates,
        width=bar_width,
        color=colors,
        edgecolor="black",
        linewidth=1.2,
    )

    # --------------------------------------------------------------- labels
    for i, (rate, total) in enumerate(zip(success_rates, totals)):
        if total == 0:
            continue

        label = f"{rate:.1f}%\n(# episodes={total})"
        y_offset = 2.5 if rate < 100 else 4.0                     # extra room for 100 %

        ax.text(
            x_pos[i],                     # <-- numeric centre of the bar
            rate + y_offset,
            label,
            ha="center",
            va="bottom",
            fontsize=9.5,
            color="black",
            bbox=dict(
                boxstyle="round,pad=0.35",
                facecolor="white",
                alpha=0.95,
            ),
        )

    # --------------------------------------------------------------- axes
    ax.set_xlabel("Initial Distance Range", fontsize=12, fontweight="bold")
    ax.set_ylabel("Success Rate (%)", fontsize=12, fontweight="bold")
    ax.set_title(
        "Navigation Success Rate by Initial Distance",
        fontsize=14,
        fontweight="bold",
    )

    ax.set_ylim(0, 110)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(bin_labels, rotation=45, ha="right", fontsize=10)

    ax.grid(True, axis="y", alpha=0.3)
    ax.axhline(y=100, color="green", linestyle="--", linewidth=1.2, alpha=0.6)

    plt.tight_layout()
    path = f"{plot_dir}/{filename}"
    plt.savefig(path, dpi=180, bbox_inches="tight")
    plt.close()

def plot_initial_distances(
    initial_distances: np.ndarray,
    distance_bins: list[float],
    plot_dir: str,
    filename: Optional[str] = "initial_distances.png",
):
    """
    Plot a bar chart depicting the frequency of initial distances using the 
    provided `distance_bins`.

    Parameters
    ----------
    initial_distances : np.ndarray
        1D array of initial distance values (continuous, float).
    distance_bins : list of float
        List of bin edges in increasing order. Defines the histogram bins.
        Example: [0, 1, 2, 3, 5, 10] creates bins [0-1), [1-2), [2-3), [3-5), [5-10).
    plot_dir : str
        Directory path where the plot will be saved.
    filename : Optional[str], default "initial_distances.png"
        Name of the output file.

    Notes
    -----
    - Creates the directory if it does not exist.
    - Uses `distance_bins` as explicit bin edges for `np.histogram`.
    - Bin labels show intervals like "[0.0, 1.0)".
    - Handles edge cases (e.g., values outside bins are excluded from plot but counted in total).
    """
    # Compute histogram
    counts, _ = np.histogram(initial_distances, bins=distance_bins)
    total_count = len(initial_distances)
    in_bin_count = np.sum(counts)
    out_of_bin_count = total_count - in_bin_count

    if out_of_bin_count > 0:
        print(f"Warning: {out_of_bin_count} distances fall outside the provided bins and are excluded from the plot.")

    # Create bin labels: e.g., "[0.0, 1.0)"
    bin_labels = []
    for i in range(len(distance_bins) - 1):
        left = distance_bins[i]
        right = distance_bins[i + 1]
        # Use nice formatting: avoid -0.0, show integers without .0 if possible
        left_str = f"{left:.2f}".rstrip("0").rstrip(".") if left != int(left) else str(int(left))
        right_str = f"{right:.2f}".rstrip("0").rstrip(".") if right != int(right) else str(int(right))
        bin_labels.append(f"[{left_str}, {right_str})")

    # Create bar plot
    plt.figure(figsize=(10, 6))
    x_pos = np.arange(len(counts))
    bars = plt.bar(x_pos, counts, color='lightcoral', edgecolor='darkred', alpha=0.8)

    # Customize plot
    plt.xlabel("Initial Distance Bin", fontsize=12)
    plt.ylabel("Frequency", fontsize=12)
    plt.title("Distribution of Initial Distances", fontsize=14, fontweight='bold')
    plt.xticks(x_pos, bin_labels, rotation=45, ha='right')
    plt.grid(axis='y', alpha=0.3, linestyle='--')

    # Add value labels on top of bars
    for bar in bars:
        height = bar.get_height()
        if height > 0:
            plt.text(
                bar.get_x() + bar.get_width() / 2.0,
                height,
                f'{int(height)}',
                ha='center',
                va='bottom',
                fontsize=10
            )

    # Adjust layout to prevent label cutoff
    plt.tight_layout()

    # Save plot
    save_path = os.path.join(plot_dir, filename)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    
def plot_time_distribution(
    steps_to_goal: np.ndarray,
    successes: np.ndarray,
    episode_length: int,
    plot_dir: str,
    filename: Optional[str] = "time_to_goal_distribution.png",
) -> None:
    """Plot distribution of time to reach goal."""
    fig, (ax1, ax) = plt.subplots(1, 2, figsize=(14, 6))
    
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
    time_points = np.arange(0, episode_length, 10)
    cumulative_success = []
    
    for t in time_points:
        success_by_time = np.sum((steps_to_goal <= t) & (successes > 0))
        cumulative_success.append(success_by_time / len(successes) * 100)
    
    ax.plot(time_points, cumulative_success, 'b-', linewidth=2, marker='o', markersize=4)
    ax.fill_between(time_points, cumulative_success, alpha=0.3)
    ax.set_xlabel('Steps', fontsize=12)
    ax.set_ylabel('Cumulative Success Rate (%)', fontsize=12)
    ax.set_title('Cumulative Success Rate Over Time', 
                    fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 105)
    
    plt.tight_layout()
    
    path = f"{plot_dir}/{filename}"
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()

def plot_command_distributions(
    commands: np.ndarray,
    plot_dir: str,
    filename: Optional[str] = "command_distributions.png",
) -> None:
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
    
    path = f"{plot_dir}/{filename}"
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()

def plot_commands_vs_episode_step(
    commands: np.ndarray,
    plot_dir: str,
    filename_prefix: Optional[str] = "commands_vs_episode_step",
    num_episodes_to_plot: int = 12,
    seed: int = 42,
    successes: Optional[np.ndarray] = None,
    collisions: Optional[np.ndarray] = None,
    falls: Optional[np.ndarray] = None,
    timeouts: Optional[np.ndarray] = None,
    steps_to_goal: Optional[np.ndarray] = None,
) -> int:
    """Plot velocity commands vs episode step for a random selection of episodes.
    Creates one image per selected episode. For failed episodes, truncates commands at failure timestep.
    
    Args:
        commands: Shape (num_episodes, episode_length, 3) = [vx, vy, vyaw]
        plot_dir: Directory to save plots
        filename_prefix: Prefix for output filenames
        num_episodes_to_plot: Number of episodes to plot
        seed: Random seed for episode selection
        successes: Success array (num_episodes,), optional
        collisions: Collision array (num_episodes,), optional
        falls: Falls array (num_episodes,), optional
        timeouts: Timeouts array (num_episodes,), optional
        steps_to_goal: Steps to goal/failure array (num_episodes,), optional
    
    Returns:
        int: Number of plots generated
    """
    commands = np.array(commands)
    num_episodes, episode_length, _ = commands.shape
    
    # Select random episodes to plot
    np.random.seed(seed)
    episodes_to_plot = np.random.choice(num_episodes, 
                                       min(num_episodes_to_plot, num_episodes), 
                                       replace=False)
    
    # Create step numbers
    step_numbers = np.arange(episode_length)
    
    labels = ['Forward Velocity (vx)', 'Lateral Velocity (vy)', 'Angular Velocity (vyaw)']
    colors = ['blue', 'green', 'red']
    units = ['m/s', 'm/s', 'rad/s']
    
    cmd_plots_dir = Path(plot_dir) / "individual_episodes_command"
    cmd_plots_dir.mkdir(exist_ok=True)

    # Create separate plot for each episode
    for ep_idx in episodes_to_plot:
        # Determine episode outcome and end timestep
        episode_status = "UNKNOWN"
        episode_end_step = episode_length  # Default to full episode
        
        if (successes is not None and collisions is not None and 
            falls is not None and timeouts is not None):
            if bool(successes[ep_idx]):
                episode_status = "SUCCESS"
            elif bool(collisions[ep_idx]):
                episode_status = "COLLISION"
            elif bool(falls[ep_idx]):
                episode_status = "FALL"
            elif bool(timeouts[ep_idx]):
                episode_status = "TIMEOUT"
            else:
                episode_status = "FAILED"
        
        # Get the actual end timestep for this episode
        if steps_to_goal is not None:
            episode_end_step = min(int(steps_to_goal[ep_idx]), episode_length)
        
        # Truncate commands and step numbers to the actual episode end
        episode_commands = commands[ep_idx, :episode_end_step, :]
        episode_step_numbers = np.arange(episode_end_step)
        
        fig, axes = plt.subplots(3, 1, figsize=(12, 10))
        
        for i, (ax, label, color, unit) in enumerate(zip(axes, labels, colors, units)):
            # Plot this episode's command trajectory (truncated to actual end)
            ax.plot(episode_step_numbers, episode_commands[:, i], 
                   color=color, linewidth=2, alpha=0.8)
            
            # Add reference line at zero
            ax.axhline(y=0, color='black', linestyle='--', alpha=0.5, linewidth=0.8)
            
            # Add vertical line at failure point if episode didn't complete successfully
            if episode_status != "SUCCESS" and episode_end_step < episode_length:
                ax.axvline(x=episode_end_step-1, color='red', linestyle='-', alpha=0.7, 
                          linewidth=2, label=f'{episode_status} at step {episode_end_step}')
            
            # Calculate and display statistics (only for the actual episode duration)
            mean_val = np.mean(episode_commands[:, i])
            std_val = np.std(episode_commands[:, i])
            max_val = np.max(episode_commands[:, i])
            min_val = np.min(episode_commands[:, i])
            
            # Add statistics text box with episode duration info
            stats_text = f'Mean: {mean_val:.3f}\nStd: {std_val:.3f}\nMin: {min_val:.3f}\nMax: {max_val:.3f}'
            if episode_end_step < episode_length:
                stats_text += f'\nDuration: {episode_end_step}/{episode_length} steps'
            ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, 
                   va='top', ha='left', fontsize=9,
                   bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
            
            # Formatting
            ax.set_ylabel(f'{label} ({unit})', fontsize=11)
            ax.set_title(f'{label} vs Episode Step', fontsize=12, fontweight='bold')
            ax.grid(True, alpha=0.3)
            
            # Add legend for failure line if present
            if episode_status != "SUCCESS" and episode_end_step < episode_length and i == 0:
                ax.legend(loc='upper right', fontsize=9)
        
        # Set x-axis label only on bottom plot
        axes[-1].set_xlabel('Episode Step Number', fontsize=11)
        
        # Create title with episode status and duration info
        if episode_status != "UNKNOWN":
            if episode_end_step < episode_length:
                suptitle = f'Velocity Commands vs Episode Step - Episode {ep_idx+1} - {episode_status} (Step {episode_end_step})'
            else:
                suptitle = f'Velocity Commands vs Episode Step - Episode {ep_idx+1} - {episode_status}'
        else:
            suptitle = f'Velocity Commands vs Episode Step - Episode {ep_idx+1}'
        plt.suptitle(suptitle, fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        # Save individual episode plot
        filename = f"{filename_prefix}_episode_{ep_idx+1:03d}.png"
        path = f"{cmd_plots_dir}/{filename}"
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close()
    
    return len(episodes_to_plot)


def plot_failure_modes(
    collisions: np.ndarray,
    falls: np.ndarray,
    timeouts: np.ndarray,
    plot_dir: str,
    filename: Optional[str] = "failure_modes.png",
) -> None:
    """Plot failure modes as a bar chart."""
    labels = ['Collisions', 'Falls', 'Timeouts']
    counts = [np.sum(collisions), np.sum(falls), np.sum(timeouts)]
    
    fig, ax = plt.subplots(figsize=(8, 6))
    bars = ax.bar(labels, counts, color=['orange', 'red', 'blue'], alpha=0.7, edgecolor='black')
    
    # Add value labels on bars
    offset = 1
    for bar, count in zip(bars, counts):
        height = bar.get_height()
        if height == 0:
            offset = 0
        ax.text(bar.get_x() + bar.get_width()/2., height + offset,
                f'{count}',
                ha='center', va='bottom', fontsize=12)
    
    ax.set_ylabel('Number of Failures', fontsize=12, fontweight='bold')
    ax.set_title('Failure Modes Distribution', fontsize=14, fontweight='bold')
    ax.grid(True, axis='y', alpha=0.3)
    
    plt.tight_layout()
    
    path = f"{plot_dir}/{filename}"
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_individual_episodes(all_trajectories, all_goal_positions, all_successes, 
                           all_collisions, all_obstacle_positions, obstacle_shape_info,
                           all_obstacle_orientations, all_obstacle_shape_types, 
                           all_steps_to_goal, all_initial_distances, room_size,
                           env_config, plot_dir, all_falls=None, all_timeouts=None, seed=42):
    """
    Generate individual episode plots with obstacles (similar to eval_forest_student.py).
    
    Args:
        all_trajectories: Concatenated trajectory array (num_episodes, episode_length+1, 2)
        all_goal_positions: Concatenated goal position array (num_episodes, 2)
        all_successes: Concatenated success array (num_episodes,)
        all_collisions: Concatenated collision array (num_episodes,)
        all_obstacle_positions: Concatenated obstacle position array (num_episodes, num_obstacles, 2)
        obstacle_shape_info: Shape configuration info (not used, kept for compatibility)
        all_obstacle_orientations: Concatenated orientation array (num_episodes, num_obstacles)
        all_obstacle_shape_types: Concatenated shape type array (num_episodes, num_obstacles)
        all_steps_to_goal: Concatenated steps array (num_episodes,)
        all_initial_distances: Concatenated distance array (num_episodes,)
        room_size: (width, height) tuple
        env_config: Environment configuration
        plot_dir: Directory to save plots
        all_falls: Concatenated falls array (num_episodes,), optional
        all_timeouts: Concatenated timeouts array (num_episodes,), optional
        seed: Random seed for deterministic episode selection
        
    Returns:
        int: Number of individual plots generated
    """
    # Convert to numpy arrays
    all_trajectories = np.array(all_trajectories)
    all_goal_positions = np.array(all_goal_positions)
    all_successes = np.array(all_successes)
    all_collisions = np.array(all_collisions)
    all_obstacle_positions = np.array(all_obstacle_positions) if all_obstacle_positions is not None else None
    all_obstacle_orientations = np.array(all_obstacle_orientations) if all_obstacle_orientations is not None else None
    all_obstacle_shape_types = np.array(all_obstacle_shape_types) if all_obstacle_shape_types is not None else None
    all_steps_to_goal = np.array(all_steps_to_goal)
    all_initial_distances = np.array(all_initial_distances)
    all_falls = np.array(all_falls) if all_falls is not None else None
    all_timeouts = np.array(all_timeouts) if all_timeouts is not None else None
    
    # Build episode data from concatenated arrays
    episode_data = []
    num_episodes = all_trajectories.shape[0]
    
    for episode_idx in range(num_episodes):
        episode_data.append({
            'trajectory': all_trajectories[episode_idx],
            'goal_pos': all_goal_positions[episode_idx],
            'success': bool(all_successes[episode_idx]),
            'collided': bool(all_collisions[episode_idx]),
            'fell': bool(all_falls[episode_idx]) if all_falls is not None else False,
            'timeout': bool(all_timeouts[episode_idx]) if all_timeouts is not None else False,
            'obstacle_positions': all_obstacle_positions[episode_idx] if all_obstacle_positions is not None else np.array([]),
            'obstacle_orientations': all_obstacle_orientations[episode_idx] if all_obstacle_orientations is not None else np.array([]),
            'obstacle_shape_types': all_obstacle_shape_types[episode_idx] if all_obstacle_shape_types is not None else np.array([]),
            'steps': int(all_steps_to_goal[episode_idx]),
            'initial_distance': float(all_initial_distances[episode_idx]),
            'spawn_pos': all_trajectories[episode_idx][0]  # First position is spawn
        })

    total_episodes = len(episode_data)
    
    # Determine which episodes to plot (same logic as eval_forest_student.py)
    if total_episodes <= 10:
        episodes_to_plot = list(range(total_episodes))
        print(f"\n  Individual episode plots (all {total_episodes} episodes)...")
    else:
        # Select 10 random episodes deterministically
        np.random.seed(seed)
        episodes_to_plot = sorted(np.random.choice(total_episodes, size=10, replace=False))
        print(f"\n  Individual episode plots (10 random episodes)...")

    # Create subdirectory for individual episodes
    individual_plots_dir = Path(plot_dir) / "individual_episodes"
    individual_plots_dir.mkdir(exist_ok=True)

    # Generate individual plots
    for idx in episodes_to_plot:
        episode = episode_data[idx]
        _plot_single_episode(
            episode, 
            idx + 1, 
            individual_plots_dir / f"episode_{idx+1:03d}.png",
            room_size,
            env_config
        )

    num_individual_plots = len(episodes_to_plot)
    print(f"     ✓ {num_individual_plots} individual episode plots saved to: {individual_plots_dir}")
    
    return num_individual_plots


def _plot_single_episode(episode_data, episode_num, save_path, room_size, env_config):
    """Plot single episode trajectory with obstacles."""
    fig, ax = plt.subplots(figsize=(10, 12))
    
    trajectory = episode_data['trajectory']
    goal_pos = episode_data['goal_pos']
    spawn_pos = episode_data['spawn_pos']
    obstacle_positions = episode_data['obstacle_positions']
    obstacle_orientations = episode_data['obstacle_orientations']
    obstacle_shape_types = episode_data['obstacle_shape_types']
    success = episode_data['success']
    collided = episode_data['collided']
    fell = episode_data.get('fell', False)
    timeout = episode_data.get('timeout', False)
    steps = episode_data['steps']
    initial_distance = episode_data['initial_distance']
    
    # Calculate final distance
    final_distance = float(np.linalg.norm(goal_pos - trajectory[-1]))
    
    # Determine obstacle radius - handle both shape_config and simple radius formats
    if hasattr(env_config.obstacle_config, 'shape_config'):
        default_radius = env_config.obstacle_config.shape_config.circle_radius
    elif hasattr(env_config.obstacle_config, 'radius'):
        default_radius = env_config.obstacle_config.radius
    else:
        default_radius = 0.3  # Fallback default

    # Plot obstacles using shape information
    for i, obs_pos in enumerate(obstacle_positions):
        # For room-norm envs, obstacle_shape_types may be empty or all circles
        shape_type = 0  # Default to circle
        orientation = 0.0

        if obstacle_shape_types is not None and len(obstacle_shape_types) > 0 and i < len(obstacle_shape_types):
            shape_type = int(obstacle_shape_types[i])
        if obstacle_orientations is not None and len(obstacle_orientations) > 0 and i < len(obstacle_orientations):
            orientation = float(obstacle_orientations[i])

        # Use shape_config if available, otherwise use simple radius
        if hasattr(env_config.obstacle_config, 'shape_config'):
            shape_config = env_config.obstacle_config.shape_config

            if shape_type == 0:  # Circle
                patch = Circle((obs_pos[0], obs_pos[1]), shape_config.circle_radius,
                             color='brown', alpha=0.6, zorder=2,
                             label='Trees' if i == 0 else '')
            elif shape_type == 1:  # Rectangle
                width = shape_config.rectangle_width
                length = shape_config.rectangle_length
                corners = np.array([
                    [-width/2, -length/2], [width/2, -length/2],
                    [width/2, length/2], [-width/2, length/2]
                ])
                cos_theta = np.cos(orientation)
                sin_theta = np.sin(orientation)
                rotation_matrix = np.array([[cos_theta, -sin_theta],
                                           [sin_theta, cos_theta]])
                rotated_corners = corners @ rotation_matrix.T
                rotated_corners[:, 0] += obs_pos[0]
                rotated_corners[:, 1] += obs_pos[1]
                patch = Polygon(rotated_corners, closed=True,
                              color='brown', alpha=0.6, zorder=2,
                              label='Trees' if i == 0 else '')
            elif shape_type == 2:  # Ellipse
                patch = Ellipse((obs_pos[0], obs_pos[1]),
                              width=2*shape_config.ellipse_semi_major,
                              height=2*shape_config.ellipse_semi_minor,
                              angle=np.degrees(orientation),
                              color='brown', alpha=0.6, zorder=2,
                              label='Trees' if i == 0 else '')
            else:
                # Fallback to circle
                patch = Circle((obs_pos[0], obs_pos[1]), shape_config.circle_radius,
                             color='brown', alpha=0.6, zorder=2,
                             label='Trees' if i == 0 else '')
        else:
            # Simple format (room-norm): all obstacles are circles with uniform radius
            patch = Circle((obs_pos[0], obs_pos[1]), default_radius,
                         color='brown', alpha=0.6, zorder=2,
                         label='Trees' if i == 0 else '')

        ax.add_patch(patch)

    # Plot trajectory
    color = 'green' if success else ('red' if collided else 'orange')
    ax.plot(trajectory[:, 0], trajectory[:, 1], color=color, linewidth=2, alpha=0.8, zorder=3)

    # Plot start and goal
    ax.scatter(spawn_pos[0], spawn_pos[1], color='blue', marker='o', s=150, 
               edgecolor='black', linewidth=2, zorder=4, label='Start')
    ax.scatter(goal_pos[0], goal_pos[1], color='gold', marker='*', s=300, 
               edgecolor='black', linewidth=2, zorder=4, label='Goal')

    # Set room boundaries
    ax.set_xlim(-room_size[0]/2, room_size[0]/2)
    ax.set_ylim(-room_size[1]/2, room_size[1]/2)
    ax.set_aspect('equal')

    # Status and title with specific failure mode
    if success:
        status = 'SUCCESS'
    elif collided:
        status = 'COLLISION'
    elif fell:
        status = 'FALL'
    elif timeout:
        status = 'TIMEOUT'
    else:
        status = 'FAILED'
    
    title = f'Episode {episode_num} - {status}\n'
    title += f'Steps: {steps} | Initial Dist: {initial_distance:.1f}m | Final Dist: {final_distance:.2f}m'
    ax.set_title(title, fontsize=13, fontweight='bold')

    # Legend
    ax.legend(loc='upper right', fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_xlabel('X Position (m)', fontsize=12)
    ax.set_ylabel('Y Position (m)', fontsize=12)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
