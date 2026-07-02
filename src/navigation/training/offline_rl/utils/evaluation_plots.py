"""
Evaluation Plotting Utilities for Offline RL

This module contains plotting functions for visualizing evaluation results.
These functions are designed to match the output format of eval_forest_student.py
for consistent comparison between BC and offline RL methods.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, Polygon
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any


def plot_trajectory_heatmap(
    trajectories: List[np.ndarray],
    goal_positions: np.ndarray,
    successes: np.ndarray,
    collisions: np.ndarray,
    room_size: Tuple[float, float],
    save_path: str,
    obstacle_positions: Optional[np.ndarray] = None,
    num_episodes: Optional[int] = None,
    obstacle_positions_radius: float = 0.3
):
    """
    Create 2D heatmap of robot trajectories in forest.

    Args:
        trajectories: List of (N, 2+) arrays of robot positions per episode
        goal_positions: Array of goal positions
        successes: Boolean array of success per episode
        collisions: Boolean array of collision per episode
        room_size: (width, height) tuple
        save_path: Path to save figure
        obstacle_positions: Array of obstacle positions (only used when num_episodes == 1)
        num_episodes: Number of episodes (obstacles plotted only if == 1)
        obstacle_positions_radius: Radius of obstacles for plotting
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 8))

    # Plot all trajectories
    all_positions = []
    successful_positions = []
    failed_positions = []
    collision_positions = []

    for traj, success, collided in zip(trajectories, successes, collisions):
        positions = np.array(traj[:, :2])
        all_positions.extend(positions)

        if success:
            successful_positions.extend(positions)
        else:
            failed_positions.extend(positions)

        if collided:
            collision_positions.extend(positions)

    all_positions = np.array(all_positions)
    room_xdim, room_ydim = room_size

    # All trajectories heatmap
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

    # Success vs failure comparison
    # Downsample for performance when plotting many points
    max_points = 50000  # Limit total points to avoid slow rendering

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
    for goal in goal_positions:
        ax2.scatter(goal[0], goal[1], c='gold', s=100, marker='*',
                   edgecolor='black', linewidth=1, zorder=5)

    ax2.set_title('Success vs Failure Trajectories', fontsize=14, fontweight='bold')
    ax2.set_xlabel('X Position (m)')
    ax2.set_ylabel('Y Position (m)')
    ax2.set_xlim(-room_xdim/2, room_xdim/2)
    ax2.set_ylim(-room_ydim/2, room_ydim/2)
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc='upper right')

    # Add room boundaries
    ax2.axhline(y=room_ydim/2-1, color='red', linestyle='--', alpha=0.5)
    ax2.axhline(y=-room_ydim/2+1, color='red', linestyle='--', alpha=0.5)
    ax2.axvline(x=room_xdim/2-1, color='red', linestyle='--', alpha=0.5)
    ax2.axvline(x=-room_xdim/2+1, color='red', linestyle='--', alpha=0.5)

    # Plot obstacles only when evaluating a single episode (to avoid clutter)
    if num_episodes == 1 and obstacle_positions is not None:
        for obs_pos in obstacle_positions:
            circle = plt.Circle((obs_pos[0], obs_pos[1]), obstacle_positions_radius,
                              color='brown', alpha=0.6, zorder=3)
            ax1.add_patch(circle)
            circle2 = plt.Circle((obs_pos[0], obs_pos[1]), obstacle_positions_radius,
                               color='brown', alpha=0.6, zorder=3)
            ax2.add_patch(circle2)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_success_by_distance(
    initial_distances: np.ndarray,
    successes: np.ndarray,
    save_path: str
):
    """Plot success rate by initial distance bins."""
    fig, ax = plt.subplots(figsize=(10, 6))

    # Create distance bins
    max_dist = float(np.max(initial_distances))
    num_bins = int(np.ceil(max_dist / 5))  # 5m bins for forest
    bins = [(i*5, (i+1)*5) for i in range(num_bins)]

    bin_labels = []
    success_rates = []
    totals = []

    for min_dist, max_dist_bin in bins:
        mask = (initial_distances >= min_dist) & (initial_distances < max_dist_bin)
        bin_successes = successes[mask]

        if len(bin_successes) > 0:
            success_rate = float(np.mean(bin_successes) * 100)
            count = int(np.sum(mask))
        else:
            success_rate = 0.0
            count = 0

        bin_labels.append(f'{min_dist:.0f}-{max_dist_bin:.0f}m')
        success_rates.append(success_rate)
        totals.append(count)

    colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(bin_labels)))
    bars = ax.bar(bin_labels, success_rates, color=colors, edgecolor='black', linewidth=1.5)

    # Add value labels on bars
    for bar, rate, total in zip(bars, success_rates, totals):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 1,
               f'{rate:.1f}%\n(n={total})',
               ha='center', va='bottom', fontsize=9)

    ax.set_xlabel('Initial Distance Range', fontsize=12, fontweight='bold')
    ax.set_ylabel('Success Rate (%)', fontsize=12, fontweight='bold')
    ax.set_title('Policy Success Rate by Initial Distance (Forest)',
                fontsize=14, fontweight='bold')
    ax.set_ylim(0, 110)
    ax.grid(True, axis='y', alpha=0.3)
    ax.axhline(y=100, color='green', linestyle='--', alpha=0.5, label='Perfect')
    ax.legend(loc='upper right')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_time_distribution(
    steps_to_goal: np.ndarray,
    successes: np.ndarray,
    max_steps: int,
    save_path: str
):
    """Plot distribution of time to reach goal."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # Filter for successful episodes
    successful_steps = steps_to_goal[successes > 0]

    if len(successful_steps) > 0:
        # Histogram of time to goal
        ax1.hist(successful_steps, bins=30, color='skyblue',
                edgecolor='black', alpha=0.7)
        ax1.axvline(np.mean(successful_steps), color='red',
                   linestyle='--', linewidth=2, label=f'Mean: {np.mean(successful_steps):.1f}')
        ax1.set_xlabel('Steps to Goal', fontsize=12)
        ax1.set_ylabel('Number of Episodes', fontsize=12)
        ax1.set_title('Distribution of Time to Goal (Successful Episodes)',
                     fontsize=14, fontweight='bold')
        ax1.legend(loc='upper right')
        ax1.grid(True, alpha=0.3)

    # Cumulative success over time
    time_points = np.arange(0, max_steps, 100)
    cumulative_success = []

    for t in time_points:
        success_by_time = np.sum((steps_to_goal <= t) & (successes > 0))
        cumulative_success.append(success_by_time / len(successes) * 100)

    ax2.plot(time_points, cumulative_success, 'b-', linewidth=2, marker='o', markersize=3)
    ax2.fill_between(time_points, cumulative_success, alpha=0.3)
    ax2.set_xlabel('Steps', fontsize=12)
    ax2.set_ylabel('Cumulative Success Rate (%)', fontsize=12)
    ax2.set_title('Cumulative Success Rate Over Time',
                 fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(0, 105)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_command_distributions(
    commands: np.ndarray,
    save_path: str
):
    """
    Plot distribution of velocity commands.

    Args:
        commands: (num_episodes, max_steps, 3) array of velocity commands
        save_path: Path to save figure
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    labels = ['Forward Velocity (vx)', 'Lateral Velocity (vy)', 'Angular Velocity (vyaw)']
    colors = ['blue', 'green', 'red']

    for i, (ax, label, color) in enumerate(zip(axes, labels, colors)):
        # Flatten commands for this dimension
        dim_commands = commands[:, :, i].flatten()
        # Filter out NaN/zero padding if present
        dim_commands = dim_commands[~np.isnan(dim_commands)]
        dim_commands = dim_commands[dim_commands != 0]  # Remove zero padding

        if len(dim_commands) > 0:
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

    plt.suptitle('Policy Velocity Command Distributions (Forest)',
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_collision_analysis(
    collisions: np.ndarray,
    successes: np.ndarray,
    save_path: str
):
    """Plot collision analysis."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # Episode outcomes: Success, Failure (collision), Failure (other)
    # Note: Collision always causes failure (episode terminates), so "Success + Collision" is impossible
    success_count = int(np.sum(successes))
    failure_collision_count = int(np.sum((collisions > 0) & (successes == 0)))
    failure_other_count = int(np.sum((collisions == 0) & (successes == 0)))

    labels = ['Success\n(No Collision)', 'Failure\n(Collision)', 'Failure\n(Other Reasons)']
    sizes = [success_count, failure_collision_count, failure_other_count]
    colors = ['#2ecc71', '#c0392b', '#e74c3c']
    explode = (0.05, 0.05, 0.05 if failure_other_count > 0 else 0)

    ax1.pie(sizes, explode=explode, labels=labels, colors=colors, autopct='%1.1f%%',
            shadow=True, startangle=90)
    ax1.set_title('Episode Outcomes by Failure Type', fontsize=14, fontweight='bold')

    # Bar chart comparison - show collision rate relative to TOTAL episodes
    total_episodes = len(collisions)
    num_successful = int(np.sum(successes))
    num_failed = total_episodes - num_successful

    # Collision counts
    total_collisions = int(np.sum(collisions))
    successful_with_collision = int(np.sum((collisions > 0) & (successes > 0)))
    failed_with_collision = int(np.sum((collisions > 0) & (successes == 0)))

    categories = ['Total', 'Successful\nEpisodes', 'Failed\nEpisodes']
    collision_rates = [
        (total_collisions / total_episodes) * 100,  # Overall collision rate
        (successful_with_collision / total_episodes) * 100,  # Collision rate from successful episodes
        (failed_with_collision / total_episodes) * 100  # Collision rate from failed episodes
    ]

    bars = ax2.bar(categories, collision_rates, color=['blue', 'green', 'red'],
                   edgecolor='black', linewidth=2)

    # Add value labels with counts
    count_labels = [
        f'{total_collisions}/{total_episodes}',
        f'{successful_with_collision}/{num_successful}' if num_successful > 0 else '0/0',
        f'{failed_with_collision}/{num_failed}' if num_failed > 0 else '0/0'
    ]
    for bar, rate, count_label in zip(bars, collision_rates, count_labels):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + 1,
                f'{rate:.1f}%\n({count_label})', ha='center', va='bottom',
                fontsize=11, fontweight='bold')

    ax2.set_ylabel('Collision Rate (% of Total Episodes)', fontsize=12, fontweight='bold')
    ax2.set_title('Collision Contribution by Episode Outcome', fontsize=14, fontweight='bold')
    ax2.set_ylim(0, max(collision_rates) * 1.2 if max(collision_rates) > 0 else 10)
    ax2.grid(True, axis='y', alpha=0.3)
    ax2.axhline(y=10, color='orange', linestyle='--', alpha=0.5, label='Target <10%')
    ax2.legend(loc='upper right')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_individual_episode(
    trajectory: np.ndarray,
    goal_pos: np.ndarray,
    obstacle_positions: np.ndarray,
    spawn_pos: np.ndarray,
    success: bool,
    collided: bool,
    episode_num: int,
    steps: int,
    initial_distance: float,
    final_distance: float,
    room_size: Tuple[float, float],
    save_path: str,
    obstacle_radius: float = 0.3,
    obstacle_shapes: Optional[np.ndarray] = None
):
    """
    Plot single episode trajectory with obstacles.

    Args:
        trajectory: (N, 2) array of robot positions
        goal_pos: (2,) goal position
        obstacle_positions: (M, 2) array of obstacle positions
        spawn_pos: (2,) spawn position
        success: bool, whether episode succeeded
        collided: bool, whether robot collided
        episode_num: int, episode number
        steps: int, number of steps taken
        initial_distance: float, initial distance to goal
        final_distance: float, final distance to goal
        room_size: (width, height) tuple
        save_path: Path to save figure
        obstacle_radius: float, obstacle radius in meters (default: 0.3, used as fallback)
        obstacle_shapes: (M, 6) array of shape info [type, orientation, param1, param2, ...] or None
    """
    fig, ax = plt.subplots(figsize=(10, 12))

    # Plot obstacles (trees) - use shape information if available
    for i, obs_pos in enumerate(obstacle_positions):
        if obstacle_shapes is not None and i < len(obstacle_shapes):
            # Extract shape information
            shape_type = int(obstacle_shapes[i][0])  # 0=circle, 1=rectangle, 2=ellipse
            orientation = float(obstacle_shapes[i][1])  # radians
            param1 = float(obstacle_shapes[i][2])  # radius/width/semi-major
            param2 = float(obstacle_shapes[i][3])  # 0/length/semi-minor

            # Draw different shapes based on type
            if shape_type == 0:  # Circle
                patch = plt.Circle((obs_pos[0], obs_pos[1]), param1,
                                 color='brown', alpha=0.6, zorder=2,
                                 label='Circle' if i == 0 else '')
            elif shape_type == 1:  # Rectangle
                # Rectangle is defined by width (X) and length (Y)
                # Create rotated rectangle using polygon (compatible with all matplotlib versions)
                # Compute 4 corners of rectangle centered at origin
                corners = np.array([
                    [-param1/2, -param2/2],  # bottom-left
                    [param1/2, -param2/2],   # bottom-right
                    [param1/2, param2/2],    # top-right
                    [-param1/2, param2/2]    # top-left
                ])
                # Rotate corners
                cos_theta = np.cos(orientation)
                sin_theta = np.sin(orientation)
                rotation_matrix = np.array([[cos_theta, -sin_theta],
                                           [sin_theta, cos_theta]])
                rotated_corners = corners @ rotation_matrix.T
                # Translate to obstacle position
                rotated_corners[:, 0] += obs_pos[0]
                rotated_corners[:, 1] += obs_pos[1]
                # Create polygon patch
                patch = Polygon(rotated_corners, closed=True,
                              color='brown', alpha=0.6, zorder=2,
                              label='Rectangle' if i == 0 else '')
            elif shape_type == 2:  # Ellipse
                patch = Ellipse(
                    (obs_pos[0], obs_pos[1]),
                    width=2*param1,  # Full width (diameter)
                    height=2*param2,  # Full height (diameter)
                    angle=np.degrees(orientation),
                    color='brown', alpha=0.6, zorder=2,
                    label='Ellipse' if i == 0 else ''
                )
            else:
                # Fallback to circle if unknown shape type
                patch = plt.Circle((obs_pos[0], obs_pos[1]), obstacle_radius,
                                 color='brown', alpha=0.6, zorder=2,
                                 label='Trees' if i == 0 else '')
        else:
            # Fallback: draw all as circles if shape info not available
            patch = plt.Circle((obs_pos[0], obs_pos[1]), obstacle_radius,
                             color='brown', alpha=0.6, zorder=2,
                             label='Trees' if i == 0 else '')

        ax.add_patch(patch)

    # Plot trajectory
    traj = np.array(trajectory[:, :2])
    if success:
        color = 'green'
        status = 'SUCCESS'
    elif collided:
        color = 'orange'
        status = 'COLLISION'
    else:
        color = 'red'
        status = 'FAILED'

    ax.plot(traj[:, 0], traj[:, 1], color=color, linewidth=2.5,
            alpha=0.8, zorder=3, label='Robot Path')

    # Plot start position
    ax.scatter(spawn_pos[0], spawn_pos[1], c='blue', s=200,
              marker='o', edgecolor='black', linewidth=2,
              zorder=4, label='Start')

    # Plot end position
    ax.scatter(traj[-1, 0], traj[-1, 1], c=color, s=200,
              marker='X', edgecolor='black', linewidth=2,
              zorder=4, label='End')

    # Plot goal
    ax.scatter(goal_pos[0], goal_pos[1], c='gold', s=300,
              marker='*', edgecolor='black', linewidth=2,
              zorder=5, label='Goal')

    # Room boundaries
    room_xdim, room_ydim = room_size
    ax.axhline(y=room_ydim/2-1, color='red', linestyle='--', alpha=0.5, linewidth=1.5)
    ax.axhline(y=-room_ydim/2+1, color='red', linestyle='--', alpha=0.5, linewidth=1.5)
    ax.axvline(x=room_xdim/2-1, color='red', linestyle='--', alpha=0.5, linewidth=1.5)
    ax.axvline(x=-room_xdim/2+1, color='red', linestyle='--', alpha=0.5, linewidth=1.5)

    ax.set_xlim(-room_xdim/2, room_xdim/2)
    ax.set_ylim(-room_ydim/2, room_ydim/2)
    ax.set_xlabel('X Position (m)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Y Position (m)', fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal')

    # Title with status and metrics
    title = f'Episode {episode_num} - {status}\n'
    title += f'Steps: {steps} | Initial Dist: {initial_distance:.1f}m | Final Dist: {final_distance:.2f}m'
    ax.set_title(title, fontsize=13, fontweight='bold')

    # Legend
    ax.legend(loc='upper right', fontsize=10, framealpha=0.9)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def generate_all_plots(
    episode_data: List[Dict[str, Any]],
    output_dir: Path,
    room_size: Tuple[float, float],
    max_steps: int,
    obstacle_radius: float = 0.3,
    num_individual_episodes: int = 10,
    random_seed: int = 42
):
    """
    Generate all evaluation plots from episode data.

    Args:
        episode_data: List of episode dictionaries containing:
            - 'trajectory': (N, 2+) robot positions
            - 'goal_position': (2,) goal position
            - 'success': bool
            - 'collided': bool
            - 'steps': int
            - 'initial_distance': float
            - 'final_distance': float
            - 'spawn_position': (2,)
            - 'obstacle_positions': (M, 2)
            - 'velocity_commands': (N, 3) optional
            - 'obstacle_shapes': (M, 6) optional
        output_dir: Directory to save plots
        room_size: (width, height) tuple
        max_steps: Maximum steps per episode
        obstacle_radius: Obstacle radius for plotting
        num_individual_episodes: Number of individual episodes to plot
        random_seed: Random seed for episode selection
    """
    # Create plots directory
    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    individual_dir = plots_dir / "individual_episodes"
    individual_dir.mkdir(parents=True, exist_ok=True)

    # Extract arrays from episode data
    trajectories = [ep['trajectory'] for ep in episode_data]
    goal_positions = np.array([ep['goal_position'] for ep in episode_data])
    successes = np.array([ep['success'] for ep in episode_data], dtype=float)
    collisions = np.array([ep['collided'] for ep in episode_data], dtype=float)
    steps_to_goal = np.array([ep['steps'] for ep in episode_data])
    initial_distances = np.array([ep['initial_distance'] for ep in episode_data])

    # Check if velocity commands are available
    has_commands = 'velocity_commands' in episode_data[0] and episode_data[0]['velocity_commands'] is not None

    print("Generating aggregate plots...")

    # 1. Trajectory heatmap
    plot_trajectory_heatmap(
        trajectories, goal_positions, successes, collisions,
        room_size, str(plots_dir / "trajectory_heatmap.png"),
        num_episodes=len(episode_data)
    )
    print("  - trajectory_heatmap.png")

    # 2. Success by distance
    plot_success_by_distance(
        initial_distances, successes,
        str(plots_dir / "success_by_distance.png")
    )
    print("  - success_by_distance.png")

    # 3. Time distribution
    plot_time_distribution(
        steps_to_goal, successes, max_steps,
        str(plots_dir / "time_distribution.png")
    )
    print("  - time_distribution.png")

    # 4. Command distributions (if available)
    if has_commands:
        # Pad commands to same length
        max_len = max(len(ep['velocity_commands']) for ep in episode_data)
        commands = np.zeros((len(episode_data), max_len, 3))
        for i, ep in enumerate(episode_data):
            cmd = ep['velocity_commands']
            commands[i, :len(cmd), :] = cmd

        plot_command_distributions(
            commands,
            str(plots_dir / "command_distributions.png")
        )
        print("  - command_distributions.png")

    # 5. Collision analysis
    plot_collision_analysis(
        collisions, successes,
        str(plots_dir / "collision_analysis.png")
    )
    print("  - collision_analysis.png")

    # 6. Individual episode plots
    print(f"Generating individual episode plots ({num_individual_episodes} episodes)...")

    # Select episodes to plot
    num_episodes = len(episode_data)
    if num_episodes <= num_individual_episodes:
        selected_indices = list(range(num_episodes))
    else:
        np.random.seed(random_seed)
        selected_indices = np.random.choice(num_episodes, num_individual_episodes, replace=False)
        selected_indices = sorted(selected_indices)

    for idx in selected_indices:
        ep = episode_data[idx]
        obstacle_shapes = ep.get('obstacle_shapes', None)

        plot_individual_episode(
            trajectory=ep['trajectory'],
            goal_pos=ep['goal_position'],
            obstacle_positions=ep['obstacle_positions'],
            spawn_pos=ep['spawn_position'],
            success=ep['success'],
            collided=ep['collided'],
            episode_num=idx,
            steps=ep['steps'],
            initial_distance=ep['initial_distance'],
            final_distance=ep['final_distance'],
            room_size=room_size,
            save_path=str(individual_dir / f"episode_{idx+1:03d}.png"),
            obstacle_radius=obstacle_radius,
            obstacle_shapes=obstacle_shapes
        )

    print(f"  - {len(selected_indices)} individual episode plots saved")

    return plots_dir
