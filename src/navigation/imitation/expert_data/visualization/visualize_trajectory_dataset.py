#!/usr/bin/env python3
"""
Visualize ground truth trajectory data from trajectory HDF5 files.

Shows:
- Robot path through the episode
- Ground truth trajectory waypoints at regular intervals
- LIDAR readings
- Goal direction
"""

import h5py
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from pathlib import Path
import typer
from typing import Optional, List

app = typer.Typer(help="Visualize trajectory dataset from HDF5 files")


def visualize_episode(
    observations: np.ndarray,
    trajectories: np.ndarray,
    episode_idx: int,
    output_path: Path,
    room_xdim: float = 30.0,
    room_ydim: float = 60.0,
    sample_interval: int = 50,
    trajectory_horizon: int = 10,
):
    """
    Visualize a single episode from trajectory dataset.

    Args:
        observations: (T, 70) array of observations
        trajectories: (T, 20) array of trajectory waypoints
        episode_idx: Episode number for labeling
        output_path: Where to save the plot
        room_xdim: Room x dimension for denormalization
        room_ydim: Room y dimension for denormalization
        sample_interval: Show trajectory prediction every N steps
        trajectory_horizon: Number of waypoints (default 10)
    """
    T = len(observations)

    # Extract positions and headings from observations
    # Observation format: [goal_dir(2), norm_dist(1), pos_norm(2), heading(1), lidar(64)]
    robot_x_norm = observations[:, 3]
    robot_y_norm = observations[:, 4]
    headings = observations[:, 5]
    lidar = observations[:, 6:70]  # 64 LIDAR readings

    # Denormalize positions
    robot_x = robot_x_norm * room_xdim
    robot_y = robot_y_norm * room_ydim

    # Compute goal position from last timestep
    goal_dir = observations[-1, :2]  # (dx, dy) normalized direction
    norm_dist = observations[-1, 2]  # normalized distance
    room_diagonal = np.sqrt(room_xdim**2 + room_ydim**2)
    goal_distance = norm_dist * room_diagonal
    goal_x = robot_x[-1] + goal_dir[0] * goal_distance
    goal_y = robot_y[-1] + goal_dir[1] * goal_distance

    # Create figure
    fig, ax = plt.subplots(figsize=(12, 12))

    # Plot room boundary
    ax.plot([-room_xdim/2, room_xdim/2, room_xdim/2, -room_xdim/2, -room_xdim/2],
            [-room_ydim/2, -room_ydim/2, room_ydim/2, room_ydim/2, -room_ydim/2],
            'k-', linewidth=2, label='Room boundary')

    # Plot robot path
    ax.plot(robot_x, robot_y, 'b-', linewidth=1.5, alpha=0.7, label='Robot path')

    # Plot start and end positions
    ax.scatter(robot_x[0], robot_y[0], c='green', s=200, marker='o',
               zorder=10, label='Start', edgecolors='black')
    ax.scatter(robot_x[-1], robot_y[-1], c='blue', s=200, marker='s',
               zorder=10, label='End', edgecolors='black')

    # Plot goal
    ax.scatter(goal_x, goal_y, c='red', s=300, marker='*',
               zorder=10, label='Goal', edgecolors='black')

    # Color map for time progression
    cmap = plt.cm.viridis

    # Plot trajectory predictions at sample intervals
    sample_indices = list(range(0, T, sample_interval))
    n_samples = len(sample_indices)

    for i, t in enumerate(sample_indices):
        color = cmap(i / max(n_samples - 1, 1))

        # Get robot state at this time
        rx, ry = robot_x[t], robot_y[t]
        heading = headings[t]

        # Get trajectory waypoints (in robot frame)
        traj = trajectories[t].reshape(trajectory_horizon, 2)

        # Transform from robot frame to world frame
        cos_h = np.cos(heading)
        sin_h = np.sin(heading)

        world_waypoints = []
        for wx_robot, wy_robot in traj:
            # Rotate from robot frame to world frame
            wx_world = cos_h * wx_robot - sin_h * wy_robot + rx
            wy_world = sin_h * wx_robot + cos_h * wy_robot + ry
            world_waypoints.append([wx_world, wy_world])
        world_waypoints = np.array(world_waypoints)

        # Plot robot position at this sample
        ax.scatter(rx, ry, c=[color], s=60, marker='o',
                   edgecolors='black', linewidth=0.5, zorder=6)

        # Plot trajectory waypoints
        ax.plot(world_waypoints[:, 0], world_waypoints[:, 1], 'o-',
                color=color, linewidth=1.5, markersize=4, alpha=0.6, zorder=4)

    # Add colorbar
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, T))
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, shrink=0.6, label='Time Step')

    # Also visualize LIDAR at a few sample points
    for t in [0, T//2, T-1]:
        rx, ry = robot_x[t], robot_y[t]
        heading = headings[t]
        lidar_readings = lidar[t]

        # LIDAR angles (64 beams, 360 degrees, starting forward)
        num_rays = 64
        max_range = 10.0
        angles_robot = np.linspace(0, 2 * np.pi, num_rays, endpoint=False)
        angles_world = angles_robot + heading

        # Convert LIDAR readings to distances (1.0 = close, 0.0 = far)
        distances = (1.0 - lidar_readings) * max_range

        # Only plot obstacle hits (not max range)
        obstacle_mask = lidar_readings > 0.05

        if np.any(obstacle_mask):
            obs_angles = angles_world[obstacle_mask]
            obs_distances = distances[obstacle_mask]

            obs_x = rx + obs_distances * np.cos(obs_angles)
            obs_y = ry + obs_distances * np.sin(obs_angles)

            alpha = 0.3 if t == T//2 else 0.5
            ax.scatter(obs_x, obs_y, c='brown', s=10, alpha=alpha, zorder=2)

    # Labels and formatting
    ax.set_xlabel('X Position (m)', fontsize=12)
    ax.set_ylabel('Y Position (m)', fontsize=12)
    ax.set_title(f'Episode {episode_idx}: Trajectory Dataset Visualization\n'
                 f'{T} steps, room {room_xdim}m x {room_ydim}m, '
                 f'trajectory samples every {sample_interval} steps',
                 fontsize=12)
    ax.legend(loc='upper right', fontsize=9)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)

    # Set axis limits with margin
    margin = 2
    ax.set_xlim(-room_xdim/2 - margin, room_xdim/2 + margin)
    ax.set_ylim(-room_ydim/2 - margin, room_ydim/2 + margin)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

    return True


@app.command()
def main(
    hdf5_file: str = typer.Argument(..., help="Path to trajectory HDF5 file"),
    output_dir: str = typer.Option(None, "-o", "--output-dir", help="Output directory"),
    num_episodes: int = typer.Option(5, "-n", "--num-episodes", help="Number of episodes to visualize"),
    room_xdim: float = typer.Option(30.0, "--room-xdim", help="Room x dimension (meters)"),
    room_ydim: float = typer.Option(60.0, "--room-ydim", help="Room y dimension (meters)"),
    sample_interval: int = typer.Option(50, "--sample-interval", help="Show trajectory every N steps"),
    indices: Optional[str] = typer.Option(None, "-i", "--indices", help="Specific episode indices (comma-separated)"),
):
    """
    Visualize trajectory dataset from HDF5 files.

    Shows robot path with ground truth trajectory waypoints at regular intervals.
    """
    hdf5_path = Path(hdf5_file)

    if output_dir is None:
        output_dir = hdf5_path.parent / "visualization" / "from_trajectory"
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    print(f"Loading trajectory dataset from: {hdf5_path}")

    with h5py.File(hdf5_path, 'r') as f:
        observations = f['observations'][:]
        trajectories = f['trajectories'][:]
        episode_starts = f['episode_starts'][:]

    n_episodes = len(episode_starts)
    n_samples = len(observations)
    trajectory_dim = trajectories.shape[1]
    trajectory_horizon = trajectory_dim // 2

    print(f"  Total samples: {n_samples:,}")
    print(f"  Total episodes: {n_episodes}")
    print(f"  Trajectory horizon: {trajectory_horizon} waypoints")
    print(f"  Room size: {room_xdim}m x {room_ydim}m")
    print(f"  Output directory: {output_path}")

    # Determine which episodes to visualize
    if indices:
        episode_indices = [int(x.strip()) for x in indices.split(',')]
    else:
        # Evenly spaced episodes
        if num_episodes >= n_episodes:
            episode_indices = list(range(n_episodes))
        else:
            step = n_episodes // num_episodes
            episode_indices = [i * step for i in range(num_episodes)]

    print(f"\nVisualizing {len(episode_indices)} episodes...")

    for i, ep_idx in enumerate(episode_indices):
        if ep_idx >= n_episodes:
            print(f"  [!] Episode {ep_idx} out of range, skipping")
            continue

        # Get episode boundaries
        start_idx = episode_starts[ep_idx]
        end_idx = episode_starts[ep_idx + 1] if ep_idx + 1 < n_episodes else n_samples

        # Extract episode data
        ep_obs = observations[start_idx:end_idx]
        ep_traj = trajectories[start_idx:end_idx]

        ep_length = len(ep_obs)
        output_file = output_path / f"episode_{ep_idx:05d}.png"

        success = visualize_episode(
            ep_obs, ep_traj, ep_idx, output_file,
            room_xdim=room_xdim, room_ydim=room_ydim,
            sample_interval=sample_interval,
            trajectory_horizon=trajectory_horizon
        )

        status = "ok" if success else "FAILED"
        print(f"  [{i+1}/{len(episode_indices)}] Episode {ep_idx}: {ep_length} steps -> {output_file.name} ({status})")

    print(f"\nVisualizations saved to: {output_path}")


if __name__ == "__main__":
    app()
