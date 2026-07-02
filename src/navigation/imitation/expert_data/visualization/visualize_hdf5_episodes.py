"""
Visualize episodes from HDF5 demonstration files.

Shows:
- Robot trajectory (path over time)
- LIDAR readings (reveals obstacles and walls)
- Goal position
- Predicted trajectory waypoints (if trajectory file)

Usage:
    python src/navigation/imitation/forest/visualize_hdf5_episodes.py \
        experiment_for_paper/data/astar_demos_30x30.hdf5 \
        --output-dir experiment_for_paper/data/visualization/from_hdf5/demos_30x30 \
        --num-episodes 5 \
        --room-xdim 30 --room-ydim 30
"""

import h5py
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from pathlib import Path
import typer
from typing import Optional

app = typer.Typer()


def denormalize_position(pos_norm: np.ndarray, room_xdim: float, room_ydim: float) -> np.ndarray:
    """Convert normalized position to world coordinates (centered at origin)."""
    # Normalized: pos_norm = pos / room_dim (so range is roughly -0.5 to 0.5)
    # Actually the environment uses: pos_norm = pos / room_dim where pos is in [-dim/2, dim/2]
    # So pos = pos_norm * room_dim
    pos_world = np.zeros_like(pos_norm)
    pos_world[..., 0] = pos_norm[..., 0] * room_xdim
    pos_world[..., 1] = pos_norm[..., 1] * room_ydim
    return pos_world


def compute_goal_position(robot_pos: np.ndarray, goal_dir: np.ndarray,
                          norm_dist: float, room_diagonal: float) -> np.ndarray:
    """Compute goal position from robot position, direction and normalized distance.

    Args:
        robot_pos: Robot position [x, y] in world frame
        goal_dir: Goal direction unit vector in WORLD frame pointing from robot to goal
        norm_dist: Normalized distance to goal (actual_dist / room_diagonal)
        room_diagonal: Room diagonal length

    Returns:
        goal_pos: Goal position [x, y] in world frame
    """
    # norm_dist = actual_dist / room_diagonal
    actual_dist = norm_dist * room_diagonal
    goal_pos = robot_pos + goal_dir * actual_dist
    return goal_pos


def compute_lidar_endpoints(robot_pos: np.ndarray, heading: float,
                            lidar_readings: np.ndarray, max_range: float = 10.0) -> np.ndarray:
    """
    Compute LIDAR ray endpoints in world coordinates.

    Args:
        robot_pos: Robot position [x, y] in world frame
        heading: Robot heading (radians)
        lidar_readings: 64 LIDAR readings (normalized: 1.0=close, 0.0=far)
        max_range: Maximum LIDAR range in meters

    Returns:
        endpoints: (64, 2) array of ray endpoints in world coordinates
    """
    num_rays = len(lidar_readings)
    # LIDAR angles: starts at 0 (forward), goes counter-clockwise through 2π
    # In robot frame, then rotated to world frame by adding heading
    angles_robot_frame = np.linspace(0, 2 * np.pi, num_rays, endpoint=False)
    angles_world_frame = angles_robot_frame + heading

    # Convert normalized readings to actual distances
    # Normalization is: 1.0 = close (0m), 0.0 = far (max_range)
    # So actual distance = (1.0 - normalized) * max_range
    distances = (1.0 - lidar_readings) * max_range

    # Compute endpoints
    endpoints = np.zeros((num_rays, 2))
    endpoints[:, 0] = robot_pos[0] + distances * np.cos(angles_world_frame)
    endpoints[:, 1] = robot_pos[1] + distances * np.sin(angles_world_frame)

    return endpoints


def visualize_episode(
    observations: np.ndarray,
    actions: np.ndarray,
    episode_idx: int,
    output_path: Path,
    room_xdim: float,
    room_ydim: float,
    trajectories: Optional[np.ndarray] = None,
    lidar_steps: int = 20,  # Number of timesteps to show LIDAR
):
    """Visualize a single episode."""
    room_diagonal = np.sqrt(room_xdim**2 + room_ydim**2)
    x_min, x_max = -room_xdim / 2, room_xdim / 2
    y_min, y_max = -room_ydim / 2, room_ydim / 2

    num_steps = len(observations)

    # Extract data from observations
    goal_dirs = observations[:, 0:2]
    norm_dists = observations[:, 2]
    robot_pos_norm = observations[:, 3:5]
    headings = observations[:, 5]
    lidar_readings = observations[:, 6:70]

    # Denormalize robot positions
    robot_positions = denormalize_position(robot_pos_norm, room_xdim, room_ydim)

    # Compute goal position (use LAST timestep - most accurate since robot is closest to goal)
    goal_pos = compute_goal_position(robot_positions[-1], goal_dirs[-1],
                                     norm_dists[-1], room_diagonal)

    # Create figure
    fig, ax = plt.subplots(1, 1, figsize=(12, 12 * room_ydim / room_xdim))

    # Room boundaries (walls)
    ax.plot([x_min, x_max, x_max, x_min, x_min],
            [y_min, y_min, y_max, y_max, y_min],
            'k-', linewidth=3, label='Walls')

    # Plot LIDAR readings at selected timesteps (to show obstacles)
    lidar_indices = np.linspace(0, num_steps - 1, lidar_steps, dtype=int)

    for idx in lidar_indices:
        robot_pos = robot_positions[idx]
        heading = headings[idx]
        lidar = lidar_readings[idx]

        endpoints = compute_lidar_endpoints(robot_pos, heading, lidar)

        # Draw rays as thin lines (only for obstacle hits, not max range)
        # lidar: 1.0 = close (0m), 0.0 = far (max_range)
        # So obstacle hit when lidar > 0.05 (i.e., distance < 9.5m)
        for i, endpoint in enumerate(endpoints):
            if lidar[i] > 0.05:  # Obstacle detected (not at max range)
                ax.plot([robot_pos[0], endpoint[0]],
                       [robot_pos[1], endpoint[1]],
                       'brown', alpha=0.1, linewidth=0.5)

        # Draw obstacle points (LIDAR hits)
        obstacle_mask = lidar > 0.05  # Obstacle hit (not at max range)
        if np.any(obstacle_mask):
            obstacle_endpoints = endpoints[obstacle_mask]
            ax.scatter(obstacle_endpoints[:, 0], obstacle_endpoints[:, 1],
                      c='brown', s=3, alpha=0.3)

    # Plot robot trajectory
    ax.plot(robot_positions[:, 0], robot_positions[:, 1],
           'b-', linewidth=2, alpha=0.8, label=f'Robot path ({num_steps} steps)')

    # Mark start and end positions
    ax.scatter(robot_positions[0, 0], robot_positions[0, 1],
              c='green', s=200, marker='^', edgecolors='black',
              linewidths=2, label='Start', zorder=10)
    ax.scatter(robot_positions[-1, 0], robot_positions[-1, 1],
              c='blue', s=150, marker='o', edgecolors='black',
              linewidths=2, label='End', zorder=10)

    # Plot goal
    ax.scatter(goal_pos[0], goal_pos[1], c='red', s=200, marker='*',
              edgecolors='black', linewidths=2, label='Goal', zorder=10)

    # Plot predicted trajectory at a few timesteps (if available)
    if trajectories is not None:
        traj_indices = np.linspace(0, num_steps - 1, 5, dtype=int)
        for idx in traj_indices:
            robot_pos = robot_positions[idx]
            heading = headings[idx]
            traj = trajectories[idx].reshape(-1, 2)  # (10, 2)

            # Convert from robot-relative to world frame
            cos_h, sin_h = np.cos(heading), np.sin(heading)
            rot_matrix = np.array([[cos_h, -sin_h], [sin_h, cos_h]])
            traj_world = robot_pos + (rot_matrix @ traj.T).T

            ax.plot(traj_world[:, 0], traj_world[:, 1],
                   'g--', linewidth=1, alpha=0.5)
            ax.scatter(traj_world[:, 0], traj_world[:, 1],
                      c='green', s=10, alpha=0.5)

    # Calculate statistics
    path_length = np.sum(np.linalg.norm(np.diff(robot_positions, axis=0), axis=1))
    straight_dist = np.linalg.norm(goal_pos - robot_positions[0])
    final_dist = np.linalg.norm(goal_pos - robot_positions[-1])
    efficiency = straight_dist / path_length if path_length > 0 else 0
    success = final_dist < 1.0  # Within 1m of goal

    # Set axis limits
    margin = 1.0
    ax.set_xlim(x_min - margin, x_max + margin)
    ax.set_ylim(y_min - margin, y_max + margin)
    ax.set_aspect('equal')
    ax.set_xlabel('X (m)', fontsize=12)
    ax.set_ylabel('Y (m)', fontsize=12)

    status = "✓ SUCCESS" if success else f"✗ FAILED (dist={final_dist:.1f}m)"
    ax.set_title(f'Episode {episode_idx} - {room_xdim}m × {room_ydim}m room - {status}\n'
                f'Path: {path_length:.1f}m, Straight: {straight_dist:.1f}m, '
                f'Efficiency: {efficiency:.2f}, Steps: {num_steps}',
                fontsize=11)
    ax.legend(loc='upper right', fontsize=9)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

    return success


@app.command()
def main(
    hdf5_file: str = typer.Argument(..., help="Path to HDF5 demonstration file"),
    output_dir: str = typer.Option(
        None, "--output-dir", "-o",
        help="Output directory for visualizations"
    ),
    num_episodes: int = typer.Option(
        5, "--num-episodes", "-n",
        help="Number of episodes to visualize"
    ),
    room_xdim: float = typer.Option(
        30.0, "--room-xdim",
        help="Room x-dimension in meters"
    ),
    room_ydim: float = typer.Option(
        30.0, "--room-ydim",
        help="Room y-dimension in meters"
    ),
    trajectory_file: str = typer.Option(
        None, "--trajectory-file", "-t",
        help="Optional trajectory HDF5 file for predicted waypoints"
    ),
    indices: Optional[str] = typer.Option(
        None, "--indices", "-i",
        help="Specific episode indices (comma-separated)"
    ),
):
    """Visualize episodes from HDF5 demonstration files."""

    print(f"Loading demonstrations from: {hdf5_file}")

    with h5py.File(hdf5_file, 'r') as f:
        observations = f['observations'][:]
        actions = f['actions'][:] if 'actions' in f else None
        episode_starts = f['episode_starts'][:]

    # Infer room size from filename only if using defaults (30.0, 30.0)
    # Command-line args take precedence
    hdf5_path = Path(hdf5_file)
    if room_xdim == 30.0 and room_ydim == 30.0:
        # Only infer if using defaults
        if '30x60' in hdf5_path.name:
            room_xdim, room_ydim = 30.0, 60.0
        elif '60x60' in hdf5_path.name:
            room_xdim, room_ydim = 60.0, 60.0
        # else keep 30x30 default

    num_total_episodes = len(episode_starts) - 1 if episode_starts[-1] < len(observations) else len(episode_starts)

    # Handle episode_starts that doesn't include final index
    if len(episode_starts) == num_total_episodes:
        episode_starts = np.append(episode_starts, len(observations))

    print(f"  Total timesteps: {len(observations)}")
    print(f"  Total episodes: {num_total_episodes}")
    print(f"  Room size: {room_xdim}m × {room_ydim}m")

    # Load trajectory file if provided
    trajectories = None
    if trajectory_file:
        print(f"  Loading trajectories from: {trajectory_file}")
        with h5py.File(trajectory_file, 'r') as f:
            trajectories = f['trajectories'][:]

    # Determine output directory
    if output_dir is None:
        output_dir = hdf5_path.parent / "visualization" / "from_hdf5" / hdf5_path.stem

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    print(f"  Output directory: {output_path}")

    # Determine which episodes to visualize
    if indices:
        selected_indices = [int(i.strip()) for i in indices.split(',')]
    else:
        selected_indices = np.linspace(0, num_total_episodes - 1, num_episodes, dtype=int).tolist()

    print(f"\nVisualizing {len(selected_indices)} episodes...")

    successes = 0
    for i, ep_idx in enumerate(selected_indices):
        if ep_idx >= num_total_episodes:
            print(f"  Warning: Episode {ep_idx} out of range, skipping")
            continue

        # Extract episode data
        start = episode_starts[ep_idx]
        end = episode_starts[ep_idx + 1] if ep_idx + 1 < len(episode_starts) else len(observations)

        ep_obs = observations[start:end]
        ep_actions = actions[start:end] if actions is not None else None
        ep_traj = trajectories[start:end] if trajectories is not None else None

        output_file = output_path / f"episode_{ep_idx:05d}.png"

        success = visualize_episode(
            observations=ep_obs,
            actions=ep_actions,
            episode_idx=ep_idx,
            output_path=output_file,
            room_xdim=room_xdim,
            room_ydim=room_ydim,
            trajectories=ep_traj,
        )

        if success:
            successes += 1

        status = "✓" if success else "✗"
        print(f"  [{i+1}/{len(selected_indices)}] {status} Episode {ep_idx}: {len(ep_obs)} steps -> {output_file.name}")

    print(f"\n✓ Visualizations saved to: {output_path}")
    print(f"  Success rate: {successes}/{len(selected_indices)} episodes")


if __name__ == "__main__":
    app()
