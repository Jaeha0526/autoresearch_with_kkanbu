"""
Visualize trajectory dataset episodes.
Shows expert's predicted trajectory waypoints overlaid on actual robot path.
"""

import h5py
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import sys

def load_episode_data(hdf5_path, episode_idx=0):
    """
    Load a single episode from trajectory HDF5 dataset.

    Args:
        hdf5_path: Path to HDF5 file
        episode_idx: Which episode to extract (0-indexed)

    Returns:
        episode_data: Dict with observations, actions (trajectories), and metadata
    """
    with h5py.File(hdf5_path, 'r') as f:
        observations = f['observations'][:]
        trajectories = f['trajectories'][:]
        episode_starts = f['episode_starts'][:]

        # Get start and end indices for this episode
        start_idx = episode_starts[episode_idx]
        end_idx = episode_starts[episode_idx + 1]

        episode_obs = observations[start_idx:end_idx]
        episode_traj = trajectories[start_idx:end_idx]

        print(f"Dataset keys: {list(f.keys())}")
        print(f"Observations shape: {observations.shape}")
        print(f"Trajectories shape: {trajectories.shape}")
        print(f"Episode starts shape: {episode_starts.shape}")
        print(f"\nEpisode {episode_idx}:")
        print(f"  Start: {start_idx}, End: {end_idx}")
        print(f"  Length: {end_idx - start_idx} steps")
        print(f"\nObservation sample (first step):")
        print(f"  Shape: {episode_obs[0].shape}")
        print(f"\nTrajectory sample (first step):")
        print(f"  Shape: {episode_traj[0].shape}")
        print(f"  Trajectory waypoints: {episode_traj[0]}")

        return {
            'observations': episode_obs,
            'trajectories': episode_traj,
            'length': end_idx - start_idx,
            'start_idx': start_idx,
            'end_idx': end_idx
        }

def extract_trajectory_from_observations(observations):
    """
    Extract robot trajectory from navigation observations.

    Navigation observation is 70D:
    [goal_direction_x, goal_direction_y, normalized_distance,
     robot_pos_x, robot_pos_y, robot_heading, lidar_0, ..., lidar_63]
    """
    # Robot position is indices 3, 4
    trajectory = observations[:, 3:5]  # [N, 2] (x, y positions)
    robot_heading = observations[:, 5]  # [N] heading angles

    # Goal direction and distance
    goal_direction = observations[:, 0:2]  # [N, 2] unit vector to goal
    normalized_distance = observations[:, 2]  # [N] normalized distance

    # LIDAR readings (64 beams, indices 6-69)
    lidar_readings = observations[:, 6:70]  # [N, 64]

    return trajectory, robot_heading, goal_direction, normalized_distance, lidar_readings

def compute_goal_position(trajectory, goal_direction, normalized_distance, room_xdim=30.0, room_ydim=60.0):
    """
    Compute goal position from trajectory and observations.
    """
    # Use first step
    robot_pos = trajectory[0]
    goal_dir = goal_direction[0]
    norm_dist = normalized_distance[0]

    # Denormalize distance (room diagonal = sqrt(30^2 + 60^2) = 67.08m)
    room_diagonal = np.sqrt(room_xdim**2 + room_ydim**2)
    actual_distance = norm_dist * room_diagonal

    # Goal = robot_pos + direction * distance
    goal_pos = robot_pos + goal_dir * actual_distance

    return goal_pos

def lidar_to_obstacle_points(robot_pos, robot_heading, lidar_readings, lidar_max_range=10.0):
    """
    Convert LIDAR readings to obstacle detection points in global frame.
    """
    num_beams = len(lidar_readings)
    beam_angles = np.linspace(0, 2*np.pi, num_beams, endpoint=False)

    # Convert to global frame
    global_angles = beam_angles + robot_heading

    # Denormalize LIDAR readings
    distances = (1.0 - lidar_readings) * lidar_max_range

    # Filter out max_range readings (no obstacle detected)
    valid_mask = distances < (lidar_max_range - 0.01)

    # Compute obstacle positions
    obstacle_x = robot_pos[0] + distances[valid_mask] * np.cos(global_angles[valid_mask])
    obstacle_y = robot_pos[1] + distances[valid_mask] * np.sin(global_angles[valid_mask])

    obstacle_points = np.stack([obstacle_x, obstacle_y], axis=-1)

    return obstacle_points

def visualize_trajectory_episode(hdf5_path, episode_idx=0, output_path=None, sample_every=5,
                                  num_steps_to_show=5, trajectory_scale=1.0):
    """
    Visualize a trajectory episode with expert's predicted waypoints.

    Args:
        hdf5_path: Path to trajectory HDF5 dataset
        episode_idx: Which episode to visualize
        output_path: Where to save the plot
        sample_every: Sample LIDAR every N steps for obstacle detection
        num_steps_to_show: How many steps to visualize expert trajectories
        trajectory_scale: Scale factor for trajectory waypoints (default 1.0 for position-based,
                         use 5.0 for normalized trajectories)
    """
    # Load episode
    episode_data = load_episode_data(hdf5_path, episode_idx)

    # Extract trajectory and LIDAR data
    trajectory, headings, goal_direction, norm_distance, lidar_readings = extract_trajectory_from_observations(
        episode_data['observations']
    )

    # Extract expert trajectory predictions
    expert_trajectories = episode_data['trajectories']  # [N, 20] for horizon=10
    horizon = expert_trajectories.shape[1] // 2  # 20 / 2 = 10 waypoints

    # Extract spawn and goal positions
    spawn_pos = trajectory[0]

    # Compute goal position
    room_xdim = 30.0
    room_ydim = 60.0
    room_diagonal = np.sqrt(room_xdim**2 + room_ydim**2)
    final_distance_from_obs = norm_distance[-1] * room_diagonal
    success = final_distance_from_obs < 0.8

    goal_pos = compute_goal_position(trajectory, goal_direction, norm_distance, room_xdim, room_ydim)

    print(f"\nEpisode Info:")
    print(f"  Spawn position: {spawn_pos}")
    print(f"  Goal position (estimated): {goal_pos}")
    print(f"  End position: {trajectory[-1]}")
    print(f"  Final distance: {final_distance_from_obs:.3f}m")
    print(f"  Success: {success}")
    print(f"  Trajectory horizon: {horizon} waypoints")
    print(f"  Trajectory scale: ±{trajectory_scale}m")

    # Extract obstacle detections from LIDAR
    print(f"\nExtracting obstacle detections from LIDAR...")
    print(f"  Sampling every {sample_every} steps from {len(trajectory)} total steps")
    all_obstacle_points = []
    for i in range(0, len(trajectory), sample_every):
        obstacle_points = lidar_to_obstacle_points(
            trajectory[i], headings[i], lidar_readings[i]
        )
        if len(obstacle_points) > 0:
            all_obstacle_points.append(obstacle_points)

    if all_obstacle_points:
        all_obstacle_points = np.vstack(all_obstacle_points)
        print(f"  Total detections: {len(all_obstacle_points)}")
    else:
        all_obstacle_points = np.array([]).reshape(0, 2)
        print(f"  No obstacles detected")

    # Create visualization
    fig, ax = plt.subplots(figsize=(10, 16))

    # Room boundaries
    room_x_min = -room_xdim / 2
    room_x_max = room_xdim / 2
    room_y_min = -room_ydim / 2
    room_y_max = room_ydim / 2

    # Plot obstacles
    if len(all_obstacle_points) > 0:
        ax.scatter(all_obstacle_points[:, 0], all_obstacle_points[:, 1],
                  c='saddlebrown', s=50, alpha=0.8, marker='o', edgecolors='darkgreen', linewidths=0.5,
                  label=f'Obstacles ({len(all_obstacle_points)} detections)', zorder=2)

    # Plot actual robot trajectory (thick blue line)
    ax.plot(trajectory[:, 0], trajectory[:, 1],
            'b-', linewidth=3, alpha=0.9, label='Actual robot path', zorder=5)

    # Plot expert's predicted trajectories for first N steps (show what expert predicted)
    # Sample steps to visualize
    steps_to_visualize = list(range(0, min(len(trajectory), num_steps_to_show * 10), 10))

    for step_idx in steps_to_visualize:
        if step_idx >= len(trajectory):
            break

        robot_pos = trajectory[step_idx]
        robot_heading = headings[step_idx]

        # Get expert's predicted trajectory for this step
        expert_traj_flat = expert_trajectories[step_idx]  # [20] for h=10
        expert_traj_robot = expert_traj_flat.reshape(horizon, 2)  # [10, 2] in robot frame

        # Transform from robot frame to world frame
        cos_h = np.cos(robot_heading)
        sin_h = np.sin(robot_heading)
        rotation_matrix = np.array([[cos_h, -sin_h], [sin_h, cos_h]])

        expert_traj_world = []
        for waypoint_robot in expert_traj_robot:
            # Waypoints are already in meters (robot-relative frame)
            # Only scale if trajectory_scale != 1.0 (for backwards compatibility)
            waypoint_scaled = waypoint_robot * trajectory_scale if trajectory_scale != 1.0 else waypoint_robot
            # Rotate to world frame and offset by robot position
            waypoint_world = robot_pos + rotation_matrix @ waypoint_scaled
            expert_traj_world.append(waypoint_world)
        expert_traj_world = np.array(expert_traj_world)

        # Plot expert trajectory as orange dots and line
        alpha_val = 0.6 if step_idx == 0 else 0.3
        linewidth_val = 2 if step_idx == 0 else 1
        label_val = 'Expert predicted trajectory' if step_idx == 0 else None

        ax.plot(expert_traj_world[:, 0], expert_traj_world[:, 1],
                'o-', color='orange', linewidth=linewidth_val, markersize=4,
                alpha=alpha_val, label=label_val, zorder=4)

    # Plot spawn, end, and goal
    ax.plot(spawn_pos[0], spawn_pos[1],
            'go', markersize=20, label='Spawn', zorder=10,
            markeredgecolor='darkgreen', markeredgewidth=2)

    if success:
        ax.plot(trajectory[-1, 0], trajectory[-1, 1],
                'g^', markersize=20, label='End (SUCCESS)', zorder=10,
                markeredgecolor='darkgreen', markeredgewidth=2)
    else:
        ax.plot(trajectory[-1, 0], trajectory[-1, 1],
                'ro', markersize=20, label='End (FAILED)', zorder=10,
                markeredgecolor='darkred', markeredgewidth=2)

    ax.plot(goal_pos[0], goal_pos[1],
            'r*', markersize=30, label='Goal', zorder=10,
            markeredgecolor='darkred', markeredgewidth=2)

    ax.set_xlabel('X (m)', fontsize=14, fontweight='bold')
    ax.set_ylabel('Y (m)', fontsize=14, fontweight='bold')
    title_color = 'green' if success else 'red'
    ax.set_title(f'Trajectory Dataset Episode {episode_idx}: {episode_data["length"]} steps - {"SUCCESS" if success else "FAILED"}',
                 fontsize=16, fontweight='bold', color=title_color)
    ax.legend(fontsize=11, loc='upper right', framealpha=0.9)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.set_aspect('equal')

    # Adjust bounds
    all_points = np.vstack([trajectory, spawn_pos.reshape(1, -1), goal_pos.reshape(1, -1)])
    x_min_data, y_min_data = all_points.min(axis=0)
    x_max_data, y_max_data = all_points.max(axis=0)

    x_min_plot = min(room_x_min, x_min_data) - 2
    x_max_plot = max(room_x_max, x_max_data) + 2
    y_min_plot = min(room_y_min, y_min_data) - 2
    y_max_plot = max(room_y_max, y_max_data) + 2

    ax.set_xlim(x_min_plot, x_max_plot)
    ax.set_ylim(y_min_plot, y_max_plot)

    # Draw room boundary
    ax.plot([room_x_min, room_x_max, room_x_max, room_x_min, room_x_min],
            [room_y_min, room_y_min, room_y_max, room_y_max, room_y_min],
            'k-', linewidth=3, alpha=0.7, label='Room boundary')

    plt.tight_layout()

    # Save
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\n✓ Saved to: {output_path}")
    plt.close()

if __name__ == "__main__":
    # Default to 1.5m inflation trajectory dataset
    dataset_path = "data/navigation/demonstrations/forest/expert_10k_inflation1.5m_3ksteps_success_only_trajectories_h10.hdf5"
    episode_idx = 0
    sample_every = 5
    num_steps_to_show = 5  # Show expert trajectories for first 5 steps

    if len(sys.argv) > 1:
        dataset_path = sys.argv[1]
    if len(sys.argv) > 2:
        episode_idx = int(sys.argv[2])
    if len(sys.argv) > 3:
        sample_every = int(sys.argv[3])
    if len(sys.argv) > 4:
        num_steps_to_show = int(sys.argv[4])

    # Extract dataset name
    dataset_name = Path(dataset_path).stem

    # Create output directory in image_generation_trajectory
    script_dir = Path(__file__).parent
    output_dir = script_dir / "image_generation_trajectory" / dataset_name
    output_dir.mkdir(parents=True, exist_ok=True)

    # Set output path
    output_path = output_dir / f"episode_{episode_idx}_trajectory.png"

    print(f"\n{'='*70}")
    print(f"Visualizing Trajectory Dataset Episode {episode_idx}")
    print(f"Dataset: {dataset_name}")
    print(f"Output directory: {output_dir}")
    print(f"{'='*70}")

    visualize_trajectory_episode(dataset_path, episode_idx, str(output_path),
                                  sample_every=sample_every, num_steps_to_show=num_steps_to_show)
