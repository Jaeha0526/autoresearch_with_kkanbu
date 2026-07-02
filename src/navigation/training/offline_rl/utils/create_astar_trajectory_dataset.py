"""
Create trajectory dataset from A* planned waypoints.

This script converts A* planned paths (in world frame) to robot-relative
trajectory targets for each observation in the demonstration dataset.

The key difference from the existing trajectory dataset:
- Existing: Uses ACTUAL future robot positions (what the robot did)
- This: Uses A* PLANNED waypoints (what the robot should do)

This creates BC targets that represent the "ideal path to follow" rather than
"what the robot actually executed".

Usage:
    python create_astar_trajectory_dataset.py \
        --pkl-path data/navigation/planning/expert_10k_astar_inf1.5m_walls.pkl \
        --hdf5-path data/navigation/demonstrations/forest/a_star/expert_10k_inf1.5m_walls.hdf5 \
        --output data/navigation/demonstrations/forest/a_star/expert_10k_astar_trajectories.hdf5 \
        --horizon 10
"""

import sys
import os
import pickle
import h5py
import numpy as np
import typer
from pathlib import Path
from tqdm import tqdm

app = typer.Typer(help="Create A* trajectory dataset for offline RL")


def world_to_robot_frame(world_pos: np.ndarray, robot_pos: np.ndarray, robot_heading: float) -> np.ndarray:
    """
    Convert world frame position to robot-relative frame.

    Args:
        world_pos: Position in world frame (2,) or (N, 2)
        robot_pos: Robot position in world frame (2,)
        robot_heading: Robot heading in radians

    Returns:
        Position in robot-relative frame (+x forward, +y left)
    """
    # Translate to robot origin
    relative = world_pos - robot_pos

    # Rotate by negative heading (world to robot frame)
    cos_h = np.cos(-robot_heading)
    sin_h = np.sin(-robot_heading)

    if relative.ndim == 1:
        rel_x = cos_h * relative[0] - sin_h * relative[1]
        rel_y = sin_h * relative[0] + cos_h * relative[1]
        return np.array([rel_x, rel_y])
    else:
        rel_x = cos_h * relative[:, 0] - sin_h * relative[:, 1]
        rel_y = sin_h * relative[:, 0] + cos_h * relative[:, 1]
        return np.stack([rel_x, rel_y], axis=1)


def find_closest_waypoint_index(robot_pos: np.ndarray, waypoints: np.ndarray) -> int:
    """Find the index of the waypoint closest to the robot."""
    distances = np.linalg.norm(waypoints - robot_pos, axis=1)
    return int(np.argmin(distances))


def extract_future_waypoints(
    robot_pos: np.ndarray,
    robot_heading: float,
    planned_waypoints: np.ndarray,
    horizon: int,
    waypoint_spacing: float = 0.5,  # meters between A* waypoints
) -> np.ndarray:
    """
    Extract H future waypoints from the planned path in robot-relative frame.

    Args:
        robot_pos: Current robot position (2,)
        robot_heading: Current robot heading (radians)
        planned_waypoints: Full A* planned path (N, 2) in world frame
        horizon: Number of waypoints to extract
        waypoint_spacing: Target spacing between waypoints (meters)

    Returns:
        trajectory: (2*H,) array of robot-relative waypoints [x1, y1, x2, y2, ...]
    """
    # Find closest waypoint to current robot position
    closest_idx = find_closest_waypoint_index(robot_pos, planned_waypoints)

    # Sample waypoints ahead of current position
    # The A* path has waypoints at ~0.2m intervals (grid resolution)
    # We want waypoints at ~0.5m intervals (matching trajectory dataset dt=0.5s at ~1m/s)

    trajectory = np.zeros(2 * horizon)

    # Calculate step size to get roughly waypoint_spacing distance
    # A* waypoints are at grid resolution (~0.2m), so step ~2-3 for 0.5m spacing
    grid_step = max(1, int(waypoint_spacing / 0.2))

    for h in range(horizon):
        # Index into planned waypoints
        wp_idx = closest_idx + (h + 1) * grid_step

        if wp_idx < len(planned_waypoints):
            world_wp = planned_waypoints[wp_idx]
        else:
            # Beyond path end - use last waypoint
            world_wp = planned_waypoints[-1]

        # Convert to robot-relative frame
        rel_wp = world_to_robot_frame(world_wp, robot_pos, robot_heading)

        trajectory[2*h] = rel_wp[0]
        trajectory[2*h + 1] = rel_wp[1]

    return trajectory


@app.command()
def main(
    pkl_path: str = typer.Option(
        ...,
        "--pkl-path", "-p",
        help="Path to PKL file with A* planned scenarios"
    ),
    hdf5_path: str = typer.Option(
        ...,
        "--hdf5-path", "-h",
        help="Path to HDF5 file with observations and episode structure"
    ),
    output: str = typer.Option(
        ...,
        "--output", "-o",
        help="Output path for new trajectory dataset"
    ),
    horizon: int = typer.Option(
        10,
        "--horizon", "-H",
        help="Number of waypoints in trajectory (default: 10)"
    ),
    room_xdim: float = typer.Option(
        30.0,
        "--room-xdim",
        help="Room X dimension for denormalizing positions"
    ),
    room_ydim: float = typer.Option(
        60.0,
        "--room-ydim",
        help="Room Y dimension for denormalizing positions"
    ),
):
    """
    Create trajectory dataset from A* planned waypoints.

    This aligns observations from the HDF5 demo file with A* planned waypoints
    from the PKL scenario file, creating trajectory targets in robot-relative frame.
    """
    print("=" * 70)
    print("Creating A* Trajectory Dataset")
    print("=" * 70)

    # Load PKL with A* scenarios
    print(f"\nLoading A* scenarios from: {pkl_path}")
    with open(pkl_path, 'rb') as f:
        pkl_data = pickle.load(f)

    scenarios = pkl_data['scenarios']
    num_scenarios = len(scenarios)
    print(f"  Loaded {num_scenarios} scenarios")

    # Filter successful scenarios
    successful_scenarios = [s for s in scenarios if s['planning_success']]
    print(f"  Successful planning: {len(successful_scenarios)}")

    # Create mapping from scenario_id to planned waypoints
    scenario_waypoints = {}
    for s in successful_scenarios:
        scenario_waypoints[s['scenario_id']] = s['planned_waypoints']

    # Load HDF5 with observations
    print(f"\nLoading observations from: {hdf5_path}")
    with h5py.File(hdf5_path, 'r') as f:
        observations = np.array(f['observations'])
        episode_starts = np.array(f['episode_starts'])

        # Check if original actions exist (for reference)
        if 'actions' in f:
            original_actions = np.array(f['actions'])
        else:
            original_actions = None

        # V2 format: Robot positions stored separately (not in observations)
        if 'robot_positions' in f:
            robot_positions = np.array(f['robot_positions'])
            robot_headings = np.array(f['robot_headings'])
            use_v2_format = True
            print(f"  Using separate position arrays (V2 format)")
        else:
            use_v2_format = False

    num_obs = len(observations)
    num_episodes = len(episode_starts) - 1
    print(f"  Observations: {observations.shape}")
    print(f"  Episodes: {num_episodes}")

    # Validate episode count matches
    if num_episodes != len(successful_scenarios):
        print(f"\n⚠️  WARNING: Episode count mismatch!")
        print(f"  HDF5 episodes: {num_episodes}")
        print(f"  PKL successful scenarios: {len(successful_scenarios)}")
        print(f"  Using min of the two...")
        num_episodes = min(num_episodes, len(successful_scenarios))

    # Extract robot positions and headings
    print(f"\nExtracting robot states...")
    if use_v2_format:
        # V2: Already loaded from separate arrays
        print(f"  Robot positions shape: {robot_positions.shape}")
        print(f"  Robot headings shape: {robot_headings.shape}")
    else:
        # V1 fallback: positions in observations
        # Observation format: [goal_dir(2), dist_norm(1), robot_x_norm(1), robot_y_norm(1), heading(1), lidar(64)]
        robot_x_norm = observations[:, 3]
        robot_y_norm = observations[:, 4]
        robot_headings = observations[:, 5]

        # Denormalize positions
        robot_x = robot_x_norm * room_xdim
        robot_y = robot_y_norm * room_ydim
        robot_positions = np.stack([robot_x, robot_y], axis=1)
        print(f"  Using positions from observations (V1 format)")

    print(f"  Robot X range: [{robot_positions[:, 0].min():.2f}, {robot_positions[:, 0].max():.2f}] m")
    print(f"  Robot Y range: [{robot_positions[:, 1].min():.2f}, {robot_positions[:, 1].max():.2f}] m")

    # Create trajectory targets
    print(f"\nCreating trajectory targets (horizon={horizon})...")
    trajectories = np.zeros((num_obs, 2 * horizon), dtype=np.float32)

    # Process each episode
    valid_transitions = 0
    for ep_idx in tqdm(range(num_episodes), desc="Processing episodes"):
        start_idx = episode_starts[ep_idx]
        end_idx = episode_starts[ep_idx + 1]

        # Get planned waypoints for this episode
        scenario = successful_scenarios[ep_idx]
        planned_wp = scenario['planned_waypoints']

        # Process each timestep in episode
        for t in range(start_idx, end_idx):
            robot_pos = robot_positions[t]
            robot_heading = robot_headings[t]

            # Extract future waypoints from A* plan
            traj = extract_future_waypoints(
                robot_pos=robot_pos,
                robot_heading=robot_heading,
                planned_waypoints=planned_wp,
                horizon=horizon,
            )

            trajectories[t] = traj
            valid_transitions += 1

    print(f"  Processed {valid_transitions} transitions")

    # Compute statistics
    traj_reshaped = trajectories.reshape(-1, horizon, 2)
    waypoint_distances = np.linalg.norm(traj_reshaped, axis=2)

    print(f"\nTrajectory statistics:")
    print(f"  Overall range: [{trajectories.min():.3f}, {trajectories.max():.3f}] m")
    for h in range(min(5, horizon)):
        dist_mean = waypoint_distances[:, h].mean()
        dist_std = waypoint_distances[:, h].std()
        print(f"  Waypoint {h+1}: {dist_mean:.3f} ± {dist_std:.3f} m")

    # Save output
    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"\nSaving to: {output}")
    with h5py.File(output, 'w') as f:
        f.create_dataset('observations', data=observations, compression='gzip')
        f.create_dataset('trajectories', data=trajectories, compression='gzip')
        f.create_dataset('episode_starts', data=episode_starts[:num_episodes+1], compression='gzip')

        # Save metadata
        f.attrs['horizon'] = horizon
        f.attrs['num_episodes'] = num_episodes
        f.attrs['num_transitions'] = valid_transitions
        f.attrs['source_pkl'] = str(pkl_path)
        f.attrs['source_hdf5'] = str(hdf5_path)
        f.attrs['room_xdim'] = room_xdim
        f.attrs['room_ydim'] = room_ydim
        f.attrs['method'] = 'astar_planned_waypoints'

    output_size_mb = output_path.stat().st_size / 1024 / 1024
    print(f"  Output size: {output_size_mb:.2f} MB")

    print("\n" + "=" * 70)
    print("Dataset Creation Complete!")
    print("=" * 70)
    print(f"\nThis dataset contains:")
    print(f"  - Observations: {observations.shape}")
    print(f"  - A* Trajectory targets: {trajectories.shape}")
    print(f"  - {num_episodes} episodes")
    print(f"\nTrajectory targets are the A* PLANNED waypoints (ideal path)")
    print(f"NOT the actual robot positions (executed path)")
    print("=" * 70)


if __name__ == "__main__":
    app()
