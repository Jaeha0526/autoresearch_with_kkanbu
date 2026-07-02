"""
Convert velocity-based expert demonstrations to trajectory-based format using ACTUAL positions.

This version uses the ground truth robot positions from observations instead of
integrating velocities, which gives more accurate trajectories.

Usage:
    python convert_to_trajectory_dataset_from_positions.py \
        data/navigation/demonstrations/forest/expert_10k_2ksteps_vmap.hdf5 \
        data/navigation/demonstrations/forest/expert_10k_trajectories_actual.hdf5
"""

import sys
import os
import h5py
import typer
import numpy as np
from pathlib import Path
from typing import Tuple
from tqdm import tqdm

# Go up 4 levels: forest/ -> imitation/ -> navigation/ -> src/
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))

app = typer.Typer(help="Convert velocity-based demonstrations to trajectory format using actual positions")


def extract_actual_trajectory_from_positions(
    observations: np.ndarray,
    episode_starts: np.ndarray,
    horizon: int,
    dt: float,
    control_dt: float = 0.02,
    room_xdim: float = 30.0,
    room_ydim: float = 60.0
) -> np.ndarray:
    """
    Extract trajectory waypoints from actual future robot positions.

    Instead of integrating velocities, we directly use the robot's actual
    positions from future timesteps. This is more accurate and captures
    the real robot dynamics.

    CRITICAL: Observations contain NORMALIZED positions that must be denormalized!
    The environment normalizes robot positions as:
        - robot_x_normalized = robot_x / room_xdim
        - robot_y_normalized = robot_y / room_ydim
    We must reverse this to get actual world positions in meters.

    Args:
        observations: Array of observations (N, 70)
                     Format: [goal_dir_x, goal_dir_y, dist_norm, robot_x_norm, robot_y_norm, heading, ...lidar]
                     NOTE: robot_x_norm and robot_y_norm are NORMALIZED, not actual meters!
        episode_starts: Episode start indices (num_episodes + 1,)
        horizon: Number of waypoints to generate
        dt: Time step between waypoints (seconds)
        control_dt: Simulation control timestep (seconds, default 0.02s)
        room_xdim: Room x-dimension in meters (default 30.0 for forest env)
        room_ydim: Room y-dimension in meters (default 60.0 for forest env)

    Returns:
        trajectories: Array of trajectory waypoints (N, 2*horizon) in robot-relative frame
                     Format: [x1, y1, x2, y2, ..., xH, yH] relative to current robot pose
                     Waypoints are in ACTUAL METERS, not normalized!
    """
    num_samples = len(observations)
    trajectories = np.zeros((num_samples, 2 * horizon))

    # Extract NORMALIZED robot positions and headings from observations
    # CRITICAL BUG FIX: Observations contain normalized positions, NOT actual meters!
    robot_positions_normalized = observations[:, 3:5]  # [N, 2] NORMALIZED (x, y)
    robot_headings = observations[:, 5]  # [N] heading in radians (NOT normalized)

    # DENORMALIZE positions to actual world coordinates (meters)
    # Environment normalizes as: pos_norm = pos_actual / room_dim
    # So we reverse: pos_actual = pos_norm * room_dim
    robot_positions = np.zeros_like(robot_positions_normalized)
    robot_positions[:, 0] = robot_positions_normalized[:, 0] * room_xdim  # Denormalize x
    robot_positions[:, 1] = robot_positions_normalized[:, 1] * room_ydim  # Denormalize y

    # Calculate step size (how many simulation steps per waypoint)
    steps_per_waypoint = int(dt / control_dt)

    print(f"Extracting trajectories from actual positions...")
    print(f"  Control dt: {control_dt}s")
    print(f"  Waypoint dt: {dt}s")
    print(f"  Steps per waypoint: {steps_per_waypoint}")
    print()
    print(f"⚠️  DENORMALIZATION APPLIED:")
    print(f"  Room dimensions: {room_xdim}m × {room_ydim}m")
    print(f"  Normalized position range: [{robot_positions_normalized.min():.3f}, {robot_positions_normalized.max():.3f}]")
    print(f"  Denormalized position range: [{robot_positions.min():.3f}, {robot_positions.max():.3f}] meters")
    print()

    # Build episode lookup for boundary checking
    episode_ends = episode_starts[1:]  # End index for each episode
    num_episodes = len(episode_ends)

    for i in tqdm(range(num_samples), desc="Processing samples"):
        # Get current robot state
        current_pos = robot_positions[i]
        current_heading = robot_headings[i]

        # Find which episode this sample belongs to
        episode_idx = np.searchsorted(episode_starts[1:], i, side='right')
        # Clamp to valid range (should not happen but safety check)
        episode_idx = min(episode_idx, num_episodes - 1)
        episode_end = episode_ends[episode_idx]

        # Generate waypoints from actual future positions
        for h in range(horizon):
            # Calculate future timestep index
            future_idx = i + (h + 1) * steps_per_waypoint

            # Check if we're still within the same episode
            if future_idx < episode_end:
                # Get actual future position
                future_pos = robot_positions[future_idx]

                # Convert from world frame to robot-relative frame
                # 1. Translate to current robot position
                relative_pos_world = future_pos - current_pos

                # 2. Rotate to robot frame (inverse rotation by current heading)
                cos_h = np.cos(-current_heading)
                sin_h = np.sin(-current_heading)

                relative_x = cos_h * relative_pos_world[0] - sin_h * relative_pos_world[1]
                relative_y = sin_h * relative_pos_world[0] + cos_h * relative_pos_world[1]

                # Store waypoint
                trajectories[i, 2*h] = relative_x
                trajectories[i, 2*h + 1] = relative_y
            else:
                # Beyond episode boundary - use last valid waypoint or zero
                if h > 0:
                    # Copy previous waypoint
                    trajectories[i, 2*h] = trajectories[i, 2*(h-1)]
                    trajectories[i, 2*h + 1] = trajectories[i, 2*(h-1) + 1]
                else:
                    # No previous waypoint - small forward step
                    trajectories[i, 0] = dt
                    trajectories[i, 1] = 0.0

    return trajectories


@app.command()
def main(
    input_dataset: str = typer.Argument(
        ...,
        help="Path to input HDF5 dataset with velocity actions"
    ),
    output_dataset: str = typer.Argument(
        ...,
        help="Path to output HDF5 dataset with trajectory targets"
    ),
    horizon: int = typer.Option(
        10,
        "--horizon",
        "-H",
        help="Number of waypoints in trajectory horizon"
    ),
    dt: float = typer.Option(
        0.5,
        "--dt",
        help="Time step between waypoints (seconds)"
    ),
    control_dt: float = typer.Option(
        0.02,
        "--control-dt",
        help="Simulation control timestep (seconds)"
    ),
    room_xdim: float = typer.Option(
        30.0,
        "--room-xdim",
        help="Room x-dimension in meters (for denormalization)"
    ),
    room_ydim: float = typer.Option(
        60.0,
        "--room-ydim",
        help="Room y-dimension in meters (for denormalization)"
    ),
    overwrite: bool = typer.Option(
        False,
        "--overwrite",
        "-f",
        help="Overwrite output file if it exists"
    ),
):
    """
    Convert velocity-based demonstrations to trajectory format using ACTUAL positions.

    This is better than velocity integration because:
    - No integration error
    - Captures actual robot dynamics
    - Accounts for slippage, delays, and nonlinearities

    Examples:
        # Default settings (10 waypoints, 0.5s timestep = 5s horizon)
        python convert_to_trajectory_dataset_from_positions.py \\
            data/navigation/demonstrations/forest/expert_10k_inflation1.5m_3ksteps_success_only.hdf5 \\
            data/navigation/demonstrations/forest/expert_10k_inflation1.5m_3ksteps_success_only_trajectories_actual_h10.hdf5
    """
    print("="*70)
    print("Positions → Trajectory Dataset Conversion (ACTUAL POSITIONS)")
    print("="*70)
    print(f"\nConfiguration:")
    print(f"  Input dataset: {input_dataset}")
    print(f"  Output dataset: {output_dataset}")
    print(f"  Trajectory horizon: {horizon} waypoints")
    print(f"  Time step: {dt}s")
    print(f"  Control timestep: {control_dt}s")
    print(f"  Total time horizon: {horizon * dt}s")
    print(f"  Room dimensions: {room_xdim}m × {room_ydim}m (for denormalization)")
    print()

    # Check input exists
    input_path = Path(input_dataset)
    if not input_path.exists():
        print(f"❌ Error: Input dataset not found at {input_path}")
        return

    # Check output doesn't exist (or overwrite is enabled)
    output_path = Path(output_dataset)
    if output_path.exists() and not overwrite:
        print(f"❌ Error: Output dataset already exists at {output_path}")
        print(f"   Use --overwrite to replace it")
        return

    # Create output directory if needed
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print("✓ Paths validated")
    print()

    # Load input dataset
    print("Loading input dataset...")
    with h5py.File(input_path, 'r') as f:
        observations = np.array(f['observations'][:])
        actions = np.array(f['actions'][:])  # Keep for reference
        episode_starts = np.array(f['episode_starts'][:])

    num_samples = len(observations)
    num_episodes = len(episode_starts) - 1

    print(f"✓ Loaded {num_samples:,} transitions from {num_episodes} episodes")
    print(f"  Observation shape: {observations.shape}")
    print(f"  Action shape: {actions.shape}")
    print()

    # Generate trajectories from actual positions
    trajectories = extract_actual_trajectory_from_positions(
        observations=observations,
        episode_starts=episode_starts,
        horizon=horizon,
        dt=dt,
        control_dt=control_dt,
        room_xdim=room_xdim,
        room_ydim=room_ydim
    )

    print(f"✓ Generated trajectory waypoints from actual positions")
    print(f"  Trajectory shape: {trajectories.shape}")
    print(f"  Min waypoint distance: {trajectories.min():.3f}m")
    print(f"  Max waypoint distance: {trajectories.max():.3f}m")
    print(f"  Mean waypoint distance: {np.abs(trajectories).mean():.3f}m")
    print()

    # Compute statistics per waypoint for debugging
    trajectories_2d = trajectories.reshape(num_samples, horizon, 2)
    waypoint_distances = np.linalg.norm(trajectories_2d, axis=2)

    print(f"Waypoint distance statistics (mean ± std):")
    for h in range(min(5, horizon)):  # Show first 5 waypoints
        mean_dist = waypoint_distances[:, h].mean()
        std_dist = waypoint_distances[:, h].std()
        print(f"  Waypoint {h+1}: {mean_dist:.3f} ± {std_dist:.3f}m")
    if horizon > 5:
        h = horizon - 1
        mean_dist = waypoint_distances[:, h].mean()
        std_dist = waypoint_distances[:, h].std()
        print(f"  Waypoint {h+1}: {mean_dist:.3f} ± {std_dist:.3f}m")
    print()

    # VALIDATION: Check that waypoints are reasonable (not too small)
    print("🔍 Validation checks:")
    first_waypoint_mean = waypoint_distances[:, 0].mean()
    expected_first_waypoint = dt * 0.8  # Expect ~80% of dt * max_velocity (1.0 m/s)

    print(f"  First waypoint distance: {first_waypoint_mean:.3f}m (expect ~{expected_first_waypoint:.2f}m)")

    if first_waypoint_mean < 0.1:
        print(f"  ❌ ERROR: Waypoints suspiciously small (<10cm)!")
        print(f"     This suggests positions were not properly denormalized.")
        print(f"     Check that room_xdim={room_xdim} and room_ydim={room_ydim} are correct.")
        return
    elif first_waypoint_mean < expected_first_waypoint * 0.5:
        print(f"  ⚠️  WARNING: Waypoints smaller than expected (< 50% of expected).")
        print(f"     This may indicate an issue with denormalization or data quality.")
    else:
        print(f"  ✓ Waypoint magnitudes look reasonable!")
    print()

    # Save output dataset
    print(f"Saving output dataset to {output_path}...")
    with h5py.File(output_path, 'w') as f:
        f.create_dataset('observations', data=observations, compression='gzip')
        f.create_dataset('trajectories', data=trajectories, compression='gzip')
        f.create_dataset('episode_starts', data=episode_starts, compression='gzip')

        # Save metadata
        f.attrs['horizon'] = horizon
        f.attrs['dt'] = dt
        f.attrs['control_dt'] = control_dt
        f.attrs['time_horizon'] = horizon * dt
        f.attrs['num_samples'] = num_samples
        f.attrs['num_episodes'] = num_episodes
        f.attrs['source_dataset'] = str(input_path)
        f.attrs['method'] = 'actual_positions_denormalized'  # CRITICAL: denormalized positions!
        f.attrs['room_xdim'] = room_xdim  # Used for denormalization
        f.attrs['room_ydim'] = room_ydim  # Used for denormalization
        f.attrs['denormalization_applied'] = True  # Flag to indicate fix was applied

    output_size_mb = output_path.stat().st_size / 1024 / 1024

    print(f"✓ Dataset saved successfully")
    print(f"  Output size: {output_size_mb:.2f} MB")
    print()
    print("="*70)
    print("Conversion Complete!")
    print("="*70)
    print(f"Advantages of this approach:")
    print(f"  ✓ No integration error")
    print(f"  ✓ Captures actual robot dynamics")
    print(f"  ✓ Accounts for slippage and delays")
    print(f"  ✓ Position denormalization applied (FIX for 0% success bug!)")
    print()
    print(f"Next steps:")
    print(f"  1. Train trajectory prediction network:")
    print(f"     python src/navigation/imitation/forest/train_trajectory_student.py \\")
    print(f"       {output_path}")
    print()
    print(f"  2. Evaluate trajectory-based student:")
    print(f"     python src/navigation/imitation/forest/eval_forest_student.py \\")
    print(f"       <checkpoint> --trajectory-mode --horizon {horizon}")
    print("="*70)


if __name__ == "__main__":
    app()
