"""
Convert V2 velocity-based expert demonstrations to trajectory-based format.

This script is specifically for V2 (Go1NavigationForestEnvV2) demonstrations that
include robot_positions saved separately (not in observations).

V2 observations are scale-invariant and don't contain robot positions.
The positions are read directly from the HDF5 file (saved during demo collection).

Usage:
    python convert_to_trajectory_dataset_v2.py \
        experiment_for_paper/round3/data/astar_demos_30x30_v2_with_positions.hdf5 \
        experiment_for_paper/round3/data/astar_demos_30x30_v2_trajectories_h10.hdf5 \
        --horizon 10 --dt 0.5
"""

import sys
import os
import h5py
import typer
import numpy as np
from pathlib import Path
from tqdm import tqdm

# Go up 4 levels: forest/ -> imitation/ -> navigation/ -> src/
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))

app = typer.Typer(help="Convert V2 demonstrations to trajectory format using saved positions")


def extract_trajectory_from_saved_positions(
    robot_positions: np.ndarray,
    robot_headings: np.ndarray,
    episode_starts: np.ndarray,
    horizon: int,
    dt: float,
    control_dt: float = 0.02,
) -> np.ndarray:
    """
    Extract trajectory waypoints from saved robot positions.

    Unlike V1, V2 positions are read directly from the HDF5 file
    (saved during demo collection) rather than extracted from observations.

    Args:
        robot_positions: Array of robot positions (N, 2) in world coordinates (meters)
        robot_headings: Array of robot headings (N,) in radians
        episode_starts: Episode start indices (num_episodes + 1,)
        horizon: Number of waypoints to generate
        dt: Time step between waypoints (seconds)
        control_dt: Simulation control timestep (seconds, default 0.02s)

    Returns:
        trajectories: Array of trajectory waypoints (N, 2*horizon) in robot-relative frame
                     Format: [x1, y1, x2, y2, ..., xH, yH] relative to current robot pose
    """
    num_samples = len(robot_positions)
    trajectories = np.zeros((num_samples, 2 * horizon))

    # Calculate step size (how many simulation steps per waypoint)
    steps_per_waypoint = int(dt / control_dt)

    print(f"Extracting trajectories from saved positions...")
    print(f"  Control dt: {control_dt}s")
    print(f"  Waypoint dt: {dt}s")
    print(f"  Steps per waypoint: {steps_per_waypoint}")
    print(f"  Position range: [{robot_positions.min():.3f}, {robot_positions.max():.3f}] meters")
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
        help="Path to input HDF5 dataset with saved positions"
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
    overwrite: bool = typer.Option(
        False,
        "--overwrite",
        "-f",
        help="Overwrite output file if it exists"
    ),
):
    """
    Convert V2 demonstrations to trajectory format using saved positions.

    This script is for V2 (Go1NavigationForestEnvV2) which has scale-invariant
    69D observations WITHOUT robot positions. The positions are read from
    the 'robot_positions' dataset saved during demo collection.

    Examples:
        python convert_to_trajectory_dataset_v2.py \\
            experiment_for_paper/round3/data/astar_demos_30x30_v2_with_positions.hdf5 \\
            experiment_for_paper/round3/data/astar_demos_30x30_v2_trajectories_h10.hdf5 \\
            --horizon 10 --dt 0.5
    """
    print("="*70)
    print("V2 Trajectory Dataset Conversion (Saved Positions)")
    print("="*70)
    print(f"\nConfiguration:")
    print(f"  Input dataset: {input_dataset}")
    print(f"  Output dataset: {output_dataset}")
    print(f"  Trajectory horizon: {horizon} waypoints")
    print(f"  Time step: {dt}s")
    print(f"  Control timestep: {control_dt}s")
    print(f"  Total time horizon: {horizon * dt}s")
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
        # Check if this is a V2 dataset with positions
        if 'robot_positions' not in f:
            print(f"❌ Error: Input dataset does not contain 'robot_positions'")
            print(f"   This script requires V2 demos collected with position saving enabled.")
            print(f"   Use collect_demos_vmap.py with the updated version to collect demos with positions.")
            return

        observations = np.array(f['observations'][:])
        robot_positions = np.array(f['robot_positions'][:])
        robot_headings = np.array(f['robot_headings'][:])
        episode_starts = np.array(f['episode_starts'][:])

        # Check environment version
        env_version = f.attrs.get('env_version', 'unknown')
        obs_size = f.attrs.get('obs_size', observations.shape[1])
        has_positions = f.attrs.get('has_positions', True)

    num_samples = len(observations)
    num_episodes = len(episode_starts) - 1

    print(f"✓ Loaded {num_samples:,} transitions from {num_episodes} episodes")
    print(f"  Environment version: {env_version}")
    print(f"  Observation shape: {observations.shape} (obs_size={obs_size})")
    print(f"  Robot positions shape: {robot_positions.shape}")
    print(f"  Robot headings shape: {robot_headings.shape}")
    print(f"  Positions available: {has_positions}")
    print()

    # Validate V2 observation size
    if obs_size != 69:
        print(f"⚠️  Warning: Expected V2 observation size 69, got {obs_size}")
        print(f"   Proceeding anyway since we're using saved positions...")

    # Generate trajectories from saved positions
    trajectories = extract_trajectory_from_saved_positions(
        robot_positions=robot_positions,
        robot_headings=robot_headings,
        episode_starts=episode_starts,
        horizon=horizon,
        dt=dt,
        control_dt=control_dt
    )

    print(f"✓ Generated trajectory waypoints")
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

    # VALIDATION: Check that waypoints are reasonable
    print("🔍 Validation checks:")
    first_waypoint_mean = waypoint_distances[:, 0].mean()
    expected_first_waypoint = dt * 0.6  # Expect ~60% of dt * max_velocity (~0.75 m/s)

    print(f"  First waypoint distance: {first_waypoint_mean:.3f}m (expect ~{expected_first_waypoint:.2f}m)")

    if first_waypoint_mean < 0.1:
        print(f"  ❌ ERROR: Waypoints suspiciously small (<10cm)!")
        print(f"     Check that robot_positions are in world coordinates (meters).")
        return
    elif first_waypoint_mean < expected_first_waypoint * 0.3:
        print(f"  ⚠️  WARNING: Waypoints smaller than expected.")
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
        f.attrs['method'] = 'saved_positions_v2'
        f.attrs['env_version'] = env_version
        f.attrs['obs_size'] = obs_size

    output_size_mb = output_path.stat().st_size / 1024 / 1024

    print(f"✓ Dataset saved successfully")
    print(f"  Output size: {output_size_mb:.2f} MB")
    print()
    print("="*70)
    print("Conversion Complete!")
    print("="*70)
    print(f"Key advantages of V2 trajectory approach:")
    print(f"  ✓ Scale-invariant observations (69D, no positions)")
    print(f"  ✓ Robot-relative trajectory waypoints")
    print(f"  ✓ Positions used ONLY for training targets")
    print(f"  ✓ Trained policy generalizes across room sizes")
    print()
    print(f"Next steps:")
    print(f"  1. Train trajectory prediction network:")
    print(f"     python src/navigation/main.py train pil-trajectory \\")
    print(f"       {output_path} --horizon {horizon}")
    print()
    print(f"  2. Evaluate trajectory-based student:")
    print(f"     python src/navigation/imitation/forest/eval_forest_student.py \\")
    print(f"       <checkpoint> --trajectory-mode --horizon {horizon}")
    print("="*70)


if __name__ == "__main__":
    app()
