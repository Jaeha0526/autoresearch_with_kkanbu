"""
Parallel A* Scenario Generation for Forest Navigation.

Generates pre-planned scenarios using multiprocessing to parallelize A* path planning.
Each scenario contains:
- Start/goal positions
- Obstacle positions (Poisson point process)
- A* planned waypoints

This avoids JAX multiprocessing conflicts by separating pure CPU planning
from JAX environment execution.

Configuration:
All parameters are defined in a YAML configuration file. See 
generate_scenarios_parallel_config.yaml for the complete parameter set including:
- Environment settings (room dimensions, obstacle density)
- A* planner settings (grid resolution, max iterations)
- Position sampling settings (boundary margins, min distances)
- Collision checking parameters

Usage:
    # Generate scenarios using config file
    python generate_scenarios_parallel.py config.yaml

    # Example with default config
    python src/navigation/imitation/expert_data/generate_scenarios/generate_scenarios_parallel.py \
    src/navigation/imitation/expert_data/generate_scenarios/generate_scenarios_parallel_config.yaml
"""

import os
import sys
import pickle
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from multiprocessing import Pool, cpu_count
import numpy as np
import typer
import yaml
from tqdm import tqdm
import jax.numpy as jnp

# Add project root to path - go up 5 levels: generate_scenarios/ -> expert_data/ -> imitation/ -> navigation/ -> src/
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))))

from navigation.planning.astar_planner import AStarPlanner

app = typer.Typer(help="Generate pre-planned scenarios for forest navigation using parallel A* planning")


def load_config(config_path: str) -> Dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def check_line_collision(
    start: np.ndarray,
    end: np.ndarray,
    obstacles: np.ndarray,
    obstacle_radius: float,
    boundary_safety_margin: float,
    num_samples: int
) -> bool:
    """
    Check if a straight line from start to end collides with any obstacles.

    Args:
        start: Start position [x, y]
        end: End position [x, y]
        obstacles: Obstacle positions (N, 2)
        obstacle_radius: Base obstacle radius (meters)
        boundary_safety_margin: Additional safety margin (meters)
        num_samples: Number of points to sample along the line

    Returns:
        collision: True if collision detected, False if path is clear
    """
    # Filter out invalid obstacles (padded with -1000)
    valid_obstacles = obstacles[obstacles[:, 0] > -500]

    if len(valid_obstacles) == 0:
        return False

    # Total clearance needed
    total_radius = obstacle_radius + boundary_safety_margin

    # Sample points along the line
    for i in range(num_samples + 1):
        t = i / num_samples
        point = start + t * (end - start)

        # Check distance to all obstacles
        distances = np.linalg.norm(valid_obstacles - point, axis=1)

        if np.any(distances < total_radius):
            return True  # Collision detected

    return False  # No collision


def smooth_waypoints_line_of_sight(
    waypoints: np.ndarray,
    obstacles: np.ndarray,
    obstacle_radius: float,
    boundary_safety_margin: float,
    collision_check_samples: int
) -> np.ndarray:
    """
    Smooth waypoints using Line-of-Sight shortcutting.

    This removes redundant waypoints by checking if we can skip intermediate
    waypoints while maintaining a collision-free path.

    Algorithm:
    1. Start from first waypoint
    2. Find the farthest waypoint we can reach in a straight line
    3. Add that waypoint to smoothed path
    4. Repeat from that waypoint

    Args:
        waypoints: Original waypoints from A* (N, 2)
        obstacles: Obstacle positions (M, 2)
        obstacle_radius: Base obstacle radius (meters)
        boundary_safety_margin: Obstacle boundary_safety_margin for safety (meters)

    Returns:
        smoothed_waypoints: Reduced waypoint list (K, 2) where K <= N
    """
    if len(waypoints) <= 2:
        return waypoints

    smoothed = [waypoints[0]]
    current_idx = 0

    while current_idx < len(waypoints) - 1:
        # Try to reach as far as possible
        farthest_idx = current_idx + 1

        # Check progressively farther waypoints
        for test_idx in range(current_idx + 2, len(waypoints)):
            has_collision = check_line_collision(
                start=waypoints[current_idx],
                end=waypoints[test_idx],
                obstacles=obstacles,
                obstacle_radius=obstacle_radius,
                boundary_safety_margin=boundary_safety_margin,
                num_samples=collision_check_samples
            )

            if not has_collision:
                farthest_idx = test_idx
            else:
                # Once we hit a collision, no point checking further
                break

        # Add the farthest reachable waypoint
        smoothed.append(waypoints[farthest_idx])
        current_idx = farthest_idx

    return np.array(smoothed)


def generate_obstacles(
    room_xdim: float,
    room_ydim: float,
    intensity: float,
    seed: int,
    max_obstacles: int
) -> np.ndarray:
    """
    Generate random obstacle positions using Poisson point process.

    Args:
        room_xdim: Room width in meters
        room_ydim: Room length in meters
        intensity: Obstacle density (trees per m²)
        seed: Random seed for reproducibility
        max_obstacles: Maximum number of obstacles

    Returns:
        obstacles: Array of shape (N, 2) with obstacle positions
    """
    rng = np.random.RandomState(seed)

    # Expected number of obstacles from Poisson process
    area = room_xdim * room_ydim
    expected_count = int(area * intensity)

    # Sample actual count from Poisson distribution
    num_obstacles = min(rng.poisson(expected_count), max_obstacles)

    # Generate random positions within room bounds
    obstacles = np.zeros((num_obstacles, 2))
    obstacles[:, 0] = rng.uniform(-room_xdim / 2, room_xdim / 2, num_obstacles)
    obstacles[:, 1] = rng.uniform(-room_ydim / 2, room_ydim / 2, num_obstacles)

    # Pad to max_obstacles with invalid positions (for consistency)
    if num_obstacles < max_obstacles:
        padding = np.ones((max_obstacles - num_obstacles, 2)) * -1000
        obstacles = np.concatenate([obstacles, padding], axis=0)

    return obstacles


def sample_positions(
    room_xdim: float,
    room_ydim: float,
    obstacles: np.ndarray,
    min_distance: float,
    seed: int,
    max_attempts: int,
    min_start_goal_distance: float,
    wall_buffer: float
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Sample collision-free start and goal positions.

    Args:
        room_xdim: Room width in meters
        room_ydim: Room length in meters
        obstacles: Obstacle positions (N, 2)
        min_distance: Minimum distance from obstacles
        seed: Random seed
        max_attempts: Maximum sampling attempts
        min_start_goal_distance: Minimum distance between start and goal
        wall_buffer: Margin from room boundaries

    Returns:
        start_pos: Start position [x, y]
        goal_pos: Goal position [x, y]
    """
    rng = np.random.RandomState(seed)

    def is_collision_free(pos, obstacles, threshold):
        """Check if position is far enough from obstacles."""
        valid_obstacles = obstacles[obstacles[:, 0] > -500]
        if len(valid_obstacles) == 0:
            return True
        distances = np.linalg.norm(valid_obstacles - pos, axis=1)
        return np.min(distances) > threshold

    # Sample start position
    for _ in range(max_attempts):
        start = np.array([
            rng.uniform(-room_xdim / 2 + wall_buffer, room_xdim / 2 - wall_buffer),
            rng.uniform(-room_ydim / 2 + wall_buffer, room_ydim / 2 - wall_buffer)
        ])
        if is_collision_free(start, obstacles, min_distance):
            break

    # Sample goal position (far from start)
    for _ in range(max_attempts):
        goal = np.array([
            rng.uniform(-room_xdim / 2 + wall_buffer, room_xdim / 2 - wall_buffer),
            rng.uniform(-room_ydim / 2 + wall_buffer, room_ydim / 2 - wall_buffer)
        ])

        # Check collision-free and minimum distance from start
        if (is_collision_free(goal, obstacles, min_distance) and
            np.linalg.norm(goal - start) > min_start_goal_distance):
            break

    return start, goal


def plan_scenario_worker(args: Tuple) -> Dict:
    """
    Worker function to generate a single scenario with A* planning.

    This function runs in a separate process, so it must:
    1. Import all necessary modules internally
    2. Create its own A* planner instance
    3. Be completely self-contained (no shared state)

    Args:
        args: Tuple of (scenario_id, config_dict)

    Returns:
        scenario: Dictionary with all scenario information
    """
    # CRITICAL: Force CPU-only JAX BEFORE any imports
    # This prevents GPU memory conflicts in multiprocessing
    os.environ['JAX_PLATFORMS'] = 'cpu'
    os.environ['JAX_PLATFORM_NAME'] = 'cpu'
    os.environ['CUDA_VISIBLE_DEVICES'] = ''

    # Prevent BLAS threading conflicts
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['MKL_NUM_THREADS'] = '1'
    os.environ['OMP_NUM_THREADS'] = '1'

    # JAX CPU memory settings
    os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'
    os.environ['XLA_PYTHON_CLIENT_ALLOCATOR'] = 'platform'

    scenario_id, config = args

    # Unpack configuration
    room_xdim = config['room_xdim']
    room_ydim = config['room_ydim']
    obstacle_intensity = config['obstacle_intensity']
    max_obstacles = config['max_obstacles']
    base_seed = config['base_seed']
    boundary_safety_margin = config['boundary_safety_margin']
    enable_smoothing = config['enable_smoothing']
    grid_resolution = config['grid_resolution']
    max_iterations = config['max_iterations']
    obstacle_radius = config['obstacle_radius']
    robot_radius = config['robot_radius']
    min_clearance = config['min_clearance']
    collision_check_samples = config['collision_check_samples']
    max_sampling_attempts = config['max_sampling_attempts']
    min_start_goal_distance = config['min_start_goal_distance']
    wall_buffer = config['wall_buffer']
    goal_seed_offset = config['goal_seed_offset']

    # Unique seed for this scenario
    scenario_seed = base_seed + scenario_id

    # Generate obstacles
    obstacles = generate_obstacles(
        room_xdim=room_xdim,
        room_ydim=room_ydim,
        intensity=obstacle_intensity,
        seed=scenario_seed,
        max_obstacles=max_obstacles
    )

    # Sample start/goal positions
    start_pos, goal_pos = sample_positions(
        room_xdim=room_xdim,
        room_ydim=room_ydim,
        obstacles=obstacles,
        min_distance=min_clearance,
        seed=scenario_seed + goal_seed_offset,
        max_attempts=max_sampling_attempts,
        min_start_goal_distance=min_start_goal_distance,
        wall_buffer=wall_buffer
    )

    obstacle_clearance = obstacle_radius + boundary_safety_margin + robot_radius

    # Create A* planner (pure Python/NumPy, no JAX)
    planner = AStarPlanner(
        room_xdim=room_xdim,
        room_ydim=room_ydim,
        grid_resolution=grid_resolution,
        obstacle_clearance=obstacle_clearance
    )

    # Plan path
    try:
        # Filter out invalid obstacles (padded with -1000)
        valid_obstacles = obstacles[obstacles[:, 0] > -500]
        
        # Convert to JAX-like arrays for compatibility with planner
        waypoints, success = planner.plan(
            start=jnp.array(start_pos),
            goal=jnp.array(goal_pos),
            obstacle_positions=jnp.array(valid_obstacles),
            max_iterations=max_iterations
        )

        # Convert back to numpy for pickle serialization
        waypoints = np.array(waypoints)
        
        # Filter out invalid waypoints (marked with -1000)
        if success and len(waypoints) > 0:
            valid_waypoint_mask = waypoints[:, 0] > -500
            waypoints = waypoints[valid_waypoint_mask]

        # NOTE: Line-of-Sight smoothing is DISABLED
        # Smoothing removes waypoints that encode obstacle avoidance strategies,
        # causing performance degradation from 81.4% → 41.6% success rate.
        # Keep original A* waypoints for best performance.

        # if enable_smoothing and success and len(waypoints) > 2:
        #     original_waypoint_count = len(waypoints)
        #     waypoints = smooth_waypoints_line_of_sight(
        #         waypoints=waypoints,
        #         obstacles=obstacles,
        #         obstacle_radius=obstacle_radius,
        #         boundary_safety_margin=boundary_safety_margin
        #     )
        #     # Smoothing preserves start and goal, so success remains True

    except Exception as e:
        # Planning failed - mark as unsuccessful
        valid_obstacles = obstacles[obstacles[:, 0] > -500]
        print(f"ERROR: Planning failed for scenario {scenario_id}")
        print(f"Error type: {type(e).__name__}")
        print(f"Error message: {str(e)}")
        print(f"Start position: {start_pos}")
        print(f"Goal position: {goal_pos}")
        print(f"Obstacle count: {len(valid_obstacles)}")
        print(f"Grid resolution: {grid_resolution}")
        print(f"Obstacle clearance: {obstacle_clearance}")
        print(f"Room dimensions: {room_xdim} x {room_ydim}")
        
        # Print full traceback for detailed debugging
        traceback.print_exc()
        print("-" * 50)
        
        waypoints = np.array([start_pos, goal_pos])
        success = False

    return {
        'scenario_id': scenario_id,
        'start_pos': start_pos,
        'goal_pos': goal_pos,
        'obstacle_positions': obstacles,
        'planned_waypoints': waypoints,
        'planning_success': bool(success),
        'seed': scenario_seed,
        'num_waypoints': len(waypoints),
        'path_length': float(np.sum(np.linalg.norm(np.diff(waypoints, axis=0), axis=1))) if len(waypoints) > 1 else 0.0,
    }


@app.command()
def main(
    config_file: str = typer.Argument(
        ...,
        help="Path to YAML configuration file."
    ),
):
    """
    Generate pre-planned scenarios for forest navigation using parallel A* planning.

    This script generates scenarios WITHOUT loading JAX environments, avoiding
    all multiprocessing conflicts. Scenarios can be reused for multiple
    demonstration collection runs.
    
    Requires a YAML configuration file with all parameters.
    """
    print("="*70)
    print("Parallel A* Scenario Generation")
    print("="*70)
    
    print(f"Loading configuration from: {config_file}")
    config = load_config(config_file)
    
    # Extract configuration values
    num_scenarios = config['num_scenarios']
    num_workers = config['num_workers']
    output = config['output']
    room_xdim = config['room_xdim']
    room_ydim = config['room_ydim']
    seed = config['seed']
    wall_buffer = config['wall_buffer']
    
    # Extract nested obstacle configuration
    obstacle_config = config['obstacles']
    obstacle_intensity = obstacle_config['intensity']
    max_obstacles = obstacle_config['max_obstacles']
    boundary_safety_margin = obstacle_config['boundary_safety_margin']
    
    # Extract nested goal configuration
    goal_config = config['goal']
    min_start_goal_distance = goal_config['min_goal_distance']
    
    # Other configuration values
    enable_smoothing = config['enable_smoothing']
    grid_resolution = config['grid_resolution']
    max_iterations = config['max_iterations']
    obstacle_radius = config['obstacle_radius']
    robot_radius = config['robot_radius']
    min_clearance = config['min_clearance']
    collision_check_samples = config['collision_check_samples']
    max_sampling_attempts = config['max_sampling_attempts']
    goal_seed_offset = config['goal_seed_offset']

    # Determine number of workers
    if num_workers is None:
        num_workers = max(1, cpu_count() - 1)

    print(f"\nConfiguration:")
    print(f"  Scenarios: {num_scenarios:,}")
    print(f"  Workers: {num_workers}")
    print(f"  Room size: {room_xdim}m × {room_ydim}m")
    print(f"  Obstacle intensity: {obstacle_intensity:.4f} trees/m²")
    print(f"  Expected obstacles: ~{int(room_xdim * room_ydim * obstacle_intensity)} per scenario")
    print(f"  Boundary safety margin: {boundary_safety_margin}m")
    print(f"  Robot radius: {robot_radius}m")
    print(f"  Line-of-Sight smoothing: {'ENABLED (NOT RECOMMENDED!)' if enable_smoothing else 'DISABLED (recommended)'}")
    print(f"  Base seed: {seed}")
    print(f"  Output: {output}")
    print()

    # Create output directory
    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Prepare worker configuration
    worker_config = {
        'room_xdim': room_xdim,
        'room_ydim': room_ydim,
        'obstacle_intensity': obstacle_intensity,
        'max_obstacles': max_obstacles,
        'base_seed': seed,
        'boundary_safety_margin': boundary_safety_margin,
        'enable_smoothing': enable_smoothing,
        'grid_resolution': grid_resolution,
        'max_iterations': max_iterations,
        'obstacle_radius': obstacle_radius,
        'robot_radius': robot_radius,
        'min_clearance': min_clearance,
        'collision_check_samples': collision_check_samples,
        'max_sampling_attempts': max_sampling_attempts,
        'min_start_goal_distance': min_start_goal_distance,
        'wall_buffer': wall_buffer,
        'goal_seed_offset': goal_seed_offset,
    }

    # Create worker arguments
    worker_args = [(i, worker_config) for i in range(num_scenarios)]

    # Chunked save + resume. Each completed scenario is buffered until
    # CHUNK_SIZE results have arrived, then written atomically to a chunk
    # file under partial_dir. On startup the dir is scanned and any
    # already-completed scenario_ids are skipped — so a re-launch after a
    # SLURM timeout / OOM does not redo work. After the run finishes, all
    # chunks are merged into the canonical single pickle and partial_dir
    # is deleted.
    CHUNK_SIZE = 500
    partial_dir = output_path.parent / f"{output_path.stem}.partial"
    partial_dir.mkdir(parents=True, exist_ok=True)

    completed_scenarios: List[dict] = []
    for chunk_path in sorted(partial_dir.glob("chunk_*.pkl")):
        try:
            with open(chunk_path, "rb") as f:
                completed_scenarios.extend(pickle.load(f))
        except (EOFError, pickle.UnpicklingError) as e:
            print(f"  WARN: skipping corrupt chunk {chunk_path.name}: {e}")
    completed_ids = {s['scenario_id'] for s in completed_scenarios}
    if completed_ids:
        print(f"Resume: found {len(completed_ids)} already-completed scenarios in {partial_dir}")

    worker_args_remaining = [a for a in worker_args if a[0] not in completed_ids]

    # Estimate time
    # Rough estimate: 5 seconds per scenario for A* planning
    remaining_count = len(worker_args_remaining)
    estimated_time_sequential = remaining_count * 5 / 3600
    estimated_time_parallel = estimated_time_sequential / num_workers

    print(f"Starting scenario generation...")
    print(f"  Remaining: {remaining_count:,} / {num_scenarios:,}")
    print(f"  Estimated time (sequential): {estimated_time_sequential:.1f} hours")
    print(f"  Estimated time (parallel): {estimated_time_parallel:.1f} hours")
    print()

    # Generate scenarios in parallel
    start_time = time.time()

    def _flush_chunk(buf: List[dict]) -> None:
        if not buf:
            return
        ids = [s['scenario_id'] for s in buf]
        lo, hi = min(ids), max(ids)
        chunk_path = partial_dir / f"chunk_{lo:06d}_{hi:06d}.pkl"
        tmp_path = chunk_path.with_suffix(".pkl.tmp")
        with open(tmp_path, "wb") as f:
            pickle.dump(buf, f, protocol=pickle.HIGHEST_PROTOCOL)
        tmp_path.rename(chunk_path)

    if worker_args_remaining:
        with Pool(processes=num_workers) as pool:
            pending: List[dict] = []
            for s in tqdm(
                pool.imap_unordered(plan_scenario_worker, worker_args_remaining),
                total=remaining_count,
                desc="Generating scenarios",
                unit="scenario",
            ):
                pending.append(s)
                completed_scenarios.append(s)
                if len(pending) >= CHUNK_SIZE:
                    _flush_chunk(pending)
                    pending = []
            _flush_chunk(pending)
    else:
        print("  All scenarios already complete; skipping Pool stage.")

    # Sort by scenario_id so the canonical pickle is deterministic
    # regardless of imap_unordered arrival order.
    scenarios = sorted(completed_scenarios, key=lambda s: s['scenario_id'])

    elapsed_time = time.time() - start_time

    # Compute statistics
    successful_scenarios = sum(1 for s in scenarios if s['planning_success'])
    total_waypoints = sum(s['num_waypoints'] for s in scenarios)
    avg_waypoints = total_waypoints / num_scenarios
    avg_path_length = np.mean([s['path_length'] for s in scenarios])

    print()
    print("="*70)
    print("Scenario Generation Summary")
    print("="*70)
    print(f"  Total scenarios: {num_scenarios:,}")
    print(f"  Successful planning: {successful_scenarios:,} ({successful_scenarios/num_scenarios:.1%})")
    print(f"  Failed planning: {num_scenarios - successful_scenarios:,}")
    print(f"  Average waypoints: {avg_waypoints:.1f}")
    print(f"  Average path length: {avg_path_length:.1f}m")
    print(f"  Generation time: {elapsed_time/60:.1f} minutes")
    print(f"  Time per scenario: {elapsed_time/num_scenarios:.2f} seconds")
    print(f"  Speedup vs sequential: {num_workers:.1f}× (theoretical)")
    print()

    # Create dataset
    dataset = {
        'scenarios': scenarios,
        'metadata': {
            'num_scenarios': num_scenarios,
            'successful_planning': successful_scenarios,
            'room_xdim': room_xdim,
            'room_ydim': room_ydim,
            'obstacle_intensity': obstacle_intensity,
            'boundary_safety_margin': boundary_safety_margin,
            'max_obstacles': max_obstacles,
            'base_seed': seed,
            'num_workers': num_workers,
            'generation_time_seconds': elapsed_time,
            'creation_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'avg_waypoints': float(avg_waypoints),
            'avg_path_length': float(avg_path_length),
        }
    }

    # Save to pickle
    print(f"Saving scenarios to: {output}")
    with open(output_path, 'wb') as f:
        pickle.dump(dataset, f, protocol=pickle.HIGHEST_PROTOCOL)

    file_size_mb = output_path.stat().st_size / 1024 / 1024
    print(f"✓ Saved successfully ({file_size_mb:.1f} MB)")

    # Remove partial chunks now that the canonical pickle is on disk.
    for chunk_path in partial_dir.glob("chunk_*.pkl"):
        chunk_path.unlink()
    try:
        partial_dir.rmdir()
    except OSError:
        pass
    
    # Save configuration file alongside the scenarios
    config_output_path = output_path.with_suffix('.config.yaml')
    print(f"Saving configuration to: {config_output_path}")
    with open(config_output_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)
    
    print(f"✓ Configuration saved")
    print()

    print("="*70)
    print("Next Steps")
    print("="*70)
    print("Files saved:")
    print(f"  • Scenarios: {output}")
    print(f"  • Configuration: {config_output_path}")
    print()
    print("1. Visualize scenarios:")
    print(f"   python src/navigation/imitation/forest/visualize_scenarios.py {output}")
    print()
    print("2. Collect demonstrations from scenarios:")
    print(f"   python src/navigation/imitation/forest/collect_demos_vmap.py {output}")
    print()
    print("3. Alternative: Collect demonstrations (single-threaded):")
    print(f"   python src/navigation/imitation/forest/collect_forest_demos.py")
    print()
    print("="*70)


if __name__ == "__main__":
    app()
