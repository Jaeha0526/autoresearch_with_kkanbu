"""
Parallel Forest Navigation: Student Policy Evaluation

Parallelized version of eval_forest_student.py that runs 10-100x faster
while preserving exact functional equivalence.

Uses batched environment stepping to evaluate multiple episodes simultaneously.

Usage:
    # Called from eval_forest_student.py with --parallel flag
    python src/navigation/imitation/forest/eval_forest_student.py \\
        --student-checkpoint <path> \\
        --parallel \\
        --batch-size 32 \\
        --num-episodes 100
"""

import jax
import jax.numpy as jnp
import numpy as np
from typing import Tuple

from .parallel_episode_runner import (
    create_batched_velocity_inference,
    create_batched_trajectory_inference,
    run_episodes_parallel,
    extract_episode_results,
)
from navigation.imitation.forest.trajectory_to_velocity_wrapper import trajectory_to_velocity


def run_parallel_evaluation(
    # Network and parameters
    student_network,
    student_params,
    trajectory_mode: bool,
    trajectory_horizon: int,

    # Environment
    env,
    reset_fn,
    step_fn,

    # Evaluation settings
    episode_keys: list,
    max_steps: int,
    batch_size: int,

    # Trajectory mode parameters
    lookahead_index: int = 1,
    pp_max_speed: float = 1.0,
    pp_max_yaw_rate: float = 1.0,

    # Observation scaling for generalization (trajectory mode only)
    obs_scale_distance: float = 1.0,
    obs_scale_x: float = 1.0,
    obs_scale_y: float = 1.0,

    # Observation masking for ablation studies
    obs_mask_indices = None,
) -> list:
    """
    Run parallel evaluation across multiple episodes.

    Args:
        student_network: Student network (velocity or trajectory)
        student_params: Network parameters
        trajectory_mode: Whether using trajectory prediction
        trajectory_horizon: Number of waypoints (only for trajectory mode)
        env: Environment
        reset_fn: JIT-compiled reset function
        step_fn: JIT-compiled step function
        episode_keys: Pre-generated list of RNG keys for each episode
        max_steps: Max steps per episode
        batch_size: Number of episodes to run in parallel
        lookahead_index: Pure pursuit lookahead (trajectory mode only)
        pp_max_speed: Pure pursuit max speed (trajectory mode only)
        pp_max_yaw_rate: Pure pursuit max yaw rate (trajectory mode only)
        obs_scale_distance: Scale factor for normalized_distance (eval_diagonal / train_diagonal)
        obs_scale_x: Scale factor for normalized_robot_x (eval_xdim / train_xdim)
        obs_scale_y: Scale factor for normalized_robot_y (eval_ydim / train_ydim)
        obs_mask_indices: JAX array of observation indices to keep (for ablation studies)

    Returns:
        results: List of per-episode result dictionaries
    """
    num_episodes = len(episode_keys)

    print(f"\n{'='*70}")
    print(f"Parallel Evaluation Configuration")
    print(f"{'='*70}")
    print(f"  Mode: {'🎯 Trajectory Prediction' if trajectory_mode else 'Velocity Prediction'}")
    print(f"  Batch size: {batch_size} episodes per batch")
    print(f"  Total episodes: {num_episodes}")
    print(f"  Batches: {(num_episodes + batch_size - 1) // batch_size}")
    print(f"  Max steps: {max_steps}")
    if trajectory_mode:
        print(f"  Trajectory horizon: {trajectory_horizon} waypoints")
        print(f"  Pure pursuit lookahead: waypoint[{lookahead_index}]")
    print(f"{'='*70}\n")

    # Create batched inference function
    if trajectory_mode:
        print("Creating batched trajectory inference function...")
        student_inference_fn = create_batched_trajectory_inference(
            network_apply_fn=student_network.apply,
            params=student_params,
            trajectory_to_velocity_fn=trajectory_to_velocity,
            lookahead_index=lookahead_index,
            pp_max_speed=pp_max_speed,
            pp_max_yaw_rate=pp_max_yaw_rate,
            obs_scale_distance=obs_scale_distance,
            obs_scale_x=obs_scale_x,
            obs_scale_y=obs_scale_y,
            obs_mask_indices=obs_mask_indices,
        )
    else:
        print("Creating batched velocity inference function...")
        student_inference_fn = create_batched_velocity_inference(
            network_apply_fn=student_network.apply,
            params=student_params,
            obs_mask_indices=obs_mask_indices,
        )
    print("✓ Batched inference function created")

    # Run evaluation in batches
    results = []
    num_batches = (num_episodes + batch_size - 1) // batch_size

    print(f"\n{'='*70}")
    print(f"Running Batched Evaluation...")
    print(f"{'='*70}")
    print(f"⏳ First batch will take 2-5 minutes for initial JIT compilation...")
    print()

    for batch_idx in range(num_batches):
        # Determine actual batch size (last batch may be smaller)
        start_idx = batch_idx * batch_size
        end_idx = min(start_idx + batch_size, num_episodes)
        current_batch_size = end_idx - start_idx

        # Use pre-generated episode keys for this batch
        batch_rngs = jnp.stack(episode_keys[start_idx:end_idx])

        # Run batch in parallel
        batch_results = run_episodes_parallel(
            student_inference_fn=student_inference_fn,
            env=env,
            reset_fn=reset_fn,
            step_fn=step_fn,
            rngs=batch_rngs,
            max_steps=max_steps,
            trajectory_mode=trajectory_mode,
        )

        # Extract per-episode results
        batch_episode_results = extract_episode_results(batch_results)
        results.extend(batch_episode_results)

        # Print progress
        episodes_completed = min((batch_idx + 1) * batch_size, num_episodes)

        if batch_idx == 0:
            print("✓ Initial JIT compilation complete! Batches will now run quickly.")
            print()

        # Print batch statistics
        batch_successes = [r['success'] for r in batch_episode_results]
        batch_success_rate = np.mean(batch_successes) * 100
        batch_collisions = sum(r['collided'] for r in batch_episode_results)
        batch_falls = sum(r['fell'] for r in batch_episode_results)

        print(f"  Batch {batch_idx+1}/{num_batches} complete "
              f"({episodes_completed}/{num_episodes} episodes)")
        print(f"    Batch success rate: {batch_success_rate:.1f}% "
              f"(collisions: {batch_collisions}, falls: {batch_falls})")

        # Print failure details for this batch (similar to sequential)
        for result in batch_episode_results:
            if not result['success']:
                reason = result['failure_reason'] or 'unknown'
                # Only print if it's an interesting failure
                if reason in ['early_termination', 'robot_fell']:
                    episode_num = len(results)
                    print(f"      ✗ Episode {episode_num}: FAILED ({reason}) - "
                          f"Initial dist: {result['initial_distance']:.1f}m, "
                          f"Final dist: {result['final_distance']:.1f}m, "
                          f"Steps: {result['steps']}")

        # Print cumulative stats every few batches
        if (batch_idx + 1) % max(1, num_batches // 10) == 0 or batch_idx == num_batches - 1:
            cumulative_success_rate = np.mean([r['success'] for r in results]) * 100
            print(f"  → Cumulative success rate: {cumulative_success_rate:.1f}%")
            print()

    print(f"{'='*70}")
    print(f"Parallel Evaluation Complete!")
    print(f"{'='*70}\n")

    return results
