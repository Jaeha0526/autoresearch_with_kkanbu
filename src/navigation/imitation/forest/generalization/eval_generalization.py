"""
Forest Navigation: Generalization Testing

Evaluates trained student policy across multiple obstacle configurations
to test generalization capability.
"""

import jax
import jax.numpy as jnp
import sys
import os
from pathlib import Path
import json
from datetime import datetime
import typer
import numpy as np
from typing import Dict, List, Any
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for headless environments

# Go up 5 levels: generalization/ -> forest/ -> imitation/ -> navigation/ -> src/
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))))

from navigation.envs.go1_navigation_forest_env_v5 import Go1NavigationForestEnvV5, default_config
from navigation.envs.hierarchical_navigation_wrapper import HierarchicalNavigationWrapper
from navigation.networks.student_policy_network import StudentPolicyNetwork, TrajectoryPolicyNetwork
from navigation.networks.locomotion_policy_network import LocomotionPolicyNetwork
from navigation.imitation.forest.trajectory_to_velocity_wrapper import (
    trajectory_to_velocity,
    extract_robot_state_from_env
)
from orbax import checkpoint as ocp
from ml_collections import config_dict

# Import parallel evaluation components
from navigation.imitation.forest.parallel_episode_runner import (
    run_episodes_parallel,
    extract_episode_results,
    create_batched_velocity_inference,
    create_batched_trajectory_inference,
)

EPSILON = 1e-6

def load_locomotion_policy(checkpoint_path):
    """Load frozen locomotion policy."""
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_absolute():
        checkpoint_path = checkpoint_path.absolute()

    checkpointer = ocp.PyTreeCheckpointer()
    checkpoint_data = checkpointer.restore(str(checkpoint_path))

    normalizer_params = checkpoint_data[0]
    policy_params = checkpoint_data[1]

    # Get layer structure
    dense_layers = [k for k in policy_params['params'].keys()
                    if k.startswith('hidden_') or k.startswith('Dense_')]
    dense_layers.sort(key=lambda x: int(x.split('_')[-1]))

    # Get layer sizes
    layer_sizes = []
    for layer_name in dense_layers:
        kernel = policy_params['params'][layer_name]['kernel']
        layer_sizes.append(kernel.shape[1])

    policy_network = LocomotionPolicyNetwork(
        layer_sizes=layer_sizes,
        dense_layers=dense_layers
    )

    # Get action size
    last_layer_name = dense_layers[-1]
    output_size = policy_params['params'][last_layer_name]['kernel'].shape[1]
    action_size = int(output_size / 2)

    def apply_fn(_, obs):
        """Apply locomotion policy."""
        mean = normalizer_params['mean']['state']
        summed_var = normalizer_params['summed_variance']['state']
        count = normalizer_params['count']
        normalized_obs = (obs - mean) / jnp.sqrt(summed_var / count + EPSILON)

        actions = policy_network.apply(
            {'params': policy_params['params']},
            normalized_obs
        )

        return jnp.tanh(actions[..., :action_size])

    return apply_fn, (normalizer_params, policy_params)


def load_student_policy(checkpoint_path, scale_outputs=True):
    """
    Load trained student policy from behavioral cloning checkpoint (velocity mode).

    Args:
        checkpoint_path: Path to student checkpoint
        scale_outputs: Whether to scale tanh outputs to match expert action ranges

    Returns:
        network: Student policy network
        params: Student policy parameters
        metadata: Training metadata
    """
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_absolute():
        checkpoint_path = checkpoint_path.absolute()

    checkpointer = ocp.PyTreeCheckpointer()
    checkpoint_data = checkpointer.restore(str(checkpoint_path))

    params = checkpoint_data['params']

    # Infer architecture
    dense_layers = sorted([k for k in params['params'].keys() if k.startswith('Dense_')])

    hidden_sizes = []
    for layer_name in dense_layers[:-1]:  # All except output layer
        kernel_shape = params['params'][layer_name]['kernel'].shape
        hidden_sizes.append(kernel_shape[1])

    # Count total parameters
    num_params = sum(p.size for p in jax.tree_util.tree_leaves(params))

    # Create metadata
    metadata = {
        'hidden_sizes': hidden_sizes,
        'num_parameters': num_params,
        'num_steps': 'unknown',
        'final_loss': float(checkpoint_data.get('best_val_loss', 0.0))
    }

    # Create network
    network = StudentPolicyNetwork(
        hidden_layer_sizes=tuple(hidden_sizes),
        action_size=3,
        scale_outputs=scale_outputs
    )

    return network, params, metadata


def load_trajectory_policy(checkpoint_path, trajectory_horizon=10, trajectory_scale=5.0):
    """
    Load trained trajectory prediction policy from behavioral cloning checkpoint.

    Args:
        checkpoint_path: Path to trajectory student checkpoint
        trajectory_horizon: Number of waypoints predicted
        trajectory_scale: Max waypoint distance scaling

    Returns:
        network: Trajectory policy network
        params: Trajectory policy parameters
        metadata: Training metadata
    """
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_absolute():
        checkpoint_path = checkpoint_path.absolute()

    checkpointer = ocp.PyTreeCheckpointer()
    checkpoint_data = checkpointer.restore(str(checkpoint_path))

    # Extract components
    params = checkpoint_data['params']

    # Infer architecture from parameter shapes
    dense_layers = sorted([k for k in params['params'].keys() if k.startswith('Dense_')])

    hidden_sizes = []
    for layer_name in dense_layers[:-1]:  # All except output layer
        kernel_shape = params['params'][layer_name]['kernel'].shape
        hidden_sizes.append(kernel_shape[1])

    # Output dimension should be 2 * horizon
    output_layer = dense_layers[-1]
    output_dim = params['params'][output_layer]['kernel'].shape[1]

    # Check if this is actually a trajectory checkpoint (not velocity)
    if output_dim == 3:
        raise ValueError(
            f"❌ ERROR: Attempting to load a VELOCITY checkpoint with --trajectory-mode!\n"
            f"   Checkpoint output dimension: {output_dim} (velocity: vx, vy, vyaw)\n"
            f"   Expected: {2 * trajectory_horizon} (trajectory: {trajectory_horizon} waypoints × 2D)\n\n"
            f"   Solutions:\n"
            f"   1. Use a trajectory-trained checkpoint (e.g., bc_trajectory_training_*/checkpoints/best)\n"
            f"   2. OR remove --trajectory-mode to use velocity prediction\n"
        )

    inferred_horizon = output_dim // 2

    if inferred_horizon != trajectory_horizon:
        print(f"⚠️  Warning: Specified horizon ({trajectory_horizon}) doesn't match checkpoint ({inferred_horizon})")
        print(f"   Using checkpoint horizon: {inferred_horizon}")
        trajectory_horizon = inferred_horizon

    # Count total parameters
    num_params = sum(p.size for p in jax.tree_util.tree_leaves(params))

    # Create metadata
    metadata = {
        'hidden_sizes': hidden_sizes,
        'trajectory_horizon': trajectory_horizon,
        'output_dimension': output_dim,
        'num_parameters': num_params,
        'final_loss': float(checkpoint_data.get('best_val_loss', 0.0))
    }

    # Recreate network with inferred architecture
    network = TrajectoryPolicyNetwork(
        hidden_layer_sizes=tuple(hidden_sizes),
        trajectory_horizon=trajectory_horizon,
        scale_outputs=True,
        trajectory_scale=trajectory_scale
    )

    return network, params, metadata


def create_env_with_config(config_override: Dict[str, Any], locomotion_apply_fn, locomotion_params):
    """Create forest environment with custom configuration."""
    # Start with default config
    config = default_config()

    # Apply overrides
    if 'obstacle_config' in config_override:
        for key, value in config_override['obstacle_config'].items():
            config.obstacle_config[key] = value

    if 'room_config' in config_override:
        for key, value in config_override['room_config'].items():
            config.room_config[key] = value

    if 'goal_config' in config_override:
        for key, value in config_override['goal_config'].items():
            config.goal_config[key] = value

    if 'spawn_config' in config_override:
        for key, value in config_override['spawn_config'].items():
            config.spawn_config[key] = value

    # Create environment
    base_env = Go1NavigationForestEnvV5(config=config)

    env = HierarchicalNavigationWrapper(
        env=base_env,
        locomotion_apply_fn=locomotion_apply_fn,
        locomotion_params=locomotion_params,
        locomotion_obs_size=48,
    )

    return env, config


def run_episode(student_inference_fn, reset_fn, step_fn, rng, max_steps=10000, trajectory_mode=False):
    """Run single evaluation episode.

    Args:
        student_inference_fn: JIT-compiled inference function (obs -> action for velocity, (obs, state) -> action for trajectory)
        reset_fn: JIT-compiled reset function
        step_fn: JIT-compiled step function
        rng: Random key
        max_steps: Maximum steps per episode
        trajectory_mode: Whether using trajectory prediction mode
    """
    # Reset environment
    rng, reset_key = jax.random.split(rng)
    state = reset_fn(reset_key)

    # Extract goal for metrics
    goal_pos = state.info['goal_position']
    spawn_pos = state.info['spawn_position']
    initial_distance = jnp.linalg.norm(goal_pos - spawn_pos)

    # Track trajectory
    trajectory = [state.data.qpos[:2]]
    distances_to_goal = [initial_distance]

    # Run episode
    done = False
    steps = 0
    collided = False
    timeout = False
    fell = False
    got_stuck = False
    min_clearance = float('inf')

    while not done and steps < max_steps:
        # Get observation
        obs = state.obs['state']

        # Student policy action
        if trajectory_mode:
            # In trajectory mode, inference_fn expects (obs, robot_state)
            action = student_inference_fn(obs, state)
        else:
            # In velocity mode, inference_fn only needs obs
            action = student_inference_fn(obs)

        # Step environment
        state = step_fn(state, action)
        done = state.done
        steps += 1

        # Track trajectory
        trajectory.append(state.data.qpos[:2])

        current_distance = jnp.linalg.norm(goal_pos - state.data.qpos[:2])
        distances_to_goal.append(current_distance)

        # Check collision
        if 'reward/collision' in state.metrics and state.metrics['reward/collision'] < -0.5:
            collided = True

        # Track minimum clearance (boundary metric is proximity penalty)
        # boundary = 1.0 means at collision threshold, 0.0 means safe
        if 'reward/boundary' in state.metrics:
            # Inverse relationship: high boundary penalty = low clearance
            boundary_penalty = float(state.metrics['reward/boundary'])
            # Estimate clearance (rough approximation)
            estimated_clearance = (1.0 - boundary_penalty) * 0.5  # 0.5m safety margin
            min_clearance = min(min_clearance, estimated_clearance)

        # Check if fell
        upvector_z = float(state.data.xmat[0, 2, 2])
        if upvector_z < 0.0:
            fell = True

    # Timeout check
    if steps >= max_steps:
        timeout = True

    # Success check
    goal_reached = state.metrics.get('reward/goal_reached', 0.0) > 0.5

    # Final metrics
    final_robot_pos = state.data.qpos[:2]
    final_distance = float(jnp.linalg.norm(goal_pos - final_robot_pos))

    # Calculate path efficiency
    trajectory_array = jnp.array(trajectory)
    path_segments = jnp.linalg.norm(trajectory_array[1:] - trajectory_array[:-1], axis=1)
    actual_distance = float(jnp.sum(path_segments))
    path_efficiency = float(initial_distance / (actual_distance + 1e-6))

    # Determine failure reason
    failure_reason = None
    if not goal_reached:
        if fell:
            failure_reason = "robot_fell"
        elif collided:
            failure_reason = "collision"
        elif timeout:
            # Check if robot made progress or got stuck
            check_window = max(1000, int(steps * 0.2))
            if len(distances_to_goal) > check_window:
                early_distance = float(jnp.mean(jnp.array(distances_to_goal[:check_window])))
                late_distance = float(jnp.mean(jnp.array(distances_to_goal[-check_window:])))
                progress = early_distance - late_distance

                # If made less than 1m progress in last 20%, consider it stuck
                if progress < 1.0:
                    failure_reason = "stuck_timeout"
                    got_stuck = True
                else:
                    failure_reason = "timeout_insufficient_progress"
            else:
                failure_reason = "timeout_short_episode"
        else:
            failure_reason = "early_termination"

    return {
        'success': bool(goal_reached),
        'steps': int(steps),
        'collided': bool(collided),
        'fell': bool(fell),
        'timeout': bool(timeout),
        'got_stuck': bool(got_stuck),
        'failure_reason': failure_reason,
        'initial_distance': float(initial_distance),
        'final_distance': final_distance,
        'path_efficiency': path_efficiency,
        'min_clearance': min_clearance if min_clearance != float('inf') else 0.0,
    }


def evaluate_configuration(
    config_name: str,
    config_override: Dict[str, Any],
    student_network,
    student_params,
    locomotion_apply_fn,
    locomotion_params,
    num_episodes: int,
    seed: int,
    max_steps: int = 10000,
    batch_size: int = 32,
    trajectory_mode: bool = False,
    trajectory_horizon: int = 10,
    lookahead_index: int = 1,
    pp_max_speed: float = 0.75,
    pp_max_yaw_rate: float = 0.75,
    spawn_distance_bias: float = 0.0,
) -> Dict[str, Any]:
    """Evaluate policy on a specific configuration.

    Args:
        config_name: Name of the configuration being tested
        config_override: Configuration overrides
        student_network: Student policy network
        student_params: Student policy parameters
        locomotion_apply_fn: Locomotion policy apply function
        locomotion_params: Locomotion policy parameters
        num_episodes: Number of episodes to evaluate
        seed: Random seed
        max_steps: Maximum steps per episode
        batch_size: Batch size for parallel evaluation
        trajectory_mode: Whether using trajectory prediction mode
        trajectory_horizon: Trajectory horizon (only for trajectory mode)
        lookahead_index: Pure pursuit lookahead index (only for trajectory mode)
        pp_max_speed: Pure pursuit max speed (only for trajectory mode)
        pp_max_yaw_rate: Pure pursuit max yaw rate (only for trajectory mode)
    """
    print(f"\n  Evaluating: {config_name}")

    # Apply spawn distance bias to config override if specified
    if spawn_distance_bias > 0:
        # Create a deep copy to avoid mutating the original dictionary
        # (JAX tracing issues with mutated dicts containing strings)
        import copy
        config_override = copy.deepcopy(config_override)
        if 'spawn_config' not in config_override:
            config_override['spawn_config'] = {}
        config_override['spawn_config']['method'] = 'distance_biased'
        config_override['spawn_config']['distance_bias'] = spawn_distance_bias

    # Create environment with overridden config
    env, env_config = create_env_with_config(config_override, locomotion_apply_fn, locomotion_params)

    # Create JIT-compiled functions
    reset_fn = jax.jit(env.reset)
    step_fn = jax.jit(env.step)

    # PRE-GENERATE ALL EPISODE RNG KEYS SEQUENTIALLY
    # This ensures deterministic evaluation
    rng = jax.random.PRNGKey(seed)
    episode_keys = []
    for i in range(num_episodes):
        rng, key = jax.random.split(rng)
        episode_keys.append(key)

    # Choose evaluation mode based on batch_size
    if batch_size > 1:
        # PARALLEL EVALUATION (10-100x faster)
        print(f"    Using parallel evaluation (batch_size={batch_size})")

        # Create batched inference function based on mode
        if trajectory_mode:
            student_inference_batched = create_batched_trajectory_inference(
                student_network.apply,
                student_params,
                trajectory_to_velocity,  # Pass trajectory-to-velocity conversion function
                lookahead_index=lookahead_index,
                pp_max_speed=pp_max_speed,
                pp_max_yaw_rate=pp_max_yaw_rate
            )
        else:
            student_inference_batched = create_batched_velocity_inference(
                student_network.apply, student_params
            )

        # Run batched episodes
        num_batches = (num_episodes + batch_size - 1) // batch_size
        episode_results = []

        for batch_idx in range(num_batches):
            start_idx = batch_idx * batch_size
            end_idx = min(start_idx + batch_size, num_episodes)
            current_batch_size = end_idx - start_idx

            # Get keys for this batch
            batch_rngs = jnp.stack(episode_keys[start_idx:end_idx])

            # Run parallel episodes
            batch_results = run_episodes_parallel(
                student_inference_fn=student_inference_batched,
                env=env,
                reset_fn=reset_fn,
                step_fn=step_fn,
                rngs=batch_rngs,
                max_steps=max_steps,
                trajectory_mode=trajectory_mode
            )

            # Extract episode results
            batch_episode_results = extract_episode_results(batch_results)
            episode_results.extend(batch_episode_results)

            # Progress indicator
            success_so_far = sum(r['success'] for r in episode_results) / len(episode_results) * 100
            print(f"    {len(episode_results)}/{num_episodes} episodes - Success: {success_so_far:.1f}%", end='\r')

        print()  # New line after progress

    else:
        # SEQUENTIAL EVALUATION (slower but compatible)
        print(f"    Using sequential evaluation (batch_size=1)")

        # Create inference function based on mode
        if trajectory_mode:
            # Trajectory mode: obs + robot state -> trajectory -> velocity
            @jax.jit
            def student_inference(obs, env_state):
                """Trajectory policy: obs -> trajectory -> pure pursuit -> velocity."""
                # Predict trajectory
                trajectory = student_network.apply(student_params, obs)

                # Extract robot state from environment
                robot_pos, robot_vel, robot_heading = extract_robot_state_from_env(env_state)

                # Convert trajectory to velocity using pure pursuit
                velocity = trajectory_to_velocity(
                    trajectory=trajectory,
                    robot_pos=robot_pos,
                    robot_vel=robot_vel,
                    robot_heading=robot_heading,
                    lookahead_index=lookahead_index,
                    max_speed=pp_max_speed,
                    max_yaw_rate=pp_max_yaw_rate,
                    goal_threshold=0.5,
                )
                return velocity
        else:
            # Velocity mode: obs -> velocity
            @jax.jit
            def student_inference(obs):
                return student_network.apply(student_params, obs)

        episode_results = []
        for ep in range(num_episodes):
            result = run_episode(student_inference, reset_fn, step_fn, episode_keys[ep], max_steps, trajectory_mode=trajectory_mode)
            episode_results.append(result)

            # Progress indicator
            if (ep + 1) % 10 == 0:
                success_so_far = sum(r['success'] for r in episode_results) / len(episode_results) * 100
                print(f"    {ep + 1}/{num_episodes} episodes - Success: {success_so_far:.1f}%", end='\r')

        print()  # New line after progress

    # Aggregate metrics
    successes = [r['success'] for r in episode_results]
    success_rate = sum(successes) / len(successes) * 100

    collision_rate = sum(r['collided'] for r in episode_results) / len(episode_results) * 100
    fall_rate = sum(r['fell'] for r in episode_results) / len(episode_results) * 100

    successful_episodes = [r for r in episode_results if r['success']]

    avg_steps = np.mean([r['steps'] for r in successful_episodes]) if successful_episodes else 0
    avg_path_efficiency = np.mean([r['path_efficiency'] for r in successful_episodes]) if successful_episodes else 0
    avg_min_clearance = np.mean([r['min_clearance'] for r in episode_results])

    # Failure breakdown
    failure_reasons = {}
    for r in episode_results:
        if not r['success'] and r['failure_reason']:
            failure_reasons[r['failure_reason']] = failure_reasons.get(r['failure_reason'], 0) + 1

    results = {
        'config_name': config_name,
        'config_override': config_override,
        'num_episodes': num_episodes,
        'success_rate': success_rate,
        'collision_rate': collision_rate,
        'fall_rate': fall_rate,
        'avg_steps_to_goal': avg_steps,
        'avg_path_efficiency': avg_path_efficiency,
        'avg_min_clearance': avg_min_clearance,
        'failure_reasons': failure_reasons,
        'episode_results': episode_results,
    }

    print(f"    ✓ Success: {success_rate:.1f}% | Collision: {collision_rate:.1f}% | Avg Steps: {avg_steps:.0f}")

    return results


def generate_plots(all_results: List[Dict[str, Any]], test_suite_name: str, output_dir: Path):
    """
    Generate systematic plots based on test suite type.

    Automatically detects test suite characteristics and generates appropriate
    visualizations following the established pattern from GENERALIZATION_PROGRESS.md.
    """
    print("\n" + "="*70)
    print("Generating Visualizations")
    print("="*70)

    # Extract data
    labels = [r['label'] for r in all_results]
    success_rates = [r['success_rate'] for r in all_results]
    collision_rates = [r['collision_rate'] for r in all_results]
    config_names = [r['config_name'] for r in all_results]

    # Identify baseline (training configuration)
    baseline_idx = None
    baseline_success = None
    for i, name in enumerate(config_names):
        if 'Baseline' in name or 'Training' in labels[i]:
            baseline_idx = i
            baseline_success = success_rates[i]
            break

    # If no explicit baseline, use first config
    if baseline_idx is None:
        baseline_idx = 0
        baseline_success = success_rates[0]

    # Calculate performance degradation
    degradation = [(success_rates[i] - baseline_success) for i in range(len(success_rates))]

    # Determine plot type based on test suite name
    suite_lower = test_suite_name.lower()

    if 'density' in suite_lower:
        _plot_density_sweep(labels, success_rates, collision_rates, degradation, baseline_idx, output_dir)
    elif 'room' in suite_lower:
        # Check for 'room' before 'size' to avoid matching "room size" as obstacle size
        _plot_room_size_sweep(labels, success_rates, collision_rates, degradation, baseline_idx, output_dir)
    elif 'size' in suite_lower:
        _plot_size_sweep(labels, success_rates, collision_rates, degradation, baseline_idx, output_dir)
    elif 'shape' in suite_lower:
        _plot_shape_sweep(labels, success_rates, collision_rates, degradation, baseline_idx, output_dir)
    elif 'stress' in suite_lower:
        _plot_stress_test(labels, success_rates, collision_rates, degradation, baseline_idx, output_dir)
    else:
        # Generic plots for unknown test suite types
        _plot_generic(labels, success_rates, collision_rates, degradation, baseline_idx, output_dir)

    print(f"\n✓ Plots saved to: {output_dir}")


def _plot_density_sweep(labels, success_rates, collision_rates, degradation, baseline_idx, output_dir):
    """Generate plots for obstacle density generalization testing."""
    # Plot 1: Success Rate vs Density
    plt.figure(figsize=(10, 6))
    plt.plot(range(len(labels)), success_rates, marker='o', linewidth=2, markersize=8, color='#2ecc71')
    plt.axhline(y=success_rates[baseline_idx], color='red', linestyle='--', linewidth=1.5, label='Baseline (Training)')
    plt.xlabel('Obstacle Density Configuration', fontsize=12, fontweight='bold')
    plt.ylabel('Success Rate (%)', fontsize=12, fontweight='bold')
    plt.title('Success Rate vs Obstacle Density', fontsize=14, fontweight='bold')
    plt.xticks(range(len(labels)), labels, rotation=45, ha='right')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / 'success_rate_vs_density.png', dpi=300, bbox_inches='tight')
    plt.close()

    # Plot 2: Collision Rate vs Density
    plt.figure(figsize=(10, 6))
    plt.plot(range(len(labels)), collision_rates, marker='o', linewidth=2, markersize=8, color='#e74c3c')
    plt.axhline(y=collision_rates[baseline_idx], color='blue', linestyle='--', linewidth=1.5, label='Baseline (Training)')
    plt.xlabel('Obstacle Density Configuration', fontsize=12, fontweight='bold')
    plt.ylabel('Collision Rate (%)', fontsize=12, fontweight='bold')
    plt.title('Collision Rate vs Obstacle Density', fontsize=14, fontweight='bold')
    plt.xticks(range(len(labels)), labels, rotation=45, ha='right')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / 'collision_rate_vs_density.png', dpi=300, bbox_inches='tight')
    plt.close()

    # Plot 3: Combined Success/Collision
    fig, ax1 = plt.subplots(figsize=(12, 6))
    ax1.plot(range(len(labels)), success_rates, marker='o', linewidth=2, markersize=8, color='#2ecc71', label='Success Rate')
    ax1.set_xlabel('Obstacle Density Configuration', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Success Rate (%)', color='#2ecc71', fontsize=12, fontweight='bold')
    ax1.tick_params(axis='y', labelcolor='#2ecc71')
    ax1.set_xticks(range(len(labels)))
    ax1.set_xticklabels(labels, rotation=45, ha='right')
    ax1.grid(True, alpha=0.3)

    ax2 = ax1.twinx()
    ax2.plot(range(len(labels)), collision_rates, marker='s', linewidth=2, markersize=8, color='#e74c3c', label='Collision Rate')
    ax2.set_ylabel('Collision Rate (%)', color='#e74c3c', fontsize=12, fontweight='bold')
    ax2.tick_params(axis='y', labelcolor='#e74c3c')

    plt.title('Success vs Collision Trade-off (Density)', fontsize=14, fontweight='bold')
    fig.legend(loc='upper center', bbox_to_anchor=(0.5, -0.05), ncol=2)
    plt.tight_layout()
    plt.savefig(output_dir / 'success_collision_combined.png', dpi=300, bbox_inches='tight')
    plt.close()

    # Plot 4: Performance Degradation
    plt.figure(figsize=(10, 6))
    colors = ['red' if d < 0 else 'green' for d in degradation]
    plt.bar(range(len(labels)), degradation, color=colors, alpha=0.7, edgecolor='black')
    plt.axhline(y=0, color='black', linestyle='-', linewidth=1)
    plt.xlabel('Obstacle Density Configuration', fontsize=12, fontweight='bold')
    plt.ylabel('Performance Change vs Baseline (%)', fontsize=12, fontweight='bold')
    plt.title('Performance Degradation Analysis', fontsize=14, fontweight='bold')
    plt.xticks(range(len(labels)), labels, rotation=45, ha='right')
    plt.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(output_dir / 'performance_degradation.png', dpi=300, bbox_inches='tight')
    plt.close()


def _plot_size_sweep(labels, success_rates, collision_rates, degradation, baseline_idx, output_dir):
    """Generate plots for obstacle size generalization testing."""
    # Plot 1: Success Rate vs Radius
    plt.figure(figsize=(10, 6))
    plt.plot(range(len(labels)), success_rates, marker='o', linewidth=2, markersize=8, color='#3498db')
    plt.axhline(y=success_rates[baseline_idx], color='red', linestyle='--', linewidth=1.5, label='Baseline (Training)')
    plt.xlabel('Obstacle Size Configuration', fontsize=12, fontweight='bold')
    plt.ylabel('Success Rate (%)', fontsize=12, fontweight='bold')
    plt.title('Success Rate vs Obstacle Size', fontsize=14, fontweight='bold')
    plt.xticks(range(len(labels)), labels, rotation=45, ha='right')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / 'success_rate_vs_radius.png', dpi=300, bbox_inches='tight')
    plt.close()

    # Plot 2: Collision Rate vs Radius
    plt.figure(figsize=(10, 6))
    plt.plot(range(len(labels)), collision_rates, marker='o', linewidth=2, markersize=8, color='#e74c3c')
    plt.axhline(y=collision_rates[baseline_idx], color='blue', linestyle='--', linewidth=1.5, label='Baseline (Training)')
    plt.xlabel('Obstacle Size Configuration', fontsize=12, fontweight='bold')
    plt.ylabel('Collision Rate (%)', fontsize=12, fontweight='bold')
    plt.title('Collision Rate vs Obstacle Size', fontsize=14, fontweight='bold')
    plt.xticks(range(len(labels)), labels, rotation=45, ha='right')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / 'collision_rate_vs_radius.png', dpi=300, bbox_inches='tight')
    plt.close()

    # Plot 3: Combined
    fig, ax1 = plt.subplots(figsize=(12, 6))
    ax1.plot(range(len(labels)), success_rates, marker='o', linewidth=2, markersize=8, color='#2ecc71', label='Success Rate')
    ax1.set_xlabel('Obstacle Size Configuration', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Success Rate (%)', color='#2ecc71', fontsize=12, fontweight='bold')
    ax1.tick_params(axis='y', labelcolor='#2ecc71')
    ax1.set_xticks(range(len(labels)))
    ax1.set_xticklabels(labels, rotation=45, ha='right')
    ax1.grid(True, alpha=0.3)

    ax2 = ax1.twinx()
    ax2.plot(range(len(labels)), collision_rates, marker='s', linewidth=2, markersize=8, color='#e74c3c', label='Collision Rate')
    ax2.set_ylabel('Collision Rate (%)', color='#e74c3c', fontsize=12, fontweight='bold')
    ax2.tick_params(axis='y', labelcolor='#e74c3c')

    plt.title('Success vs Collision Trade-off (Size)', fontsize=14, fontweight='bold')
    fig.legend(loc='upper center', bbox_to_anchor=(0.5, -0.05), ncol=2)
    plt.tight_layout()
    plt.savefig(output_dir / 'success_collision_combined.png', dpi=300, bbox_inches='tight')
    plt.close()

    # Plot 4: Performance Degradation
    plt.figure(figsize=(10, 6))
    colors = ['red' if d < 0 else 'green' for d in degradation]
    plt.bar(range(len(labels)), degradation, color=colors, alpha=0.7, edgecolor='black')
    plt.axhline(y=0, color='black', linestyle='-', linewidth=1)
    plt.xlabel('Obstacle Size Configuration', fontsize=12, fontweight='bold')
    plt.ylabel('Performance Change vs Baseline (%)', fontsize=12, fontweight='bold')
    plt.title('Performance Degradation Analysis', fontsize=14, fontweight='bold')
    plt.xticks(range(len(labels)), labels, rotation=45, ha='right')
    plt.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(output_dir / 'performance_degradation.png', dpi=300, bbox_inches='tight')
    plt.close()


def _plot_shape_sweep(labels, success_rates, collision_rates, degradation, baseline_idx, output_dir):
    """Generate plots for obstacle shape generalization testing."""
    # Plot 1: Success Rate vs Shape
    plt.figure(figsize=(10, 6))
    plt.bar(range(len(labels)), success_rates, color='#9b59b6', alpha=0.7, edgecolor='black')
    plt.axhline(y=success_rates[baseline_idx], color='red', linestyle='--', linewidth=2, label='Baseline (Training)')
    plt.xlabel('Obstacle Shape Configuration', fontsize=12, fontweight='bold')
    plt.ylabel('Success Rate (%)', fontsize=12, fontweight='bold')
    plt.title('Success Rate vs Obstacle Shape', fontsize=14, fontweight='bold')
    plt.xticks(range(len(labels)), labels, rotation=45, ha='right')
    plt.grid(True, alpha=0.3, axis='y')
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / 'success_rate_vs_shape.png', dpi=300, bbox_inches='tight')
    plt.close()

    # Plot 2: Collision Rate vs Shape
    plt.figure(figsize=(10, 6))
    plt.bar(range(len(labels)), collision_rates, color='#e74c3c', alpha=0.7, edgecolor='black')
    plt.axhline(y=collision_rates[baseline_idx], color='blue', linestyle='--', linewidth=2, label='Baseline (Training)')
    plt.xlabel('Obstacle Shape Configuration', fontsize=12, fontweight='bold')
    plt.ylabel('Collision Rate (%)', fontsize=12, fontweight='bold')
    plt.title('Collision Rate vs Obstacle Shape', fontsize=14, fontweight='bold')
    plt.xticks(range(len(labels)), labels, rotation=45, ha='right')
    plt.grid(True, alpha=0.3, axis='y')
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / 'collision_rate_vs_shape.png', dpi=300, bbox_inches='tight')
    plt.close()

    # Plot 3: Combined
    fig, ax1 = plt.subplots(figsize=(12, 6))
    x = range(len(labels))
    width = 0.35
    ax1.bar([i - width/2 for i in x], success_rates, width, label='Success Rate', color='#2ecc71', alpha=0.7, edgecolor='black')
    ax1.set_xlabel('Obstacle Shape Configuration', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Success Rate (%)', fontsize=12, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=45, ha='right')
    ax1.grid(True, alpha=0.3, axis='y')

    ax2 = ax1.twinx()
    ax2.bar([i + width/2 for i in x], collision_rates, width, label='Collision Rate', color='#e74c3c', alpha=0.7, edgecolor='black')
    ax2.set_ylabel('Collision Rate (%)', fontsize=12, fontweight='bold')

    plt.title('Success vs Collision Trade-off (Shape)', fontsize=14, fontweight='bold')
    fig.legend(loc='upper center', bbox_to_anchor=(0.5, -0.05), ncol=2)
    plt.tight_layout()
    plt.savefig(output_dir / 'success_collision_combined.png', dpi=300, bbox_inches='tight')
    plt.close()

    # Plot 4: Performance Degradation
    plt.figure(figsize=(10, 6))
    colors = ['red' if d < 0 else 'green' for d in degradation]
    plt.bar(range(len(labels)), degradation, color=colors, alpha=0.7, edgecolor='black')
    plt.axhline(y=0, color='black', linestyle='-', linewidth=1)
    plt.xlabel('Obstacle Shape Configuration', fontsize=12, fontweight='bold')
    plt.ylabel('Performance Change vs Baseline (%)', fontsize=12, fontweight='bold')
    plt.title('Performance Degradation Analysis', fontsize=14, fontweight='bold')
    plt.xticks(range(len(labels)), labels, rotation=45, ha='right')
    plt.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(output_dir / 'performance_degradation.png', dpi=300, bbox_inches='tight')
    plt.close()


def _plot_room_size_sweep(labels, success_rates, collision_rates, degradation, baseline_idx, output_dir):
    """Generate plots for room size generalization testing."""
    # Plot 1: Success Rate vs Room Size
    plt.figure(figsize=(10, 6))
    plt.plot(range(len(labels)), success_rates, marker='o', linewidth=2, markersize=8, color='#f39c12')
    plt.axhline(y=success_rates[baseline_idx], color='red', linestyle='--', linewidth=1.5, label='Baseline (Training)')
    plt.xlabel('Room Size Configuration', fontsize=12, fontweight='bold')
    plt.ylabel('Success Rate (%)', fontsize=12, fontweight='bold')
    plt.title('Success Rate vs Room Size', fontsize=14, fontweight='bold')
    plt.xticks(range(len(labels)), labels, rotation=45, ha='right')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / 'success_rate_vs_room_size.png', dpi=300, bbox_inches='tight')
    plt.close()

    # Plot 2: Collision Rate vs Room Size
    plt.figure(figsize=(10, 6))
    plt.plot(range(len(labels)), collision_rates, marker='o', linewidth=2, markersize=8, color='#e74c3c')
    plt.axhline(y=collision_rates[baseline_idx], color='blue', linestyle='--', linewidth=1.5, label='Baseline (Training)')
    plt.xlabel('Room Size Configuration', fontsize=12, fontweight='bold')
    plt.ylabel('Collision Rate (%)', fontsize=12, fontweight='bold')
    plt.title('Collision Rate vs Room Size', fontsize=14, fontweight='bold')
    plt.xticks(range(len(labels)), labels, rotation=45, ha='right')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / 'collision_rate_vs_room_size.png', dpi=300, bbox_inches='tight')
    plt.close()

    # Plot 3: Combined
    fig, ax1 = plt.subplots(figsize=(12, 6))
    ax1.plot(range(len(labels)), success_rates, marker='o', linewidth=2, markersize=8, color='#2ecc71', label='Success Rate')
    ax1.set_xlabel('Room Size Configuration', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Success Rate (%)', color='#2ecc71', fontsize=12, fontweight='bold')
    ax1.tick_params(axis='y', labelcolor='#2ecc71')
    ax1.set_xticks(range(len(labels)))
    ax1.set_xticklabels(labels, rotation=45, ha='right')
    ax1.grid(True, alpha=0.3)

    ax2 = ax1.twinx()
    ax2.plot(range(len(labels)), collision_rates, marker='s', linewidth=2, markersize=8, color='#e74c3c', label='Collision Rate')
    ax2.set_ylabel('Collision Rate (%)', color='#e74c3c', fontsize=12, fontweight='bold')
    ax2.tick_params(axis='y', labelcolor='#e74c3c')

    plt.title('Success vs Collision Trade-off (Room Size)', fontsize=14, fontweight='bold')
    fig.legend(loc='upper center', bbox_to_anchor=(0.5, -0.05), ncol=2)
    plt.tight_layout()
    plt.savefig(output_dir / 'success_collision_combined.png', dpi=300, bbox_inches='tight')
    plt.close()

    # Plot 4: Performance Degradation
    plt.figure(figsize=(10, 6))
    colors = ['red' if d < 0 else 'green' for d in degradation]
    plt.bar(range(len(labels)), degradation, color=colors, alpha=0.7, edgecolor='black')
    plt.axhline(y=0, color='black', linestyle='-', linewidth=1)
    plt.xlabel('Room Size Configuration', fontsize=12, fontweight='bold')
    plt.ylabel('Performance Change vs Baseline (%)', fontsize=12, fontweight='bold')
    plt.title('Performance Degradation Analysis', fontsize=14, fontweight='bold')
    plt.xticks(range(len(labels)), labels, rotation=45, ha='right')
    plt.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(output_dir / 'performance_degradation.png', dpi=300, bbox_inches='tight')
    plt.close()


def _plot_stress_test(labels, success_rates, collision_rates, degradation, baseline_idx, output_dir):
    """Generate plots for combined stress test scenarios."""
    # Plot 1: Success Rate by Scenario
    plt.figure(figsize=(12, 6))
    colors_success = ['#2ecc71' if i == baseline_idx else '#3498db' for i in range(len(labels))]
    plt.bar(range(len(labels)), success_rates, color=colors_success, alpha=0.7, edgecolor='black')
    plt.axhline(y=success_rates[baseline_idx], color='red', linestyle='--', linewidth=2, label='Baseline')
    plt.xlabel('Stress Test Scenario', fontsize=12, fontweight='bold')
    plt.ylabel('Success Rate (%)', fontsize=12, fontweight='bold')
    plt.title('Success Rate by Scenario (Stress Test)', fontsize=14, fontweight='bold')
    plt.xticks(range(len(labels)), labels, rotation=45, ha='right')
    plt.grid(True, alpha=0.3, axis='y')
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / 'success_rate_by_scenario.png', dpi=300, bbox_inches='tight')
    plt.close()

    # Plot 2: Collision Rate by Scenario
    plt.figure(figsize=(12, 6))
    colors_collision = ['#e67e22' if i == baseline_idx else '#e74c3c' for i in range(len(labels))]
    plt.bar(range(len(labels)), collision_rates, color=colors_collision, alpha=0.7, edgecolor='black')
    plt.axhline(y=collision_rates[baseline_idx], color='blue', linestyle='--', linewidth=2, label='Baseline')
    plt.xlabel('Stress Test Scenario', fontsize=12, fontweight='bold')
    plt.ylabel('Collision Rate (%)', fontsize=12, fontweight='bold')
    plt.title('Collision Rate by Scenario (Stress Test)', fontsize=14, fontweight='bold')
    plt.xticks(range(len(labels)), labels, rotation=45, ha='right')
    plt.grid(True, alpha=0.3, axis='y')
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / 'collision_rate_by_scenario.png', dpi=300, bbox_inches='tight')
    plt.close()

    # Plot 3: Combined
    fig, ax1 = plt.subplots(figsize=(14, 6))
    x = range(len(labels))
    width = 0.35
    ax1.bar([i - width/2 for i in x], success_rates, width, label='Success Rate', color='#2ecc71', alpha=0.7, edgecolor='black')
    ax1.set_xlabel('Stress Test Scenario', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Success Rate (%)', fontsize=12, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=45, ha='right')
    ax1.grid(True, alpha=0.3, axis='y')

    ax2 = ax1.twinx()
    ax2.bar([i + width/2 for i in x], collision_rates, width, label='Collision Rate', color='#e74c3c', alpha=0.7, edgecolor='black')
    ax2.set_ylabel('Collision Rate (%)', fontsize=12, fontweight='bold')

    plt.title('Success vs Collision Trade-off (Stress Test)', fontsize=14, fontweight='bold')
    fig.legend(loc='upper center', bbox_to_anchor=(0.5, -0.05), ncol=2)
    plt.tight_layout()
    plt.savefig(output_dir / 'success_collision_combined.png', dpi=300, bbox_inches='tight')
    plt.close()

    # Plot 4: Performance Degradation
    plt.figure(figsize=(12, 6))
    colors = ['red' if d < 0 else 'green' for d in degradation]
    plt.bar(range(len(labels)), degradation, color=colors, alpha=0.7, edgecolor='black')
    plt.axhline(y=0, color='black', linestyle='-', linewidth=1)
    plt.xlabel('Stress Test Scenario', fontsize=12, fontweight='bold')
    plt.ylabel('Performance Change vs Baseline (%)', fontsize=12, fontweight='bold')
    plt.title('Performance Degradation Analysis', fontsize=14, fontweight='bold')
    plt.xticks(range(len(labels)), labels, rotation=45, ha='right')
    plt.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(output_dir / 'performance_degradation.png', dpi=300, bbox_inches='tight')
    plt.close()


def _plot_generic(labels, success_rates, collision_rates, degradation, baseline_idx, output_dir):
    """Generate generic plots for unknown test suite types."""
    # Use bar plots for generic/categorical data
    _plot_stress_test(labels, success_rates, collision_rates, degradation, baseline_idx, output_dir)


def main(
    student_checkpoint: str = typer.Argument(..., help="Path to student policy checkpoint"),
    locomotion_checkpoint: str = typer.Option(
        "example_data/locomotion/Go1JoystickFlatTerrain_20251013_204628/training/checkpoints/000100270080",
        "--locomotion-checkpoint", "-l",
        help="Path to locomotion policy checkpoint"
    ),
    test_suite: str = typer.Option("density_sweep", "--test-suite", "-t", help="Test suite name (e.g., 'density_sweep')"),
    num_episodes: int = typer.Option(100, "--num-episodes", "-n", help="Episodes per configuration"),
    max_steps: int = typer.Option(10000, "--max-steps", help="Max steps per episode"),
    seed: int = typer.Option(311, "--seed", "-s", help="Random seed"),
    batch_size: int = typer.Option(32, "--batch-size", "-b", help="Batch size for parallel evaluation (1 for sequential, default: 32 for 10-100x speedup)"),
    output_dir: str = typer.Option(None, "--output", "-o", help="Output directory (default: auto-generated)"),
    scale_outputs: bool = typer.Option(True, "--scale-outputs/--no-scale-outputs", help="Enable output scaling (velocity mode only)"),
    # Trajectory prediction mode options
    trajectory_mode: bool = typer.Option(
        False,
        "--trajectory-mode/--velocity-mode",
        help="Use trajectory prediction + pure pursuit (default: velocity mode)"
    ),
    horizon: int = typer.Option(
        10,
        "--horizon",
        "-H",
        help="Trajectory horizon (number of waypoints). Only used in trajectory mode."
    ),
    trajectory_scale: float = typer.Option(
        5.0,
        "--trajectory-scale",
        help="Max waypoint distance scaling (meters). Only used in trajectory mode."
    ),
    lookahead_index: int = typer.Option(
        1,
        "--lookahead-index",
        help="Which waypoint to track with pure pursuit (0=first, 1=second, etc.). Only used in trajectory mode."
    ),
    pp_max_speed: float = typer.Option(
        0.75,
        "--pp-max-speed",
        help="Pure pursuit max speed (m/s). Should match data collection parameters. Only used in trajectory mode."
    ),
    pp_max_yaw_rate: float = typer.Option(
        0.75,
        "--pp-max-yaw-rate",
        help="Pure pursuit max yaw rate (rad/s). Should match data collection parameters. Only used in trajectory mode."
    ),
    # Goal spawn distance distribution options
    spawn_distance_bias: float = typer.Option(
        0.0,
        "--spawn-distance-bias",
        help="Distance bias for goal spawning (0.0=natural geometric distribution, 2.0=flatter/more uniform, 3.0=strongly favors long distances)"
    ),
):
    """Evaluate student policy generalization across multiple configurations."""
    print("="*70)
    print("Forest Navigation: Generalization Testing")
    print("="*70)

    # Load test suite configuration
    config_dir = Path(__file__).parent / "configs"
    test_suite_path = config_dir / f"{test_suite}.json"

    if not test_suite_path.exists():
        print(f"\n❌ Error: Test suite not found: {test_suite_path}")
        print(f"   Available: {[f.stem for f in config_dir.glob('*.json')]}")
        return

    with open(test_suite_path) as f:
        test_config = json.load(f)

    print(f"\nTest Suite: {test_config['name']}")
    print(f"Description: {test_config.get('description', 'N/A')}")
    print(f"Variations: {len(test_config['variations'])}")
    print(f"Episodes per variation: {num_episodes}")
    print(f"Total episodes: {len(test_config['variations']) * num_episodes}")
    print(f"Evaluation mode: {'Parallel' if batch_size > 1 else 'Sequential'} (batch_size={batch_size})")
    print(f"Prediction mode: {'🎯 TRAJECTORY PREDICTION' if trajectory_mode else 'VELOCITY PREDICTION'}")
    if trajectory_mode:
        print(f"  Trajectory horizon: {horizon} waypoints")
        print(f"  Trajectory scale: ±{trajectory_scale}m")
        print(f"  Pure pursuit lookahead: waypoint[{lookahead_index}]")
        print(f"  Pure pursuit max speed: {pp_max_speed} m/s")
        print(f"  Pure pursuit max yaw rate: {pp_max_yaw_rate} rad/s")
    if spawn_distance_bias > 0:
        print(f"Goal spawn distribution: Distance-biased (bias={spawn_distance_bias})")
    else:
        print(f"Goal spawn distribution: Uniform (natural geometric)")

    # Load policies
    print("\n" + "="*70)
    print("Loading Policies")
    print("="*70)

    print("\nLoading locomotion policy...")
    locomotion_apply_fn, locomotion_params = load_locomotion_policy(locomotion_checkpoint)
    print("✓ Locomotion policy loaded")

    print("\nLoading student policy...")
    if trajectory_mode:
        student_network, student_params, student_metadata = load_trajectory_policy(
            student_checkpoint,
            trajectory_horizon=horizon,
            trajectory_scale=trajectory_scale
        )
    else:
        student_network, student_params, student_metadata = load_student_policy(
            student_checkpoint,
            scale_outputs=scale_outputs
        )
    print("✓ Student policy loaded")

    # Run evaluations
    print("\n" + "="*70)
    print("Running Evaluations")
    print("="*70)

    all_results = []

    for variation in test_config['variations']:
        config_override = {k: v for k, v in variation.items() if k not in ['name', 'label']}

        result = evaluate_configuration(
            config_name=variation['name'],
            config_override=config_override,
            student_network=student_network,
            student_params=student_params,
            locomotion_apply_fn=locomotion_apply_fn,
            locomotion_params=locomotion_params,
            num_episodes=num_episodes,
            seed=seed,
            max_steps=max_steps,
            batch_size=batch_size,
            trajectory_mode=trajectory_mode,
            trajectory_horizon=horizon,
            lookahead_index=lookahead_index,
            pp_max_speed=pp_max_speed,
            pp_max_yaw_rate=pp_max_yaw_rate,
            spawn_distance_bias=spawn_distance_bias,
        )

        result['label'] = variation.get('label', variation['name'])
        all_results.append(result)

    # Save results
    if output_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        # Determine base directory based on prediction mode
        if trajectory_mode:
            base_dir = "generalization/pil/forest_trajectory"
        else:
            base_dir = "generalization/pil/forest_velocity"
        output_dir = f"{base_dir}/{test_suite}_{timestamp}"

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Generate plots automatically
    generate_plots(all_results, test_config['name'], output_path)

    # Helper function to create lightweight episode summaries (exclude large arrays)
    def create_lightweight_summary(results_list):
        """Remove large trajectory/command arrays to keep JSON file small."""
        lightweight = []
        for result in results_list:
            # Copy config-level info
            lightweight_result = {
                'config_name': result['config_name'],
                'config_override': result['config_override'],
                'num_episodes': result['num_episodes'],
                'success_rate': result['success_rate'],
                'collision_rate': result['collision_rate'],
                'fall_rate': result['fall_rate'],
                'avg_steps_to_goal': result['avg_steps_to_goal'],
                'avg_path_efficiency': result['avg_path_efficiency'],
                'avg_min_clearance': result['avg_min_clearance'],
                'failure_reasons': result['failure_reasons'],
                # Create lightweight episode summaries (exclude trajectory, commands, obstacles)
                'episode_results': [
                    {
                        'success': ep['success'],
                        'steps': ep['steps'],
                        'collided': ep['collided'],
                        'fell': ep['fell'],
                        'timeout': ep['timeout'],
                        'got_stuck': ep['got_stuck'],
                        'failure_reason': ep['failure_reason'],
                        'initial_distance': ep['initial_distance'],
                        'final_distance': ep['final_distance'],
                        'path_efficiency': ep['path_efficiency'],
                        'min_clearance': ep['min_clearance'],
                        # Exclude: trajectory, commands, goal_pos, spawn_pos, obstacle_positions
                    }
                    for ep in result['episode_results']
                ]
            }
            lightweight.append(lightweight_result)
        return lightweight

    # Convert JAX arrays to lists for JSON serialization
    def convert_to_serializable(obj):
        """Recursively convert JAX arrays and numpy arrays to lists."""
        import jax.numpy as jnp

        if isinstance(obj, dict):
            return {k: convert_to_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_to_serializable(item) for item in obj]
        elif isinstance(obj, (jax.Array, np.ndarray)):
            # Explicitly handle JAX and numpy arrays
            return np.asarray(obj).tolist()
        elif hasattr(obj, '__array__'):
            # Fallback for array-like objects
            return np.asarray(obj).tolist()
        elif isinstance(obj, (np.integer, np.floating)):
            # Handle numpy scalar types
            return obj.item()
        else:
            return obj

    # Create lightweight summary (remove large arrays)
    lightweight_results = create_lightweight_summary(all_results)

    # Convert results to JSON-serializable format
    serializable_results = convert_to_serializable(lightweight_results)

    results_file = output_path / "results.json"

    # Build metadata dictionary
    metadata = {
        'test_suite': test_config['name'],
        'test_suite_file': test_suite,
        'student_checkpoint': student_checkpoint,
        'locomotion_checkpoint': locomotion_checkpoint,
        'num_episodes_per_config': num_episodes,
        'max_steps': max_steps,
        'seed': seed,
        'batch_size': batch_size,
        'evaluation_mode': 'parallel' if batch_size > 1 else 'sequential',
        'prediction_mode': 'trajectory' if trajectory_mode else 'velocity',
        'spawn_distance_bias': spawn_distance_bias,
        'timestamp': datetime.now().isoformat(),
        'results': serializable_results,
    }

    # Add trajectory-specific parameters if in trajectory mode
    if trajectory_mode:
        metadata['trajectory_config'] = {
            'horizon': horizon,
            'trajectory_scale': trajectory_scale,
            'lookahead_index': lookahead_index,
            'pp_max_speed': pp_max_speed,
            'pp_max_yaw_rate': pp_max_yaw_rate,
        }

    with open(results_file, 'w') as f:
        json.dump(metadata, f, indent=2)

    # Print summary
    print("\n" + "="*70)
    print("Summary")
    print("="*70)

    print(f"\n{'Configuration':<30} {'Success Rate':<15} {'Collision Rate':<15} {'Avg Steps':<12}")
    print("-" * 70)

    for result in all_results:
        print(f"{result['label']:<30} {result['success_rate']:>6.1f}%{'':<8} {result['collision_rate']:>6.1f}%{'':<8} {result['avg_steps_to_goal']:>8.0f}")

    print("\n" + "="*70)
    print(f"✓ Results saved to: {results_file}")
    print("="*70)


if __name__ == "__main__":
    typer.run(main)
