"""
Forest Navigation: Student Policy Evaluation

Evaluates the trained student policy in the forest navigation environment.
Measures success rate, collision rate, and path efficiency with obstacles.
"""

import jax
import jax.numpy as jnp
import sys
import os
from pathlib import Path
import json
from datetime import datetime
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, Polygon
import seaborn as sns
import typer

# Add project root to path - go up 4 levels: evaluate_forest/ -> imitation/ -> navigation/ -> src/
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))

from navigation.envs.go1_navigation_forest_env_v5 import Go1NavigationForestEnvV5, default_config
from navigation.envs.hierarchical_navigation_wrapper import HierarchicalNavigationWrapper
from navigation.networks.student_policy_network import (
    StudentPolicyNetwork,
    TrajectoryPolicyNetwork,
    LIDARAttentionTrajectoryNetwork,
)
from navigation.networks.locomotion_policy_network import LocomotionPolicyNetwork
from navigation.imitation.forest.trajectory_to_velocity_wrapper import (
    trajectory_to_velocity,
    extract_robot_state_from_env
)
from navigation.imitation.bc_trainer.observation_utils import (
    parse_obs_mask, apply_obs_mask, get_mask_description
)
from orbax import checkpoint as ocp

EPSILON = 1e-6

def load_locomotion_policy(checkpoint_path):
    """Load frozen locomotion policy."""
    from pathlib import Path
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_absolute():
        checkpoint_path = checkpoint_path.absolute()

    print(f"\nLoading locomotion policy from: {checkpoint_path}")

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

    print(f"✓ Locomotion policy loaded (layers: {layer_sizes})")
    return apply_fn, (normalizer_params, policy_params)


def load_student_policy(checkpoint_path, scale_outputs=True):
    """
    Load trained student policy from behavioral cloning checkpoint.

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

    print(f"\nLoading student policy from: {checkpoint_path}")

    checkpointer = ocp.PyTreeCheckpointer()
    checkpoint_data = checkpointer.restore(str(checkpoint_path))

    # Extract components (saved by bc_trainer.py)
    params = checkpoint_data['params']

    # Infer architecture from parameter shapes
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

    # Recreate network with inferred architecture
    network = StudentPolicyNetwork(
        hidden_layer_sizes=tuple(hidden_sizes),
        action_size=3,
        scale_outputs=scale_outputs
    )

    print(f"✓ Student policy loaded (layers: {hidden_sizes}, params: {num_params:,})")
    if 'best_val_loss' in checkpoint_data:
        print(f"  Best validation loss: {float(checkpoint_data['best_val_loss']):.6f}")
    if scale_outputs:
        print(f"  ⚡ Output scaling enabled: vx→[0,1.5], vy→[-0.6,0.6], vyaw→[-1.2,1.2]")

    return network, params, metadata


def load_trajectory_policy(checkpoint_path, trajectory_horizon=10, trajectory_scale=5.0):
    """
    Load trained trajectory prediction policy from behavioral cloning checkpoint.

    Automatically detects architecture type (MLP or LIDAR Attention) from checkpoint metadata.

    Args:
        checkpoint_path: Path to trajectory student checkpoint
        trajectory_horizon: Number of waypoints predicted
        trajectory_scale: Max waypoint distance scaling

    Returns:
        network: Trajectory policy network (TrajectoryPolicyNetwork or LIDARAttentionTrajectoryNetwork)
        params: Trajectory policy parameters
        metadata: Training metadata including 'architecture_type'
    """
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_absolute():
        checkpoint_path = checkpoint_path.absolute()

    print(f"\nLoading trajectory prediction policy from: {checkpoint_path}")

    # Try to read architecture info from best_info.json
    best_info_path = checkpoint_path / "best_info.json"
    architecture_type = "mlp"  # Default
    checkpoint_info = {}

    if best_info_path.exists():
        try:
            with open(best_info_path, 'r') as f:
                checkpoint_info = json.load(f)
            architecture_type = checkpoint_info.get('architecture_type', 'mlp')
            # Use trajectory_scale from checkpoint if available
            if 'trajectory_scale' in checkpoint_info:
                trajectory_scale = checkpoint_info['trajectory_scale']
            print(f"  Architecture type from metadata: {architecture_type}")
        except Exception as e:
            print(f"  Warning: Could not read best_info.json: {e}")

    checkpointer = ocp.PyTreeCheckpointer()
    checkpoint_data = checkpointer.restore(str(checkpoint_path))

    # Extract components
    params = checkpoint_data['params']

    # Count total parameters
    num_params = sum(p.size for p in jax.tree_util.tree_leaves(params))

    if architecture_type == "lidar_attention":
        # LIDAR Attention architecture
        # Get architecture parameters from checkpoint info or use defaults
        lidar_hidden_size = checkpoint_info.get('lidar_hidden_size', 64)
        num_attention_heads = checkpoint_info.get('num_attention_heads', 4)
        goal_hidden_sizes = tuple(checkpoint_info.get('goal_hidden_sizes', [64, 64]))
        fusion_hidden_sizes = tuple(checkpoint_info.get('fusion_hidden_sizes', [256, 128]))

        # Infer trajectory horizon from output layer
        output_dim = params['params']['trajectory_out']['kernel'].shape[1]
        inferred_horizon = output_dim // 2

        if inferred_horizon != trajectory_horizon:
            print(f"⚠️  Warning: Specified horizon ({trajectory_horizon}) doesn't match checkpoint ({inferred_horizon})")
            print(f"   Using checkpoint horizon: {inferred_horizon}")
            trajectory_horizon = inferred_horizon

        # Infer goal_dim from the goal branch first layer (Dense_0) input size
        if 'Dense_0' in params['params']:
            goal_dim = params['params']['Dense_0']['kernel'].shape[0]
        else:
            goal_dim = 5  # V2 default
        num_lidar_beams = 64

        # Rebuild the action-history branch with the same width it trained with
        # (best_info records it for k>0; absent on pre-fix checkpoints -> 0 = no history).
        action_history_dim = int(checkpoint_info.get('action_history_dim', 0))
        if action_history_dim > 0:
            print(f"  Action history: {action_history_dim}D (K={action_history_dim // 3})")

        # Create LIDAR Attention network
        network = LIDARAttentionTrajectoryNetwork(
            goal_dim=goal_dim,
            num_lidar_beams=num_lidar_beams,
            goal_hidden_sizes=goal_hidden_sizes,
            lidar_hidden_size=lidar_hidden_size,
            num_attention_heads=num_attention_heads,
            fusion_hidden_sizes=fusion_hidden_sizes,
            trajectory_horizon=trajectory_horizon,
            trajectory_scale=trajectory_scale,
            action_history_dim=action_history_dim,
        )

        # Create metadata
        metadata = {
            'architecture_type': 'lidar_attention',
            'lidar_hidden_size': lidar_hidden_size,
            'num_attention_heads': num_attention_heads,
            'goal_hidden_sizes': goal_hidden_sizes,
            'fusion_hidden_sizes': fusion_hidden_sizes,
            'trajectory_horizon': trajectory_horizon,
            'output_dimension': output_dim,
            'trajectory_scale': trajectory_scale,
            'num_parameters': num_params,
            'final_loss': float(checkpoint_data.get('best_val_loss', 0.0))
        }

        print(f"✓ LIDAR Attention trajectory policy loaded")
        print(f"  Goal branch: {goal_hidden_sizes}")
        print(f"  LIDAR branch: {lidar_hidden_size}D with {num_attention_heads}-head attention")
        print(f"  Fusion layers: {fusion_hidden_sizes}")

    else:
        # Standard MLP architecture
        # Infer architecture from parameter shapes
        dense_layers = sorted([k for k in params['params'].keys() if k.startswith('Dense_')])

        hidden_sizes = []
        for layer_name in dense_layers[:-1]:  # All except output layer
            kernel_shape = params['params'][layer_name]['kernel'].shape
            hidden_sizes.append(kernel_shape[1])

        # Output dimension should be 2 * horizon
        output_layer = dense_layers[-1]
        output_dim = params['params'][output_layer]['kernel'].shape[1]
        inferred_horizon = output_dim // 2

        if inferred_horizon != trajectory_horizon:
            print(f"⚠️  Warning: Specified horizon ({trajectory_horizon}) doesn't match checkpoint ({inferred_horizon})")
            print(f"   Using checkpoint horizon: {inferred_horizon}")
            trajectory_horizon = inferred_horizon

        # Create metadata
        metadata = {
            'architecture_type': 'mlp',
            'hidden_sizes': hidden_sizes,
            'trajectory_horizon': trajectory_horizon,
            'output_dimension': output_dim,
            'trajectory_scale': trajectory_scale,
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

        print(f"✓ Trajectory policy loaded (MLP)")
        print(f"  Hidden layers: {hidden_sizes}")

    print(f"  Trajectory horizon: {trajectory_horizon} waypoints")
    print(f"  Trajectory scale: ±{trajectory_scale}m")
    print(f"  Output dimension: {output_dim} (2D coords × {trajectory_horizon})")
    print(f"  Total parameters: {num_params:,}")
    if 'best_val_loss' in checkpoint_data:
        print(f"  Best validation loss: {float(checkpoint_data['best_val_loss']):.6f}")

    return network, params, metadata


def run_episode(student_inference_fn, env, reset_fn, step_fn, rng, max_steps=10000, trajectory_mode=False):
    """Run single evaluation episode."""
    # Reset environment
    rng, reset_key = jax.random.split(rng)
    state = reset_fn(reset_key)

    # Extract goal for metrics
    goal_pos = state.info['goal_position']
    spawn_pos = state.info['spawn_position']
    # Convert JAX arrays to numpy for visualization (JAX arrays can cause matplotlib to hang)
    obstacle_positions = np.array(state.info['obstacle_positions'])  # For visualization
    obstacle_shapes_jax = state.info.get('obstacle_shapes', None)
    obstacle_shapes = np.array(obstacle_shapes_jax) if obstacle_shapes_jax is not None else None
    initial_distance = jnp.linalg.norm(goal_pos - spawn_pos)
    initial_position = state.data.qpos[:2]

    # Episode storage for trajectories and commands
    episode_trajectory = [initial_position]
    episode_commands = []

    # Track distance to goal over time for stuck detection
    distances_to_goal = [initial_distance]

    # Run episode
    done = False
    steps = 0
    collided = False
    timeout = False
    fell = False

    while not done and steps < max_steps:
        # Get observation
        obs = state.obs['state']

        # Student policy computes action (JIT-compiled)
        if trajectory_mode:
            # In trajectory mode, inference_fn expects (obs, robot_state)
            # Robot state is extracted within the inference function
            action = student_inference_fn(obs, state)
        else:
            # In velocity mode, inference_fn only needs obs
            action = student_inference_fn(obs)

        # Step environment
        state = step_fn(state, action)
        done = state.done
        steps += 1

        # Track trajectory and commands
        episode_trajectory.append(state.data.qpos[:2])
        episode_commands.append(action)

        # Track distance to goal
        current_distance = jnp.linalg.norm(goal_pos - state.data.qpos[:2])
        distances_to_goal.append(current_distance)

        # Check for collision (forest-specific)
        # Collision metric is NEGATIVE when collision occurs (it's a penalty!)
        if 'reward/collision' in state.metrics and state.metrics['reward/collision'] < -0.5:
            collided = True

        # Check if robot fell (upvector z-component < 0)
        # xmat is (nbody, 3, 3) rotation matrix
        # Column 2 is the up vector, element [2,2] is the z-component
        upvector_z = float(state.data.xmat[0, 2, 2])  # z-component of up vector for torso
        if upvector_z < 0.0:
            fell = True

    # Check if we timed out
    if steps >= max_steps:
        timeout = True

    # Check success using environment's metric (more reliable than distance check)
    goal_reached = state.metrics.get('reward/goal_reached', 0.0) > 0.5

    # Also get final distance for reporting
    final_robot_pos = state.data.qpos[:2]
    final_distance = jnp.linalg.norm(goal_pos - final_robot_pos)

    # Capture final state for debugging early termination
    final_upvector_z = float(state.data.xmat[0, 2, 2])
    final_collision_metric = float(state.metrics.get('reward/collision', 0.0))

    # Analyze failure reason for unsuccessful episodes
    failure_reason = None
    got_stuck = False

    if not goal_reached:
        if fell:
            failure_reason = "robot_fell"
        elif collided:
            failure_reason = "collision"
        elif timeout:
            # Check if robot made progress or got stuck
            # Compare distance in last 20% of episode vs beginning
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
            # Episode ended early without reaching goal (shouldn't happen normally)
            failure_reason = "early_termination"

    # Convert to arrays
    trajectory_array = jnp.stack(episode_trajectory)
    commands_array = jnp.stack(episode_commands) if episode_commands else jnp.zeros((0, 3))

    return {
        'success': float(goal_reached),
        'steps': steps,
        'collided': float(collided),
        'fell': float(fell),
        'timeout': float(timeout),
        'got_stuck': float(got_stuck),
        'failure_reason': failure_reason,
        'initial_distance': float(initial_distance),
        'final_distance': float(final_distance),
        'trajectory': trajectory_array,
        'commands': commands_array,
        'goal_pos': goal_pos,
        'spawn_pos': spawn_pos,  # For individual episode visualization
        'obstacle_positions': obstacle_positions,  # For single-episode visualization
        'obstacle_shapes': obstacle_shapes,  # Shape info (N, 6): [type, orientation, param1, param2, ...]
        # Debug info
        'final_upvector_z': final_upvector_z,
        'final_collision_metric': final_collision_metric,
    }


def plot_trajectory_heatmap(trajectories, goal_positions, successes, collisions, room_size, save_path,
                            obstacle_positions=None, num_episodes=None, obstacle_positions_radius=0.3):
    """
    Create 2D heatmap of robot trajectories in forest.

    Args:
        obstacle_positions: Array of obstacle positions (only used when num_episodes == 1)
        num_episodes: Number of episodes (obstacles plotted only if == 1)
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

    # All trajectories heatmap
    if len(all_positions) > 0:
        ax1.hexbin(all_positions[:, 0], all_positions[:, 1],
                  gridsize=40, cmap='YlOrRd', mincnt=1)
        ax1.set_title('All Trajectories Heatmap (Forest Navigation)', fontsize=14, fontweight='bold')
        ax1.set_xlabel('X Position (m)')
        ax1.set_ylabel('Y Position (m)')
        room_xdim, room_ydim = room_size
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
        # Get obstacle radius from config (passed via outer scope)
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


def plot_success_by_distance(initial_distances, successes, save_path):
    """Plot success rate by initial distance bins."""
    fig, ax = plt.subplots(figsize=(10, 6))

    # Create distance bins
    max_dist = float(np.max(initial_distances))
    num_bins = int(np.ceil(max_dist / 5))  # 5m bins for forest
    bins = [(i*5, (i+1)*5) for i in range(num_bins)]

    bin_labels = []
    success_rates = []
    totals = []

    for min_dist, max_dist in bins:
        mask = (initial_distances >= min_dist) & (initial_distances < max_dist)
        bin_successes = successes[mask]

        if len(bin_successes) > 0:
            success_rate = float(np.mean(bin_successes) * 100)
            count = int(np.sum(mask))
        else:
            success_rate = 0.0
            count = 0

        bin_labels.append(f'{min_dist:.0f}-{max_dist:.0f}m')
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
    ax.set_title('Student Policy Success Rate by Initial Distance (Forest)',
                fontsize=14, fontweight='bold')
    ax.set_ylim(0, 110)
    ax.grid(True, axis='y', alpha=0.3)
    ax.axhline(y=100, color='green', linestyle='--', alpha=0.5, label='Perfect')
    ax.legend(loc='upper right')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_time_distribution(steps_to_goal, successes, max_steps, save_path):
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


def plot_command_distributions(commands, save_path):
    """Plot distribution of velocity commands."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    labels = ['Forward Velocity (vx)', 'Lateral Velocity (vy)', 'Angular Velocity (vyaw)']
    colors = ['blue', 'green', 'red']

    for i, (ax, label, color) in enumerate(zip(axes, labels, colors)):
        # Flatten commands for this dimension
        dim_commands = commands[:, :, i].flatten()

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

    plt.suptitle('Student Policy Velocity Command Distributions (Forest)',
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_collision_analysis(collisions, successes, save_path):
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
        f'{successful_with_collision}/{num_successful}',
        f'{failed_with_collision}/{num_failed}'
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


def plot_individual_episode(trajectory, goal_pos, obstacle_positions, spawn_pos,
                            success, collided, episode_num, steps, initial_distance,
                            final_distance, room_size, save_path, obstacle_radius,
                            obstacle_shapes=None):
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


def main(
    num_episodes: int = typer.Option(100, "--num-episodes", "-n", help="Number of evaluation episodes"),
    student_checkpoint: str = typer.Option(
        "data/navigation/imitation/training/forest/bc_training_20251102_060158/checkpoints/best",
        "--student-checkpoint", "-s",
        help="Path to student policy checkpoint"
    ),
    locomotion_checkpoint: str = typer.Option(
        "example_data/locomotion/Go1JoystickFlatTerrain_20251013_204628/training/checkpoints/000100270080",
        "--locomotion-checkpoint", "-l",
        help="Path to locomotion policy checkpoint"
    ),
    max_steps: int = typer.Option(10000, "--max-steps", help="Maximum steps per episode"),
    scale_outputs: bool = typer.Option(True, "--scale-outputs/--no-scale-outputs", help="Enable action scaling"),
    obstacle_intensity: float = typer.Option(
        1/25,
        "--obstacle-intensity", "-i",
        help="Obstacle density (trees per square meter). Default: 0.04 (1/25). Range: 0.01-0.15"
    ),
    obstacle_radius: float = typer.Option(
        0.3,
        "--obstacle-radius",
        help="Obstacle radius in meters (default: 0.3m, training config)"
    ),
    obstacle_shape: str = typer.Option(
        "circle",
        "--obstacle-shape",
        help="Obstacle shape: 'circle', 'rectangle', 'ellipse', or 'mixed' (default: circle, training config)"
    ),
    max_obstacles: int = typer.Option(
        600,
        "--max-obstacles",
        help="Maximum number of obstacles (default: 600, sufficient for 60x60m rooms with 0.04 density)"
    ),
    room_xdim: int = typer.Option(
        30,
        "--room-xdim",
        help="Room width in meters (default: 30m, training config)"
    ),
    room_ydim: int = typer.Option(
        60,
        "--room-ydim",
        help="Room height in meters (default: 60m, training config)"
    ),
    seed: int = typer.Option(
        311,
        "--seed",
        help="Random seed for evaluation episodes. Default: 311 (different from training seed 42)"
    ),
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
    # Observation scaling for generalization (trajectory mode only)
    train_room_xdim: int = typer.Option(
        30,
        "--train-room-xdim",
        help="Room width used during training (meters). Used for observation scaling in trajectory mode."
    ),
    train_room_ydim: int = typer.Option(
        30,
        "--train-room-ydim",
        help="Room height used during training (meters). Used for observation scaling in trajectory mode."
    ),
    rescale_obs: bool = typer.Option(
        False,
        "--rescale-obs/--no-rescale-obs",
        help="Rescale observations to match training distribution (default: off). Only used in trajectory mode."
    ),
    # Observation masking for ablation studies
    obs_mask: str = typer.Option(
        None,
        "--obs-mask",
        help="Observation mask: '67d', '66d', or explicit indices. If not specified, auto-detects from checkpoint."
    ),
    # Parallelization options
    parallel: bool = typer.Option(
        True,  # Changed default to True for 10-100x speedup
        "--parallel/--sequential",
        help="Use parallel evaluation (10-100x faster, DEFAULT) or sequential. Parallel mode runs multiple episodes simultaneously. Note: parallel and sequential may produce slightly different results due to JAX vmap RNG handling."
    ),
    batch_size_parallel: int = typer.Option(
        32,
        "--batch-size",
        "-B",
        help="Batch size for parallel evaluation (default: 32). Only used with --parallel. Higher values = faster but more GPU memory."
    ),
    # Goal spawn distance distribution options
    spawn_distance_bias: float = typer.Option(
        0.0,
        "--spawn-distance-bias",
        help="Distance bias for goal spawning (0.0=natural geometric distribution, 2.0=flatter/more uniform, 3.0=strongly favors long distances)"
    ),
    # Output directory option
    output_dir: str = typer.Option(
        None,
        "--output-dir",
        help="Custom output directory for evaluation results. If not specified, uses default path."
    ),
    # Room-normalized env mode (for offline-rl-round1 checkpoints).
    # Pre-existing references to `room_norm` and `default_config_room_norm()` exist below at
    # the config-build site (~L1175) and the FIX3-B guard (~L1196) but were never wired
    # to a CLI param, causing an unconditional NameError at eval start. Defaulting False
    # preserves the no-room-norm path (the only one with a working helper).
    room_norm: bool = typer.Option(
        False,
        "--room-norm/--no-room-norm",
        help="Use room-normalized env config (offline-rl-round1 ckpts). Helper default_config_room_norm() is not yet imported/defined; do not pass --room-norm until it is."
    ),
):
    """Evaluate trained student policy in forest navigation environment."""
    print("="*70)
    print("Forest Navigation: Student Policy Evaluation")
    print("="*70)

    print(f"\nConfiguration:")
    print(f"  Student checkpoint: {student_checkpoint}")
    print(f"  Locomotion checkpoint: {locomotion_checkpoint}")
    print(f"  Episodes: {num_episodes}")
    print(f"  Max steps: {max_steps}")
    print(f"  Room size: {room_xdim}m × {room_ydim}m")
    print(f"  Seed: {seed}")
    print(f"  Mode: {'🎯 TRAJECTORY PREDICTION' if trajectory_mode else 'VELOCITY PREDICTION'}")
    if trajectory_mode:
        print(f"    Trajectory horizon: {horizon} waypoints")
        print(f"    Trajectory scale: ±{trajectory_scale}m")
        print(f"    Pure pursuit lookahead: waypoint[{lookahead_index}]")
        print(f"    Pure pursuit max speed: {pp_max_speed} m/s")
        print(f"    Pure pursuit max yaw rate: {pp_max_yaw_rate} rad/s")
    elif scale_outputs:
        print(f"  ⚡ Action scaling: ENABLED")
    print()

    # Load policies
    print("Loading policies...")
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
    locomotion_apply_fn, locomotion_params = load_locomotion_policy(locomotion_checkpoint)

    # Handle observation mask: CLI > checkpoint metadata > None
    final_obs_mask = None
    obs_mask_source = None

    if obs_mask is not None:
        # Explicit CLI argument
        final_obs_mask = parse_obs_mask(obs_mask, obs_dim=75)  # FIX3-A: V5 native width (default 70 crashes on idx>=70)
        obs_mask_source = "CLI argument"
    else:
        # Try to auto-detect from checkpoint best_info.json
        checkpoint_path = Path(student_checkpoint)
        best_info_path = checkpoint_path / "best_info.json"
        if best_info_path.exists():
            try:
                with open(best_info_path, 'r') as f:
                    best_info = json.load(f)
                if best_info.get('obs_mask') is not None:
                    final_obs_mask = best_info['obs_mask']
                    obs_mask_source = f"checkpoint ({best_info.get('obs_mask_str', 'auto')})"
            except Exception as e:
                print(f"  Warning: Could not read obs_mask from checkpoint: {e}")

    if final_obs_mask is not None:
        print(f"\n🎭 Observation mask: {get_mask_description(final_obs_mask)}")
        print(f"    Source: {obs_mask_source}")
        obs_mask_indices = jnp.array(final_obs_mask)
    else:
        obs_mask_indices = None

    # Compute observation scaling factors (only used if rescale_obs is True)
    import math
    train_diagonal = math.sqrt(train_room_xdim**2 + train_room_ydim**2)
    eval_diagonal = math.sqrt(room_xdim**2 + room_ydim**2)

    if rescale_obs and trajectory_mode:
        obs_scale_distance = eval_diagonal / train_diagonal  # Scale normalized_distance
        obs_scale_x = room_xdim / train_room_xdim  # Scale normalized_robot_x
        obs_scale_y = room_ydim / train_room_ydim  # Scale normalized_robot_y

        print(f"\n⚠️  OBSERVATION RESCALING ENABLED:")
        print(f"    Training room: {train_room_xdim}m × {train_room_ydim}m (diagonal: {train_diagonal:.1f}m)")
        print(f"    Eval room: {room_xdim}m × {room_ydim}m (diagonal: {eval_diagonal:.1f}m)")
        print(f"    Scale factors: distance={obs_scale_distance:.2f}x, pos_x={obs_scale_x:.2f}x, pos_y={obs_scale_y:.2f}x")
        print(f"    WARNING: Position values may go outside training range [-0.5, 0.5]!")
    else:
        obs_scale_distance = 1.0
        obs_scale_x = 1.0
        obs_scale_y = 1.0

        if trajectory_mode and abs(eval_diagonal / train_diagonal - 1.0) > 0.01:
            print(f"\nℹ️  Using environment's natural normalization (no rescaling):")
            print(f"    Training room: {train_room_xdim}m × {train_room_ydim}m")
            print(f"    Eval room: {room_xdim}m × {room_ydim}m")
            print(f"    Position observations: always in [-0.5, 0.5] (environment normalized)")
            print(f"    Distance observations: normalized by eval room diagonal")

    # Create JIT-compiled student inference function (critical for performance!)
    if trajectory_mode:
        # Trajectory mode: obs + robot state -> trajectory -> velocity
        @jax.jit
        def student_inference_fn(obs, env_state):
            """Trajectory policy: obs -> trajectory -> pure pursuit -> velocity."""
            # Scale observations if rescale_obs is enabled
            # Observation format: [goal_dir_x, goal_dir_y, norm_distance, norm_robot_x, norm_robot_y, heading, ...lidar]
            obs_scaled = obs.at[2].multiply(obs_scale_distance)  # normalized_distance
            obs_scaled = obs_scaled.at[3].multiply(obs_scale_x)  # normalized_robot_x
            obs_scaled = obs_scaled.at[4].multiply(obs_scale_y)  # normalized_robot_y

            # Apply observation mask if specified
            if obs_mask_indices is not None:
                obs_scaled = obs_scaled[obs_mask_indices]

            # Predict trajectory using (possibly scaled and masked) observations
            trajectory = student_network.apply(student_params, obs_scaled)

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
        def student_inference_fn(obs):
            """Student policy: raw obs -> action."""
            # Apply observation mask if specified
            if obs_mask_indices is not None:
                obs = obs[obs_mask_indices]
            return student_network.apply(student_params, obs)

    # Create forest environment
    print("\nCreating forest environment...")
    if room_norm:
        # Use room-norm environment for offline-rl-round1 checkpoints
        config = default_config_room_norm()
    else:
        config = default_config()
    config.obstacle_config.intensity = obstacle_intensity
    config.obstacle_config.radius = obstacle_radius
    config.obstacle_config.shape = obstacle_shape
    config.obstacle_config.max_obstacles = max_obstacles
    config.room_config.room_xdim = room_xdim
    config.room_config.room_ydim = room_ydim

    # Configure spawn distance distribution
    if spawn_distance_bias > 0:
        config.spawn_config.method = "distance_biased"
        config.spawn_config.distance_bias = spawn_distance_bias
        print(f"  Using distance-biased goal spawning (bias={spawn_distance_bias})")

    # FIX3-C (durable): when the checkpoint records action_history_k, default the eval env's
    # action_history_len to that value so the env emits the matching width natively (no mask
    # required). Pre-fix checkpoints have no action_history_k -> fall back to the config default.
    if not room_norm:
        _bi_path_c = Path(student_checkpoint) / "best_info.json"
        if _bi_path_c.exists():
            try:
                _ckpt_k = json.load(open(_bi_path_c)).get("action_history_k")
            except Exception:
                _ckpt_k = None
            if _ckpt_k is not None:
                _prev_k = int(getattr(config, "action_history_len", 3))
                if int(_ckpt_k) != _prev_k:
                    config.action_history_len = int(_ckpt_k)
                    print(f"  FIX3-C: env action_history_len {_prev_k} -> {int(_ckpt_k)} (from best_info.action_history_k)")

    # FIX3-B (obs contract): fail loud if eval would feed a different obs width than the net trained on,
    # turning the silent k=1/k=3 obs-skew into a startup error (state/k1_eval_obs_skew_correction.md).
    if not room_norm:
        _bi_path = Path(student_checkpoint) / "best_info.json"
        if _bi_path.exists():
            try:
                _train_obs_dim = json.load(open(_bi_path)).get("obs_dim")
            except Exception:
                _train_obs_dim = None
            if _train_obs_dim is not None:
                _k = int(getattr(config, "action_history_len", 3))
                _env_obs_dim = 66 + 3 * _k  # env obs = 2 base + 64 LIDAR + 3*k (go1_navigation_forest_env_v5 L69)
                _fed = len(obs_mask_indices) if obs_mask_indices is not None else _env_obs_dim
                if _fed != _train_obs_dim:
                    raise ValueError(
                        f"OBS CONTRACT VIOLATION: net trained on obs_dim={_train_obs_dim} but eval would feed "
                        f"obs_dim={_fed} (env emits {_env_obs_dim} at action_history_len={_k}, "
                        f"mask={'yes' if obs_mask_indices is not None else 'no'}). Set --obs-mask or the env "
                        f"action_history_len so they match (state/k1_eval_obs_skew_correction.md)."
                    )

    base_env = Go1NavigationForestEnvV5(config=config)

    env = HierarchicalNavigationWrapper(
        env=base_env,
        locomotion_apply_fn=locomotion_apply_fn,
        locomotion_params=locomotion_params,
        locomotion_obs_size=48,
    )
    expected_obstacles = int(base_env.room_xdim * base_env.room_ydim * obstacle_intensity)
    print(f"✓ Forest environment created (room: {base_env.room_xdim}m × {base_env.room_ydim}m)")
    print(f"  Obstacle intensity: {obstacle_intensity:.4f} trees/m² (expected: ~{expected_obstacles} obstacles)")

    # JIT compile environment functions
    print("\nJIT-compiling environment functions...")
    reset_fn = jax.jit(env.reset)
    step_fn = jax.jit(env.step)
    print("✓ JIT compilation setup complete")

    # PRE-GENERATE ALL EPISODE RNG KEYS SEQUENTIALLY
    # This ensures both parallel and sequential modes use IDENTICAL scenarios
    print("\nGenerating episode random seeds...")
    rng = jax.random.PRNGKey(seed)
    episode_keys = []
    for i in range(num_episodes):
        rng, key = jax.random.split(rng)
        episode_keys.append(key)
    print(f"✓ Generated {num_episodes} deterministic episode seeds (seed={seed})")

    # DISPATCH: Parallel vs Sequential Evaluation
    if parallel:
        # ===== PARALLEL EVALUATION MODE =====
        print("\n" + "="*70)
        print("🚀 PARALLEL EVALUATION MODE")
        print("="*70)
        print(f"  Batch size: {batch_size_parallel} episodes per batch")
        print(f"  Expected speedup: 10-100x faster than sequential")
        print()

        from navigation.imitation.evaluate_forest.eval_forest_parallel import run_parallel_evaluation

        results = run_parallel_evaluation(
            student_network=student_network,
            student_params=student_params,
            trajectory_mode=trajectory_mode,
            trajectory_horizon=horizon if trajectory_mode else 10,
            env=env,
            reset_fn=reset_fn,
            step_fn=step_fn,
            episode_keys=episode_keys,
            max_steps=max_steps,
            batch_size=batch_size_parallel,
            lookahead_index=lookahead_index if trajectory_mode else 1,
            pp_max_speed=pp_max_speed if trajectory_mode else 1.0,
            pp_max_yaw_rate=pp_max_yaw_rate if trajectory_mode else 1.0,
            # Observation scaling for generalization (trajectory mode only)
            obs_scale_distance=obs_scale_distance if trajectory_mode else 1.0,
            obs_scale_x=obs_scale_x if trajectory_mode else 1.0,
            obs_scale_y=obs_scale_y if trajectory_mode else 1.0,
            # Observation masking for ablation studies
            obs_mask_indices=obs_mask_indices,
        )

        # Continue to post-processing (shared with sequential)
        # Results list is now populated, continue to line ~766 (metrics calculation)

    else:
        # ===== SEQUENTIAL EVALUATION MODE (ORIGINAL) =====
        # Run evaluation
        print("\n" + "="*70)
        print("Running evaluation...")
        print("="*70)
        print(f"⏳ First episode will take 2-5 minutes for initial JIT compilation...")
        print()

        results = []

        # Use pre-generated episode keys (ensures identical scenarios as parallel mode)
        for episode in range(num_episodes):
            result = run_episode(student_inference_fn, env, reset_fn, step_fn, episode_keys[episode], max_steps, trajectory_mode=trajectory_mode)
            results.append(result)

            # Print progress
            if episode == 0:
                print("✓ Initial JIT compilation complete! Episodes will now run quickly.")
                print()

            # Print per-episode status (especially failures)
            if not result['success']:
                reason = result['failure_reason'] or 'unknown'
                print(f"  ✗ Episode {episode + 1}: FAILED ({reason}) - "
                      f"Initial dist: {result['initial_distance']:.1f}m, "
                      f"Final dist: {result['final_distance']:.1f}m, "
                      f"Steps: {result['steps']}")
                # Debug info for early termination
                if reason == 'early_termination':
                    print(f"      Debug: final_upvector_z={result.get('final_upvector_z', 'N/A'):.3f}, "
                          f"final_collision={result.get('final_collision_metric', 'N/A'):.3f}")
            elif (episode + 1) % 10 == 0:
                current_success = np.mean([r['success'] for r in results]) * 100
                print(f"  ✓ Episode {episode + 1}/{num_episodes}: Success rate = {current_success:.1f}%")

    # Calculate metrics
    successes = jnp.array([r['success'] for r in results])
    steps = jnp.array([r['steps'] for r in results])
    collisions = jnp.array([r['collided'] for r in results])
    falls = jnp.array([r['fell'] for r in results])
    initial_distances = jnp.array([r['initial_distance'] for r in results])
    final_distances = jnp.array([r['final_distance'] for r in results])

    success_rate = float(jnp.mean(successes) * 100)
    collision_rate = float(jnp.mean(collisions) * 100)
    fall_rate = float(jnp.mean(falls) * 100)

    successful_steps = steps[successes > 0]
    avg_steps = float(jnp.mean(successful_steps)) if len(successful_steps) > 0 else 0

    # Print results
    print("\n" + "="*70)
    print("Evaluation Results")
    print("="*70)
    print(f"\nSuccess Rate: {success_rate:.1f}%")
    print(f"  Successful episodes: {int(jnp.sum(successes))}/{num_episodes}")
    print()
    print(f"Collision Rate: {collision_rate:.1f}%")
    print(f"  Episodes with collisions: {int(jnp.sum(collisions))}/{num_episodes}")
    print()
    print(f"Fall Rate: {fall_rate:.1f}%")
    print(f"  Episodes where robot fell: {int(jnp.sum(falls))}/{num_episodes}")
    print()
    print(f"Steps to Goal (successful episodes):")
    if len(successful_steps) > 0:
        print(f"  Mean: {avg_steps:.1f} steps")
        print(f"  Min: {float(jnp.min(successful_steps)):.0f} steps")
        print(f"  Max: {float(jnp.max(successful_steps)):.0f} steps")
    else:
        print(f"  No successful episodes")
    print()
    print(f"Initial Distance to Goal:")
    print(f"  Mean: {float(jnp.mean(initial_distances)):.1f}m")
    print(f"  Min: {float(jnp.min(initial_distances)):.1f}m")
    print(f"  Max: {float(jnp.max(initial_distances)):.1f}m")
    print()
    print(f"Final Distance to Goal:")
    print(f"  Mean: {float(jnp.mean(final_distances)):.1f}m")
    print(f"  Successful mean: {float(jnp.mean(final_distances[successes > 0])):.2f}m" if jnp.sum(successes) > 0 else "  N/A")
    print()

    # Failure analysis
    num_failures = int(num_episodes - jnp.sum(successes))
    if num_failures > 0:
        print("="*70)
        print("Failure Analysis")
        print("="*70)
        print(f"\nTotal Failures: {num_failures}/{num_episodes} ({num_failures/num_episodes*100:.1f}%)")
        print()

        # Count failure types
        failure_reasons = {}
        for result in results:
            if not result['success'] and result['failure_reason']:
                reason = result['failure_reason']
                failure_reasons[reason] = failure_reasons.get(reason, 0) + 1

        print("Breakdown by Cause:")
        for reason, count in sorted(failure_reasons.items(), key=lambda x: x[1], reverse=True):
            percentage = count / num_failures * 100
            reason_display = reason.replace('_', ' ').title()
            print(f"  {reason_display:<30} {count:>2}/{num_failures} ({percentage:.1f}%)")

        # Additional metrics for failed episodes
        failed_indices = [i for i, r in enumerate(results) if not r['success']]
        if failed_indices:
            failed_steps = [results[i]['steps'] for i in failed_indices]
            failed_initial_dists = [results[i]['initial_distance'] for i in failed_indices]
            failed_final_dists = [results[i]['final_distance'] for i in failed_indices]

            print()
            print("Failed Episode Statistics:")
            print(f"  Average initial distance: {np.mean(failed_initial_dists):.1f}m")
            print(f"  Average final distance: {np.mean(failed_final_dists):.1f}m")
            print(f"  Average steps taken: {np.mean(failed_steps):.0f}")
            print(f"  Distance improved: {np.mean(failed_initial_dists) - np.mean(failed_final_dists):.1f}m")

        print()

    # Compare with expected performance
    print("="*70)
    print("Performance vs Expected")
    print("="*70)
    print(f"\n{'Metric':<25} {'Expected':<15} {'Actual':<15} {'Status':<10}")
    print("-"*70)

    expected_success = 75.0
    success_status = "✓" if success_rate >= 70 else "✗"
    print(f"{'Success Rate':<25} {'70-85%':<15} {f'{success_rate:.1f}%':<15} {success_status:<10}")

    expected_collision = 10.0
    collision_status = "✓" if collision_rate < 10 else "✗"
    print(f"{'Collision Rate':<25} {'<10%':<15} {f'{collision_rate:.1f}%':<15} {collision_status:<10}")

    expected_steps = 1800
    if len(successful_steps) > 0:
        steps_status = "✓" if avg_steps < expected_steps * 1.2 else "✗"
        print(f"{'Avg Steps to Goal':<25} {f'~{expected_steps}':<15} {f'{avg_steps:.0f}':<15} {steps_status:<10}")

    print("="*70)

    # Overall assessment
    print("\nOverall Assessment:")
    if success_rate >= 70 and collision_rate < 10:
        print("  ✓ Student policy meets performance targets!")
        print("  Student successfully learned from expert demonstrations.")
    elif success_rate >= 60:
        print("  ⚠ Student policy shows promise but below target.")
        print("  Consider: more demonstrations, longer training, or larger network.")
    else:
        print("  ✗ Student policy needs improvement.")
        print("  Recommended: collect more data or check LIDAR observations.")

    print("\n" + "="*70)

    # Save results - create unique folder for this evaluation run
    # Trajectory mode uses separate directory for organization
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if output_dir:
        # Use custom output directory
        eval_output_dir = Path(output_dir)
    else:
        # Use default directory structure
        if trajectory_mode:
            eval_name = f"forest_eval_trajectory_{timestamp}"
            base_dir = Path("data/navigation/imitation/evaluation/forest_trajectory")
        else:
            eval_name = f"forest_eval_{timestamp}"
            base_dir = Path("data/navigation/imitation/evaluation/forest")
        eval_output_dir = base_dir / eval_name
    eval_output_dir.mkdir(parents=True, exist_ok=True)

    results_file = eval_output_dir / "evaluation_results.json"

    # Prepare failure breakdown for JSON
    failure_breakdown = {}
    if num_failures > 0:
        failure_reasons = {}
        for result in results:
            if not result['success'] and result['failure_reason']:
                reason = result['failure_reason']
                failure_reasons[reason] = failure_reasons.get(reason, 0) + 1
        failure_breakdown = {
            'total_failures': num_failures,
            'failure_rate': float(num_failures / num_episodes * 100),
            'reasons': failure_reasons
        }

    evaluation_results = {
        'timestamp': timestamp,
        'student_checkpoint': str(student_checkpoint),
        'locomotion_checkpoint': str(locomotion_checkpoint),
        'num_episodes': num_episodes,
        'max_steps': max_steps,
        'student_metadata': student_metadata,
        'environment_config': {
            'room_xdim': int(room_xdim),
            'room_ydim': int(room_ydim),
            'obstacle_intensity': float(obstacle_intensity),
            'obstacle_radius': float(obstacle_radius),
            'obstacle_shape': str(obstacle_shape),
            'max_obstacles': int(max_obstacles),
            'expected_obstacles': int(base_env.room_xdim * base_env.room_ydim * obstacle_intensity),
            'train_room_xdim': int(train_room_xdim),
            'train_room_ydim': int(train_room_ydim),
            'rescale_obs': bool(rescale_obs),
            'obs_scale_distance': float(obs_scale_distance),
            'obs_scale_x': float(obs_scale_x),
            'obs_scale_y': float(obs_scale_y),
            'obs_mask': final_obs_mask,
            'obs_mask_description': get_mask_description(final_obs_mask) if final_obs_mask else None,
        },
        'metrics': {
            'success_rate': float(success_rate),
            'collision_rate': float(collision_rate),
            'fall_rate': float(fall_rate),
            'avg_steps_to_goal': float(avg_steps) if len(successful_steps) > 0 else None,
            'successful_episodes': int(jnp.sum(successes)),
            'initial_distance_mean': float(jnp.mean(initial_distances)),
            'final_distance_mean': float(jnp.mean(final_distances)),
        },
        'failure_analysis': failure_breakdown,
        # Note: episode_results with trajectories/commands NOT saved to JSON
        # (they contain JAX arrays which aren't JSON serializable)
        # Visualizations are generated from in-memory data instead
    }

    with open(results_file, 'w') as f:
        json.dump(evaluation_results, f, indent=2)

    print(f"Results saved to: {results_file}")

    # Generate visualizations in the evaluation-specific folder
    print("\nGenerating visualizations...")
    plots_dir = eval_output_dir / "plots"
    plots_dir.mkdir(exist_ok=True)

    # Prepare data for plotting
    # Pad trajectories and commands to same length for analysis
    max_trajectory_len = max(len(r['trajectory']) for r in results)
    max_command_len = max(len(r['commands']) for r in results)

    trajectories_padded = []
    commands_padded = []
    goal_positions = []

    for r in results:
        # Pad trajectory with last position
        traj = r['trajectory']
        if len(traj) < max_trajectory_len:
            padding = jnp.tile(traj[-1], (max_trajectory_len - len(traj), 1))
            traj = jnp.concatenate([traj, padding], axis=0)
        trajectories_padded.append(traj)

        # Pad commands with zeros
        cmds = r['commands']
        if len(cmds) < max_command_len:
            padding = jnp.zeros((max_command_len - len(cmds), 3))
            cmds = jnp.concatenate([cmds, padding], axis=0)
        commands_padded.append(cmds)

        goal_positions.append(r['goal_pos'])

    trajectories = jnp.stack(trajectories_padded)
    commands = jnp.stack(commands_padded)
    goal_positions = jnp.stack(goal_positions)

    # Generate all plots
    room_size = (base_env.room_xdim, base_env.room_ydim)

    print("  1. Trajectory heatmap...")
    # Only pass obstacles for single-episode visualization
    obstacles_for_plot = results[0]['obstacle_positions'] if num_episodes == 1 else None
    plot_trajectory_heatmap(
        trajectories, goal_positions, successes, collisions, room_size,
        plots_dir / "trajectory_heatmap.png",
        obstacle_positions=obstacles_for_plot,
        num_episodes=num_episodes,
        obstacle_positions_radius=obstacle_radius
    )

    print("  2. Success by distance...")
    plot_success_by_distance(
        initial_distances, successes,
        plots_dir / "success_by_distance.png"
    )

    print("  3. Time to goal distribution...")
    plot_time_distribution(
        steps, successes, max_steps,
        plots_dir / "time_distribution.png"
    )

    print("  4. Command distributions...")
    plot_command_distributions(
        commands,
        plots_dir / "command_distributions.png"
    )

    print("  5. Collision analysis...")
    plot_collision_analysis(
        collisions, successes,
        plots_dir / "collision_analysis.png"
    )

    # Generate individual episode plots with obstacles
    # If num_episodes <= 10: plot all episodes
    # If num_episodes > 10: plot 10 random episodes
    if num_episodes <= 10:
        episodes_to_plot = list(range(num_episodes))
        print(f"\n  6. Individual episode plots (all {num_episodes} episodes)...")
    else:
        # Select 10 random episodes
        np.random.seed(42)  # For reproducibility
        episodes_to_plot = sorted(np.random.choice(num_episodes, size=10, replace=False))
        print(f"\n  6. Individual episode plots (10 random episodes)...")

    # Create subdirectory for individual episodes
    individual_plots_dir = plots_dir / "individual_episodes"
    individual_plots_dir.mkdir(exist_ok=True)

    # Generate individual plots
    for idx in episodes_to_plot:
        result = results[idx]
        plot_individual_episode(
            trajectory=result['trajectory'],
            goal_pos=result['goal_pos'],
            obstacle_positions=result['obstacle_positions'],
            spawn_pos=result['spawn_pos'],
            success=bool(result['success']),
            collided=bool(result['collided']),
            episode_num=idx + 1,
            steps=result['steps'],
            initial_distance=result['initial_distance'],
            final_distance=result['final_distance'],
            room_size=room_size,
            save_path=individual_plots_dir / f"episode_{idx+1:03d}.png",
            obstacle_radius=obstacle_radius,
            obstacle_shapes=result.get('obstacle_shapes', None)  # Pass shape information
        )

    num_individual_plots = len(episodes_to_plot)
    print(f"     ✓ {num_individual_plots} individual episode plots saved to: {individual_plots_dir}")

    print(f"\n✓ All plots saved to: {plots_dir}")
    print(f"  - 5 aggregate analysis plots")
    print(f"  - {num_individual_plots} individual episode plots")
    print("="*70)
    print("\nEvaluation complete!")
    print(f"Output directory: {eval_output_dir}")
    print("="*70)


if __name__ == "__main__":
    typer.run(main)
