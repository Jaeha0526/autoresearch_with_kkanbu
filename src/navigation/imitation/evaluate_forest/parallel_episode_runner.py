"""
Parallel Episode Runner for PIL Evaluation

Runs multiple episodes in parallel using JAX vmap for 10-100x speedup while
preserving exact functional equivalence to sequential evaluation.

Key features:
- Batched environment stepping
- Fixed-length rollouts with early termination tracking
- Stuck detection with distance history
- Failure classification (fell, collision, stuck, timeout)
- Trajectory and command tracking
- Support for both velocity and trajectory prediction modes
"""

import jax
import jax.numpy as jp
import numpy as np
from typing import Dict, List, Tuple, Callable, Any


def create_batched_velocity_inference(network_apply_fn, params, obs_mask_indices=None):
    """
    Create batched inference function for velocity prediction mode.

    Args:
        network_apply_fn: Network apply function (from Flax)
        params: Network parameters
        obs_mask_indices: JAX array of observation indices to keep (for ablation /
            k-slicing, e.g. a 69D/66D student in a wider env). Mirrors the sequential
            path (eval_forest_student.py) and the trajectory inference; previously the
            velocity path silently DROPPED the mask -> wrong-width / skewed obs.

    Returns:
        Batched inference function that takes (batch_size, obs_dim) observations
        and returns (batch_size, 3) velocity commands
    """
    @jax.jit
    def inference_fn_batched(observations):
        """Apply network to batch of observations."""
        obs = observations
        # Apply observation mask if specified (must match the sequential velocity path)
        if obs_mask_indices is not None:
            obs = obs[:, obs_mask_indices]
        # vmap over batch dimension
        return jax.vmap(lambda o: network_apply_fn(params, o))(obs)

    return inference_fn_batched


def create_batched_trajectory_inference(
    network_apply_fn,
    params,
    trajectory_to_velocity_fn,
    lookahead_index: int = 1,
    pp_max_speed: float = 1.0,
    pp_max_yaw_rate: float = 1.0,
    # Observation scaling for generalization to different room sizes
    obs_scale_distance: float = 1.0,
    obs_scale_x: float = 1.0,
    obs_scale_y: float = 1.0,
    # Observation masking for ablation studies
    obs_mask_indices = None,
):
    """
    Create batched inference function for trajectory prediction mode.

    Args:
        network_apply_fn: Trajectory network apply function
        params: Network parameters
        trajectory_to_velocity_fn: Function to convert trajectory to velocity
        lookahead_index: Which waypoint to track with pure pursuit
        pp_max_speed: Pure pursuit max speed
        pp_max_yaw_rate: Pure pursuit max yaw rate
        obs_scale_distance: Scale factor for normalized_distance (eval_diagonal / train_diagonal)
        obs_scale_x: Scale factor for normalized_robot_x (eval_xdim / train_xdim)
        obs_scale_y: Scale factor for normalized_robot_y (eval_ydim / train_ydim)
        obs_mask_indices: JAX array of observation indices to keep (for ablation studies)

    Returns:
        Batched inference function that takes (batch_size, obs_dim) observations
        and environment states, returns (batch_size, 3) velocity commands
    """
    @jax.jit
    def inference_fn_batched(observations, states):
        """Apply trajectory network + pure pursuit to batch."""
        # Scale observations for generalization to different room sizes
        # Observation format: [goal_dir_x, goal_dir_y, norm_distance, norm_robot_x, norm_robot_y, heading, ...lidar]
        #
        # IMPORTANT: Only scale normalized_distance, NOT robot position!
        # - normalized_distance: scale and clip to avoid extrapolation beyond training distribution
        # - robot_position: DON'T scale - network needs accurate position for local navigation
        #   (scaling position pushes outer-room positions beyond training distribution)
        obs_scaled = observations.at[:, 2].multiply(obs_scale_distance)  # normalized_distance
        obs_scaled = obs_scaled.at[:, 2].set(jp.clip(obs_scaled[:, 2], 0.0, 1.0))  # Clip to training range
        # NOTE: NOT scaling robot position (obs_scaled[:, 3:5]) - this was causing 6% success instead of 57%!

        # Apply observation mask if specified (for ablation studies like 67D)
        if obs_mask_indices is not None:
            obs_scaled = obs_scaled[:, obs_mask_indices]

        # Predict trajectories for all scaled observations
        trajectories = jax.vmap(lambda obs: network_apply_fn(params, obs))(obs_scaled)

        # Extract robot states for all environments
        robot_pos = states.data.qpos[:, :2]  # [batch_size, 2]
        robot_vel = states.data.qvel[:, :2]  # [batch_size, 2]

        # Extract heading from quaternion
        quat = states.data.qpos[:, 3:7]  # [batch_size, 4]
        robot_heading = jp.arctan2(
            2 * (quat[:, 0] * quat[:, 3] + quat[:, 1] * quat[:, 2]),
            1 - 2 * (quat[:, 2]**2 + quat[:, 3]**2)
        )  # [batch_size]

        # Convert trajectories to velocities using pure pursuit (vmapped)
        def trajectory_to_velocity_single(traj, pos, vel, heading):
            return trajectory_to_velocity_fn(
                trajectory=traj,
                robot_pos=pos,
                robot_vel=vel,
                robot_heading=heading,
                lookahead_index=lookahead_index,
                max_speed=pp_max_speed,
                max_yaw_rate=pp_max_yaw_rate,
                goal_threshold=0.5,
            )

        velocities = jax.vmap(trajectory_to_velocity_single)(
            trajectories, robot_pos, robot_vel, robot_heading
        )

        return velocities

    return inference_fn_batched


def run_episodes_parallel(
    student_inference_fn: Callable,
    env,
    reset_fn: Callable,
    step_fn: Callable,
    rngs: jp.ndarray,
    max_steps: int,
    trajectory_mode: bool = False
) -> Dict[str, Any]:
    """
    Run multiple episodes in parallel using batched environment stepping.

    This function runs fixed-length rollouts for all episodes, tracking early
    termination but continuing to step all environments to maintain batching.

    Args:
        student_inference_fn: Batched inference function
        env: Environment (for reference, not directly used)
        reset_fn: JIT-compiled reset function
        step_fn: JIT-compiled step function
        rngs: Stacked JAX array of RNG keys, shape (batch_size, 2)
        max_steps: Maximum steps per episode
        trajectory_mode: Whether using trajectory prediction mode

    Returns:
        Dictionary with batched arrays:
        - trajectories: (batch_size, max_steps+1, 2) - robot positions
        - commands: (batch_size, max_steps, 3) - velocity commands
        - distances_history: (batch_size, max_steps+1) - distance to goal
        - valid_steps: (batch_size,) - actual steps taken (before done)
        - success: (batch_size,) - success flags
        - collision: (batch_size,) - collision flags
        - fell: (batch_size,) - fell flags
        - timeout: (batch_size,) - timeout flags
        - goal_pos: (batch_size, 2) - goal positions
        - spawn_pos: (batch_size, 2) - spawn positions
        - obstacle_positions: List[(Ni, 2)] - obstacle positions per episode
        - final_upvector_z: (batch_size,) - final upvector z component
        - final_collision_metric: (batch_size,) - final collision metric
    """
    batch_size = rngs.shape[0]  # rngs is already a stacked JAX array

    # Batched reset
    reset_fn_batched = jax.vmap(reset_fn)
    states = reset_fn_batched(rngs)  # Don't stack again - already stacked!

    # Extract initial information
    goal_positions = states.info['goal_position']  # [batch_size, 2]
    spawn_positions = states.info['spawn_position']  # [batch_size, 2]
    initial_positions = states.data.qpos[:, :2]  # [batch_size, 2]

    # Initial distances
    initial_distances = jp.linalg.norm(goal_positions - initial_positions, axis=1)  # [batch_size]

    # Pre-allocate tracking arrays
    trajectories = jp.zeros((batch_size, max_steps + 1, 2))
    trajectories = trajectories.at[:, 0].set(initial_positions)

    commands = jp.zeros((batch_size, max_steps, 3))
    distances_history = jp.zeros((batch_size, max_steps + 1))
    distances_history = distances_history.at[:, 0].set(initial_distances)

    # Tracking flags
    collision_flags = jp.zeros(batch_size, dtype=bool)
    fell_flags = jp.zeros(batch_size, dtype=bool)
    done_flags = jp.zeros(batch_size, dtype=bool)
    valid_steps = jp.zeros(batch_size, dtype=jp.int32)

    # Batched step function
    step_fn_batched = jax.vmap(step_fn, in_axes=(0, 0))

    # Fixed-length rollout
    for step in range(max_steps):
        # Get observations
        obs_batch = states.obs['state']  # [batch_size, obs_dim]

        # Batched inference
        if trajectory_mode:
            actions = student_inference_fn(obs_batch, states)
        else:
            actions = student_inference_fn(obs_batch)

        # Batched environment step
        states = step_fn_batched(states, actions)

        # Extract robot positions
        robot_positions = states.data.qpos[:, :2]  # [batch_size, 2]

        # Track trajectories (all envs, even if done)
        trajectories = trajectories.at[:, step + 1].set(robot_positions)
        commands = commands.at[:, step].set(actions)

        # Track distances to goal
        distances = jp.linalg.norm(goal_positions - robot_positions, axis=1)  # [batch_size]
        distances_history = distances_history.at[:, step + 1].set(distances)

        # Update collision flags (vectorized check)
        if 'reward/collision' in states.metrics:
            collision_metrics = states.metrics['reward/collision']
        else:
            collision_metrics = jp.zeros(batch_size)
        collision_flags = jp.logical_or(collision_flags, collision_metrics < -0.5)

        # Update fell flags (vectorized check)
        upvector_z = states.data.xmat[:, 0, 2, 2]  # [batch_size]
        fell_flags = jp.logical_or(fell_flags, upvector_z < 0.0)

        # Update valid_steps for non-done episodes
        valid_steps = jp.where(~done_flags, step + 1, valid_steps)

        # Update done flags (but keep stepping for batching)
        done_flags = jp.logical_or(done_flags, states.done)

    # Extract final metrics
    # Note: Environment uses 'goal_reached' key (not 'reward/goal_reached')
    if 'goal_reached' in states.metrics:
        success_flags = states.metrics['goal_reached'] > 0.5
    elif 'reward/goal_reached' in states.metrics:
        success_flags = states.metrics['reward/goal_reached'] > 0.5
    else:
        success_flags = jp.zeros(batch_size, dtype=bool)

    final_upvector_z = states.data.xmat[:, 0, 2, 2]  # [batch_size]

    if 'reward/collision' in states.metrics:
        final_collision_metrics = states.metrics['reward/collision']
    else:
        final_collision_metrics = jp.zeros(batch_size)

    # Timeout flags
    timeout_flags = valid_steps >= max_steps

    # Extract obstacle positions (need to do this in Python, not JAX)
    # This will be a list since obstacle counts vary per episode
    obstacle_positions_list = []
    for i in range(batch_size):
        if 'obstacle_positions' in states.info:
            obs_pos = states.info['obstacle_positions'][i]
            obstacle_positions_list.append(obs_pos)
        else:
            obstacle_positions_list.append(jp.array([]))

    return {
        'trajectories': trajectories,
        'commands': commands,
        'distances_history': distances_history,
        'valid_steps': valid_steps,
        'success': success_flags,
        'collision': collision_flags,
        'fell': fell_flags,
        'timeout': timeout_flags,
        'goal_pos': goal_positions,
        'spawn_pos': spawn_positions,
        'obstacle_positions': obstacle_positions_list,
        'final_upvector_z': final_upvector_z,
        'final_collision_metric': final_collision_metrics,
    }


def extract_episode_results(batch_results: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Convert batched arrays to list of per-episode result dictionaries.

    This performs:
    - Stuck detection (per episode, same algorithm as sequential)
    - Failure reason classification (per episode)
    - Trajectory trimming to valid_steps

    Args:
        batch_results: Dictionary from run_episodes_parallel

    Returns:
        List of result dictionaries, one per episode
        Same structure as sequential run_episode function
    """
    batch_size = batch_results['valid_steps'].shape[0]
    results = []

    for i in range(batch_size):
        # Trim trajectory to actual steps
        steps = int(batch_results['valid_steps'][i])
        trajectory = batch_results['trajectories'][i, :steps+1]  # [steps+1, 2]
        commands = batch_results['commands'][i, :steps]  # [steps, 3]
        distances = batch_results['distances_history'][i, :steps+1]  # [steps+1]

        # Extract flags
        success = bool(batch_results['success'][i])
        collided = bool(batch_results['collision'][i])
        fell = bool(batch_results['fell'][i])
        timeout = bool(batch_results['timeout'][i])

        # Compute initial and final distance
        initial_distance = float(distances[0])
        final_distance = float(distances[-1]) if len(distances) > 0 else initial_distance

        # Calculate path efficiency (same as sequential version)
        if len(trajectory) > 1:
            path_segments = jp.linalg.norm(trajectory[1:] - trajectory[:-1], axis=1)
            actual_distance = float(jp.sum(path_segments))
            path_efficiency = float(initial_distance / (actual_distance + 1e-6))
        else:
            path_efficiency = 0.0

        # Min clearance (placeholder - not computed in real-time for parallel)
        # Set to 0.0 to match sequential fallback behavior
        min_clearance = 0.0

        # Stuck detection and failure classification
        # (EXACT SAME LOGIC as sequential version)
        got_stuck = False
        failure_reason = None

        if not success:
            if fell:
                failure_reason = "robot_fell"
            elif collided:
                failure_reason = "collision"
            elif timeout:
                # Analyze stuck condition
                check_window = max(1000, int(steps * 0.2))
                if steps > check_window:
                    early_distance = float(jp.mean(distances[:check_window]))
                    late_distance = float(jp.mean(distances[-check_window:]))
                    progress = early_distance - late_distance

                    if progress < 1.0:  # Less than 1m progress
                        failure_reason = "stuck_timeout"
                        got_stuck = True
                    else:
                        failure_reason = "timeout_insufficient_progress"
                else:
                    failure_reason = "timeout_short_episode"
            else:
                failure_reason = "early_termination"

        # Build result dict (SAME structure as sequential)
        result = {
            'success': float(success),
            'steps': steps,
            'collided': float(collided),
            'fell': float(fell),
            'timeout': float(timeout),
            'got_stuck': float(got_stuck),
            'failure_reason': failure_reason,
            'initial_distance': initial_distance,
            'final_distance': final_distance,
            'path_efficiency': path_efficiency,
            'min_clearance': min_clearance,
            'trajectory': trajectory,
            'commands': commands,
            'goal_pos': batch_results['goal_pos'][i],
            'spawn_pos': batch_results['spawn_pos'][i],
            'obstacle_positions': batch_results['obstacle_positions'][i],
            'final_upvector_z': float(batch_results['final_upvector_z'][i]),
            'final_collision_metric': float(batch_results['final_collision_metric'][i]),
        }

        results.append(result)

    return results
