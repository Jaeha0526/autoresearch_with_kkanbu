"""
Vectorized demonstration collection using JAX vmap.

This script collects expert demonstrations from pre-generated scenarios using a vectorized
approach that processes batches of scenarios in parallel on GPU. All configuration is 
managed through a YAML config file.

Key features:
- Uses JAX vmap for parallelization (not multiprocessing)
- Processes scenarios in batches for GPU efficiency
- Single JIT compilation per batch
- 100-200× faster than sequential approach
- Configuration-driven with YAML files
- Pure Pursuit controller following A* waypoints

Configuration: All parameters are defined in a YAML configuration file

Usage:
    python collect_demos_vmap.py config.yaml

Example:
    python src/navigation/imitation/expert_data/collect_demos/collect_demos_vmap.py \
        src/navigation/imitation/expert_data/collect_demos/collect_demos_vmap_config.yaml
"""

import jax
import jax.numpy as jnp
import sys
import os
import pickle
import time
import typer
import h5py
import numpy as np
import yaml
from pathlib import Path
from tqdm import tqdm
from functools import partial
from typing import Optional

# Add project root to path
# Add project root to path - go up 5 levels: collect_demos/ -> expert_data/ -> imitation/ -> navigation/ -> src/
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))))

# Import environment registry for V1/V2 support
from navigation.envs import load as load_env, get_default_config
from navigation.envs.fixed_obstacle_wrapper import FixedObstacleWrapper
from navigation.envs.hierarchical_navigation_wrapper import HierarchicalNavigationWrapper
from navigation.planning.vectorized_pure_pursuit import VectorizedPurePursuit
from navigation.networks.locomotion_policy_network import LocomotionPolicyNetwork
from orbax import checkpoint as ocp

app = typer.Typer(help="Vectorized demonstration collection using JAX vmap")


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def load_locomotion_policy(checkpoint_path: str):
    """Load frozen locomotion policy."""
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_absolute():
        checkpoint_path = checkpoint_path.absolute()

    import json

    # Get the current device and create a sharding for it
    device = jax.local_devices()[0]
    target_sharding = jax.sharding.SingleDeviceSharding(device)

    # Read the _METADATA file to understand the structure and build restore_args
    metadata_file = checkpoint_path / '_METADATA'
    with open(metadata_file) as f:
        metadata_json = json.load(f)

    tree_metadata = metadata_json.get('tree_metadata', {})

    # Build the restore_args tree structure from the flat metadata
    # The checkpoint is a list: [normalizer_params, policy_params, value_params]
    # normalizer_params has: count, mean, std, summed_variance
    # policy_params and value_params have: params with hidden_0, hidden_1, etc.

    def build_restore_args_from_metadata(tree_metadata):
        """Build restore_args tree from flat metadata keys."""
        result = {}

        for key_str, entry in tree_metadata.items():
            # Parse the key path like "('0', 'mean', 'state')"
            keys = eval(key_str)  # Safely evaluate the tuple string
            value_type = entry['value_metadata']['value_type']

            # Create the appropriate RestoreArgs
            if value_type == 'jax.Array':
                restore_arg = ocp.ArrayRestoreArgs(sharding=target_sharding)
            else:
                restore_arg = ocp.RestoreArgs()

            # Navigate/create the nested structure
            current = result
            for i, key in enumerate(keys[:-1]):
                if key not in current:
                    current[key] = {}
                current = current[key]
            current[keys[-1]] = restore_arg

        # Convert the top-level numeric keys to a list
        if all(k.isdigit() for k in result.keys()):
            max_idx = max(int(k) for k in result.keys())
            return [result.get(str(i), {}) for i in range(max_idx + 1)]
        return result

    restore_args = build_restore_args_from_metadata(tree_metadata)

    checkpointer = ocp.PyTreeCheckpointer()
    checkpoint_data = checkpointer.restore(str(checkpoint_path), restore_args=restore_args)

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
        epsilon = 1e-6
        normalized_obs = (obs - mean) / jnp.sqrt(summed_var / count + epsilon)

        actions = policy_network.apply(
            {'params': policy_params['params']},
            normalized_obs
        )

        return jnp.tanh(actions[..., :action_size])

    return apply_fn, (normalizer_params, policy_params)


def create_single_env_rollout(
    locomotion_apply_fn,
    locomotion_params,
    config: dict,
    scenario_config: dict = None,
    env_version: str = "v1",
):
    """
    Create a JIT-compiled function to rollout a single episode.

    Args:
        locomotion_apply_fn: Frozen locomotion policy
        locomotion_params: Locomotion policy parameters
        config: Configuration dictionary
        scenario_config: Configuration from scenario generation (optional)
        env_version: Environment version to use ("v3" or "v5")
            - v3: Go1NavigationForestEnvV3 (66D observation, minimal)
            - v5: Go1NavigationForestEnvV5 (75D observation: V3 base + 9D action history)

    Returns:
        rollout_fn: JIT-compiled rollout function
    """
    # Extract parameters from config
    max_steps = config['max_steps']
    room_xdim = config['room_xdim']
    room_ydim = config['room_ydim']
    controller_config = config['controller']
    locomotion_config = config['locomotion']

    # Determine environment class name based on version
    if env_version.lower() == "v5":
        env_name = "Go1NavigationForestEnvV5"
        expected_obs_size = 75  # 2D base + 64D LIDAR + 9D action history
    elif env_version.lower() == "v3":
        env_name = "Go1NavigationForestEnvV3"
        expected_obs_size = 66  # 2D base + 64D LIDAR
    else:
        raise ValueError(f"Unsupported env_version: {env_version!r}. Only 'v3' and 'v5' are supported.")

    print(f"Using environment: {env_name} (obs_size={expected_obs_size})")

    # Create environment configuration - use scenario config if available for exact match
    if scenario_config is not None:
        print("Using environment parameters from scenario generation config")
        # Extract environment parameters from scenario generation config
        env_config = get_default_config(env_name)

        # Room configuration
        env_config.room_config.room_xdim = int(room_xdim)
        env_config.room_config.room_ydim = int(room_ydim)
        env_config.room_config.wall_buffer = float(scenario_config['wall_buffer'])

        # Goal configuration
        goal_config = scenario_config['goal']
        env_config.goal_config.goal_radius = float(goal_config['goal_radius'])
        env_config.goal_config.min_goal_distance = float(goal_config['min_goal_distance'])
        env_config.goal_config.max_goal_distance = float(goal_config['max_goal_distance'])

        # Obstacle configuration
        obstacle_config = scenario_config['obstacles']
        env_config.obstacle_config.intensity = float(obstacle_config['intensity'])
        env_config.obstacle_config.boundary_safety_margin = float(obstacle_config['boundary_safety_margin'])
        env_config.obstacle_config.max_obstacles = int(obstacle_config['max_obstacles'])

        print(f"Environment config from scenarios: goal_radius={env_config.goal_config.goal_radius}, "
              f"obstacle_intensity={env_config.obstacle_config.intensity}, wall_buffer={env_config.room_config.wall_buffer}")
    else:
        print("Using default environment configuration (scenario config not available)")
        env_config = get_default_config(env_name)
        # Cast to int since config expects integer room dimensions
        env_config.room_config.room_xdim = int(room_xdim)
        env_config.room_config.room_ydim = int(room_ydim)

    base_env = load_env(env_name, config=env_config)

    # Guard: the canonical V5 demo bundle MUST be collected at the MAX
    # action-history length (k=3 -> 75D) so every lower-k dataset can be SLICED
    # from it (program.md §5). Collecting at k<3 is silently unrecoverable — you
    # cannot slice UP — so fail loudly rather than emit a smaller bundle. The
    # env's default_config() ships action_history_len=3 for exactly this reason.
    if env_version.lower() == "v5":
        k = int(getattr(env_config, "action_history_len", -1))
        if k != 3:
            raise ValueError(
                f"V5 demo collection must use action_history_len=3 (75D, the max); "
                f"got k={k}. The canonical bundle is the slice source for every "
                f"k<=3 (program.md §5) and lower-k collection cannot be sliced up. "
                f"Set action_history_len=3 in Go1NavigationForestEnvV5.default_config()."
            )

    print(f"Episode length: {max_steps} steps")
    print(f"Room size: ({room_xdim}, {room_ydim})")
    print(f"Goal radius: {env_config.goal_config.goal_radius}")

    # Standard Pure Pursuit controller
    # Follows global path waypoints generated by A* planner
    # Obstacle avoidance is encoded in the waypoint geometry itself
    controller = VectorizedPurePursuit(
        max_speed=controller_config['max_speed'],
        max_yaw_rate=controller_config['max_yaw_rate'],
        lookahead_distance=controller_config['lookahead_distance'],
        goal_threshold=controller_config['goal_threshold'],
        min_alignment_factor=controller_config.get('min_alignment_factor', 0.3),
    )

    # Action bounds used to clip noisy actions back into a valid command range.
    # Pure pursuit emits vx in [0, max_speed], vy = 0, vyaw in [-max_yaw, max_yaw].
    # Noisy collection adds Gaussian noise (incl. an explicit lateral vy term,
    # since pure pursuit hardcodes vy=0) to manufacture suboptimal / failed
    # trajectories so offline RL gets the success-vs-failure contrast it needs.
    _max_speed = float(controller_config['max_speed'])
    _max_yaw_rate = float(controller_config['max_yaw_rate'])

    def rollout_single_episode(
        rng_key: jax.Array,
        obstacles: jax.Array,
        start_pos: jax.Array,
        goal_pos: jax.Array,
        waypoints: jax.Array,
        noise_scale: jax.Array,
    ):
        """
        Rollout a single episode with fixed scenario.

        Args:
            rng_key: Random key
            obstacles: Obstacle positions (max_obstacles, 2)
            start_pos: Start position [x, y]
            goal_pos: Goal position [x, y]
            waypoints: Planned waypoints (max_waypoints, 2)
            noise_scale: Per-episode Gaussian action-noise std (0.0 = clean expert).
                Applied to all 3 action dims [vx, vy, vyaw]. >0 manufactures
                suboptimal/failed episodes for mixed-quality offline RL.

        Returns:
            observations: (max_steps, obs_dim)
            actions: (max_steps, 3)
            episode_length: Actual episode length
            success: Whether goal was reached
        """
        # Create wrapped environment with fixed scenario
        wrapped_env = FixedObstacleWrapper(
            base_env=base_env,
            obstacle_positions=obstacles,
            start_position=start_pos,
            goal_position=goal_pos,
        )
        env = HierarchicalNavigationWrapper(
            env=wrapped_env,
            locomotion_apply_fn=locomotion_apply_fn,
            locomotion_params=locomotion_params,
            locomotion_obs_size=locomotion_config['obs_size'],
        )

        # Reset environment
        state = env.reset(rng_key)

        # Expert state
        path_progress = jnp.array(0.0)

        # Pre-sample the action-noise sequence for this episode.
        # noise_scale=0.0 -> zeros -> pure expert (clean demo).
        #
        # Pure pursuit is CLOSED-LOOP (recomputes the command from the current
        # robot position every step), so per-step iid noise just gets corrected
        # next step and almost never causes failure. To actually manufacture
        # failures we use a SUSTAINED per-episode drift bias (constant across the
        # episode) that continuously pushes the robot off the safe A* path —
        # crabbing laterally / turning — plus a smaller iid jitter. This reliably
        # produces collisions and timeouts for a fraction of episodes while
        # leaving others merely suboptimal (graded quality).
        bias_key, iid_key = jax.random.split(jax.random.fold_in(rng_key, 7919))
        drift_bias = jax.random.normal(bias_key, (3,)) * noise_scale          # constant per-episode
        iid_jitter = jax.random.normal(iid_key, (max_steps, 3)) * (noise_scale * 0.3)
        noise_seq = drift_bias[None, :] + iid_jitter                          # (max_steps, 3)

        def step_fn(carry, scan_in):
            """Single step function for scan."""
            step_idx, noise = scan_in
            state, path_progress, done = carry

            # Extract robot state
            data = state.data
            quat = data.qpos[3:7]
            robot_heading = jnp.arctan2(
                2.0 * (quat[0] * quat[3] + quat[1] * quat[2]),
                1.0 - 2.0 * (quat[2]**2 + quat[3]**2)
            )

            # Expert computes action using Pure Pursuit
            # Follows waypoints from A* planner (obstacle avoidance encoded in waypoints)
            expert_action, new_progress = controller.compute_action(
                robot_pos=data.qpos[:2],
                robot_heading=robot_heading,
                goal_pos=goal_pos,
                waypoints=waypoints,
                path_progress=path_progress,
            )

            # Apply Gaussian action noise (incl. explicit lateral vy, which pure
            # pursuit hardcodes to 0), then clip back into a valid command range.
            # This is what produces the suboptimal / collision / timeout episodes
            # that give the mixed-quality dataset its negative-return signal.
            noisy_action = expert_action + noise
            noisy_action = jnp.array([
                jnp.clip(noisy_action[0], 0.0, _max_speed),
                jnp.clip(noisy_action[1], -_max_speed, _max_speed),
                jnp.clip(noisy_action[2], -_max_yaw_rate, _max_yaw_rate),
            ])

            # Step environment (only if not done)
            new_state = env.step(state, noisy_action)

            # Update done flag
            new_done = jnp.logical_or(done, new_state.done > 0.5)

            # Store observation and the EXECUTED (noisy) action (zero if done).
            # Offline RL must learn from the action actually taken, not the expert's.
            obs = jnp.where(done, jnp.zeros_like(state.obs['state']), state.obs['state'])
            action = jnp.where(done, jnp.zeros_like(noisy_action), noisy_action)

            # Store robot position and heading for trajectory conversion (zero if done)
            robot_pos = jnp.where(done, jnp.zeros(2), data.qpos[:2])

            # Prevent state update if done
            state_to_use = jax.tree.map(
                lambda old, new: jnp.where(done, old, new),
                state,
                new_state
            )

            return (state_to_use, new_progress, new_done), (obs, action, robot_pos, robot_heading)

        # Run episode with scan
        init_carry = (state, path_progress, jnp.array(False))
        final_carry, (observations, actions, robot_positions, robot_headings) = jax.lax.scan(
            step_fn,
            init_carry,
            (jnp.arange(max_steps), noise_seq)
        )

        final_state, final_progress, final_done = final_carry

        # Compute episode length (number of non-zero observations)
        episode_length = jnp.sum(jnp.any(observations != 0, axis=1))

        # Check success
        goal_reached_threshold = config['thresholds']['goal_reached']
        success = final_state.metrics['reward/goal_reached'] > goal_reached_threshold

        return observations, actions, robot_positions, robot_headings, episode_length, success

    return rollout_single_episode


@app.command()
def main(
    config_file: str = typer.Argument(..., help="Path to YAML configuration file"),
):
    """
    Collect demonstrations using JAX vmap for parallelization.
    
    All parameters are specified in the YAML configuration file.
    
    Usage:
        python collect_demos_vmap.py config.yaml
    """
    print("="*70)
    print("Vectorized Demonstration Collection (JAX vmap)")
    print("="*70)

    # Load configuration
    print(f"Loading configuration from: {config_file}")
    config = load_config(config_file)

    # Extract values from config
    scenario_path = config['scenario_path']
    output = config['output']
    locomotion_checkpoint = config['locomotion_checkpoint']
    max_scenarios = config['max_scenarios']
    batch_size = config['batch_size']
    max_steps = config['max_steps']
    seed = config['seed']

    # Environment version: "v1" (70D), "v2" (69D, scale-invariant), "v3" (66D, minimal),
    # or "v5" (75D = V3 base + 9D action history). Default "v1" for backward compatibility.
    env_version = config.get('env_version', 'v1')
    print(f"Environment version: {env_version}")

    # Extract configuration sections
    controller_config = config['controller']
    locomotion_config = config['locomotion']
    data_config = config['data']
    performance_config = config['performance']
    thresholds_config = config['thresholds']

    # Load scenarios
    print(f"\nLoading scenarios from: {scenario_path}")
    with open(scenario_path, 'rb') as f:
        scenario_data = pickle.load(f)
    
    # Load scenario generation config to ensure environment matches exactly
    scenario_config_path = Path(scenario_path).with_suffix('.config.yaml')
    if scenario_config_path.exists():
        print(f"Loading scenario generation config from: {scenario_config_path}")
        with open(scenario_config_path, 'r') as f:
            scenario_config = yaml.safe_load(f)
        print("✓ Scenario config loaded - environment will match scenario generation exactly")
    else:
        print(f"WARNING: Scenario config not found at {scenario_config_path}")
        print("Using default environment configuration - may not match scenario generation!")
        scenario_config = None

    scenarios = scenario_data['scenarios']
    metadata = scenario_data['metadata']

    total_scenarios = len(scenarios)
    if max_scenarios is not None:
        num_scenarios = min(max_scenarios, total_scenarios)
    else:
        num_scenarios = total_scenarios

    # Filter successful scenarios
    successful_scenarios = [s for s in scenarios[:num_scenarios] if s['planning_success']]
    num_successful = len(successful_scenarios)

    print(f"✓ Loaded {total_scenarios:,} scenarios")
    print(f"  Using: {num_successful:,} successful scenarios")
    print(f"  Batch size: {batch_size}")
    print(f"  Scenario metadata:")
    print(f"    Room: {metadata['room_xdim']}m × {metadata['room_ydim']}m")
    print(f"    Obstacle intensity: {metadata['obstacle_intensity']:.4f} trees/m²")
    print()

    # Create output directory
    os.makedirs(os.path.dirname(output), exist_ok=True)

    # Load locomotion policy
    print("Loading locomotion policy...")
    locomotion_apply_fn, locomotion_params = load_locomotion_policy(locomotion_checkpoint)
    print("✓ Locomotion policy loaded")

    # Get room dimensions from scenario config (authoritative source)
    if scenario_config is not None:
        room_xdim = scenario_config['room_xdim']
        room_ydim = scenario_config['room_ydim']
        print(f"Using room dimensions from scenario config: {room_xdim} x {room_ydim}")
        
        # Optional: validate against metadata for consistency
        if abs(metadata['room_xdim'] - room_xdim) > 1e-6 or abs(metadata['room_ydim'] - room_ydim) > 1e-6:
            print(f"INFO: Metadata differs from config (using config values)")
    else:
        # Fallback to metadata if config not available
        room_xdim = metadata['room_xdim']
        room_ydim = metadata['room_ydim']
        print(f"Using room dimensions from metadata (config unavailable): {room_xdim} x {room_ydim}")
    
    print("\nCreating rollout function...")
    # Create full config for rollout function
    rollout_config = {
        'max_steps': max_steps,
        'room_xdim': room_xdim,
        'room_ydim': room_ydim,
        'controller': controller_config,
        'locomotion': locomotion_config,
        'thresholds': thresholds_config,
    }
    
    rollout_single = create_single_env_rollout(
        locomotion_apply_fn,
        locomotion_params,
        rollout_config,
        scenario_config,
        env_version=env_version,
    )

    # JIT compile once
    jit_timeout = performance_config['jit_compile_timeout']
    print(f"JIT compiling (this may take up to {jit_timeout} seconds)...")
    compile_start = time.time()

    # Dummy compilation
    dummy_rng = jax.random.PRNGKey(0)
    max_obstacles = data_config['max_obstacles']
    dummy_obstacles = jnp.zeros((max_obstacles, 2))
    dummy_start = jnp.zeros(2)
    dummy_goal = jnp.ones(2)
    dummy_waypoints = jnp.zeros((100, 2))
    dummy_noise_scale = jnp.array(0.0)

    dummy_result = jax.jit(rollout_single)(
        dummy_rng, dummy_obstacles, dummy_start, dummy_goal, dummy_waypoints, dummy_noise_scale
    )
    # Block until compilation is done
    jax.block_until_ready(dummy_result)

    compile_time = time.time() - compile_start
    print(f"✓ Compiled in {compile_time:.1f} seconds")

    # Vmap over batch
    rollout_batch = jax.vmap(
        jax.jit(rollout_single),
        in_axes=(0, 0, 0, 0, 0, 0)
    )

    # Collect demonstrations
    print("\nCollecting demonstrations...")
    estimated_time_per_scenario = performance_config['estimated_time_per_scenario']
    print(f"Estimated time: ~{num_successful * estimated_time_per_scenario / batch_size / 60:.1f} minutes")
    print()

    all_observations = []
    all_actions = []
    all_robot_positions = []
    all_robot_headings = []
    all_episode_success = []      # per-episode goal-reached flag (mixed-quality)
    all_episode_noise = []        # per-episode action-noise std used
    episode_starts = [0]
    successful_episodes = 0
    total_steps = 0

    # ---- Mixed-quality action noise schedule -----------------------------
    # A fraction of episodes are rolled out with Gaussian action noise to
    # manufacture suboptimal / collision / timeout trajectories. The rest stay
    # clean expert demos. This gives offline RL (IQL/CQL) the success-vs-failure
    # contrast that pure expert-only data lacks. noise_scale=0 => clean expert.
    noise_config = config.get('noise', {}) or {}
    noise_fraction = float(noise_config.get('fraction', 0.0))
    noise_scale_min = float(noise_config.get('scale_min', 0.15))
    noise_scale_max = float(noise_config.get('scale_max', 0.5))
    noise_np_rng = np.random.RandomState(seed)
    is_noisy = noise_np_rng.rand(num_successful) < noise_fraction
    noise_scales_all = np.where(
        is_noisy,
        noise_np_rng.uniform(noise_scale_min, noise_scale_max, size=num_successful),
        0.0,
    ).astype(np.float32)
    print(f"Mixed-quality noise: fraction={noise_fraction}, "
          f"scale∈[{noise_scale_min}, {noise_scale_max}] -> "
          f"{int(is_noisy.sum()):,}/{num_successful:,} noisy episodes")

    rng = jax.random.PRNGKey(seed)

    # Process in batches
    num_batches = (num_successful + batch_size - 1) // batch_size

    for batch_idx in tqdm(range(num_batches), desc="Processing batches"):
        batch_start = batch_idx * batch_size
        batch_end = min(batch_start + batch_size, num_successful)
        batch_scenarios = successful_scenarios[batch_start:batch_end]

        current_batch_size = len(batch_scenarios)

        # Pad batch if needed
        if current_batch_size < batch_size:
            padding = [batch_scenarios[-1]] * (batch_size - current_batch_size)
            batch_scenarios.extend(padding)

        # Prepare batch data
        max_obstacles = data_config['max_obstacles']
        max_waypoints = max(len(s['planned_waypoints']) for s in batch_scenarios)

        batch_obstacles = []
        batch_starts = []
        batch_goals = []
        batch_waypoints = []

        for scenario in batch_scenarios:
            # Pad obstacles to max_obstacles
            obs = scenario['obstacle_positions']
            if len(obs) < max_obstacles:
                invalid_obstacle_value = data_config['invalid_obstacle_value']
                padding = np.ones((max_obstacles - len(obs), 2)) * invalid_obstacle_value
                obs = np.concatenate([obs, padding])
            batch_obstacles.append(obs[:max_obstacles])

            # Pad waypoints to max_waypoints
            wp = scenario['planned_waypoints']
            if len(wp) < max_waypoints:
                # Pad with goal position
                goal = scenario['goal_pos']
                padding = np.tile(goal, (max_waypoints - len(wp), 1))
                wp = np.concatenate([wp, padding])
            batch_waypoints.append(wp[:max_waypoints])

            batch_starts.append(scenario['start_pos'])
            batch_goals.append(scenario['goal_pos'])

        # Stack into arrays
        batch_obstacles = jnp.array(batch_obstacles)
        batch_starts = jnp.array(batch_starts)
        batch_goals = jnp.array(batch_goals)
        batch_waypoints = jnp.array(batch_waypoints)

        # Per-episode action-noise scales for this batch (pad to batch_size).
        batch_noise = noise_scales_all[batch_start:batch_end]
        if len(batch_noise) < batch_size:
            batch_noise = np.concatenate([
                batch_noise,
                np.zeros(batch_size - len(batch_noise), dtype=np.float32),
            ])
        batch_noise = jnp.array(batch_noise)

        # Generate RNG keys for batch
        rng, *batch_rngs = jax.random.split(rng, batch_size + 1)
        batch_rngs = jnp.array(batch_rngs)

        # Rollout batch
        batch_obs, batch_actions, batch_positions, batch_headings, batch_lengths, batch_success = rollout_batch(
            batch_rngs,
            batch_obstacles,
            batch_starts,
            batch_goals,
            batch_waypoints,
            batch_noise
        )

        # Process results (exclude padding)
        for i in range(current_batch_size):
            episode_len = int(batch_lengths[i])

            if episode_len > 0:
                # Extract valid steps
                episode_obs = np.array(batch_obs[i, :episode_len])
                episode_actions = np.array(batch_actions[i, :episode_len])
                episode_positions = np.array(batch_positions[i, :episode_len])
                episode_headings = np.array(batch_headings[i, :episode_len])

                # Store
                all_observations.extend(episode_obs)
                all_actions.extend(episode_actions)
                all_robot_positions.extend(episode_positions)
                all_robot_headings.extend(episode_headings)
                episode_starts.append(len(all_observations))
                total_steps += episode_len

                ep_success = bool(batch_success[i])
                all_episode_success.append(ep_success)
                all_episode_noise.append(float(batch_noise[i]))
                if ep_success:
                    successful_episodes += 1

    # Convert to arrays
    dataset = {
        'observations': np.array(all_observations),
        'actions': np.array(all_actions),
        'robot_positions': np.array(all_robot_positions),
        'robot_headings': np.array(all_robot_headings),
        'episode_starts': np.array(episode_starts[:-1]),  # Remove last element
        'episode_success': np.array(all_episode_success, dtype=bool),
        'episode_noise_scale': np.array(all_episode_noise, dtype=np.float32),
    }

    # Save to HDF5
    print(f"\nSaving dataset to: {output}")
    with h5py.File(output, 'w') as f:
        f.create_dataset('observations', data=dataset['observations'], compression='gzip')
        f.create_dataset('actions', data=dataset['actions'], compression='gzip')
        f.create_dataset('robot_positions', data=dataset['robot_positions'], compression='gzip')
        f.create_dataset('robot_headings', data=dataset['robot_headings'], compression='gzip')
        f.create_dataset('episode_starts', data=dataset['episode_starts'])
        # Per-episode mixed-quality labels (aligned with episode_starts)
        f.create_dataset('episode_success', data=dataset['episode_success'])
        f.create_dataset('episode_noise_scale', data=dataset['episode_noise_scale'])
        # Save metadata for future reference
        f.attrs['env_version'] = env_version
        f.attrs['obs_size'] = dataset['observations'].shape[1] if len(dataset['observations']) > 0 else 0
        f.attrs['has_positions'] = True  # Flag to indicate positions are available
        f.attrs['mixed_quality'] = True
        f.attrs['noise_fraction'] = noise_fraction
        f.attrs['noise_scale_min'] = noise_scale_min
        f.attrs['noise_scale_max'] = noise_scale_max
        f.attrs['overall_success_rate'] = float(np.mean(dataset['episode_success'])) if len(dataset['episode_success']) > 0 else 0.0

    file_size_mb = Path(output).stat().st_size / 1024 / 1024
    print(f"✓ Dataset saved successfully ({file_size_mb:.1f} MB)")
    
    # Save configuration file alongside the demonstrations
    output_path = Path(output)
    config_output_path = output_path.with_suffix('.config.yaml')
    print(f"Saving configuration to: {config_output_path}")
    with open(config_output_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)
    
    print(f"✓ Configuration saved")

    # Print summary
    print()
    print("="*70)
    print("Collection Summary")
    print("="*70)
    print(f"  Environment version: {env_version}")
    print(f"  Total transitions: {len(all_observations):,}")
    print(f"  Episodes collected: {num_successful}")
    print(f"  Successful episodes: {successful_episodes} ({successful_episodes/num_successful:.1%})")
    print(f"  Average steps per episode: {total_steps/num_successful:.1f}")
    print(f"  Observation shape: {dataset['observations'].shape}")
    print(f"  Action shape: {dataset['actions'].shape}")
    print(f"  Robot positions shape: {dataset['robot_positions'].shape}")
    print(f"  Robot headings shape: {dataset['robot_headings'].shape}")
    print(f"  Dataset file size: {file_size_mb:.1f} MB")
    print()
    print("Files saved:")
    print(f"  • Demonstrations: {output}")
    print(f"  • Configuration: {config_output_path}")
    print("="*70)


if __name__ == "__main__":
    app()
