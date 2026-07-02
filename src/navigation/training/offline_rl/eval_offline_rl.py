"""
Offline RL Policy Evaluation in Forest Environment.

Evaluates trained IQL policies in the forest navigation task.
Measures success rate, collision rate, and path efficiency.

Supports both sequential and parallel (vmap) evaluation modes.
Parallel mode is 10-100x faster using JAX vectorization.

Output format matches eval_forest_student.py for consistent comparison.
"""

import jax
import jax.numpy as jnp
import sys
import os
from pathlib import Path
import json
from datetime import datetime
import numpy as np
import typer
from rich.console import Console
from rich.progress import track

# Add parent directories to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))

from navigation.envs.go1_navigation_forest_env_v5 import Go1NavigationForestEnvV5, default_config
from navigation.envs.hierarchical_navigation_wrapper import HierarchicalNavigationWrapper
from navigation.networks.actor_networks import GaussianActor
from navigation.networks.locomotion_policy_network import LocomotionPolicyNetwork
from navigation.imitation.evaluate_forest.parallel_episode_runner import run_episodes_parallel, extract_episode_results
from navigation.training.offline_rl.utils.evaluation_plots import generate_all_plots
from orbax import checkpoint as ocp

console = Console()
EPSILON = 1e-6


def create_iql_batched_inference(network_apply_fn, params):
    """
    Create batched inference function for IQL (GaussianActor).

    IQL uses GaussianActor which outputs (mean, log_std).
    For evaluation, we use the mean action directly.

    IMPORTANT: IQL is trained on raw expert actions, so the network output
    IS the action directly - no scaling needed!
    """
    @jax.jit
    def inference_fn_batched(observations):
        """Apply IQL policy to batch of observations."""
        def single_inference(obs):
            mean, _ = network_apply_fn(params, obs)
            # IQL is trained to predict raw actions directly
            # Network output IS the velocity command (no scaling!)
            return mean

        return jax.vmap(single_inference)(observations)

    return inference_fn_batched


def load_locomotion_policy(checkpoint_path):
    """Load frozen locomotion policy."""
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_absolute():
        checkpoint_path = checkpoint_path.absolute()

    console.print(f"[cyan]Loading locomotion policy from: {checkpoint_path}[/cyan]")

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

    console.print(f"[green]Locomotion policy loaded (layers: {layer_sizes})[/green]")
    return apply_fn, (normalizer_params, policy_params)


def load_iql_policy(checkpoint_path):
    """
    Load trained IQL policy from checkpoint.

    Returns:
        network: GaussianActor network
        params: Policy parameters
        config: Training config
    """
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_absolute():
        checkpoint_path = checkpoint_path.absolute()

    console.print(f"[cyan]Loading IQL policy from: {checkpoint_path}[/cyan]")

    checkpointer = ocp.PyTreeCheckpointer()
    checkpoint_data = checkpointer.restore(str(checkpoint_path))

    # Extract policy params (saved by IQL trainer)
    policy_params = checkpoint_data['policy_params']
    config = checkpoint_data.get('config', {})

    # Get hidden layer sizes from config or infer from params
    hidden_sizes = config.get('actor_hidden_sizes', (256, 256))
    # CRITICAL: rebuild the actor with the SAME architecture flags it was trained
    # with. Omitting use_layer_norm (or the attention variant) loads the params
    # into a mismatched module -> garbage/constant output at eval time.
    use_layer_norm = bool(config.get('use_layer_norm', False))
    architecture_type = config.get('architecture_type', 'mlp')

    if architecture_type == 'lidar_attention':
        from navigation.networks.actor_networks import LIDARAttentionGaussianActor
        # Must match the trainer's attn_kwargs EXACTLY (iql_trainer.py): for V5
        # (75D obs) goal_dim=2, num_lidar_beams=64, goal_hidden_sizes=(64,64).
        # eval_offline_rl is V5-only (imports Go1NavigationForestEnvV5).
        # action_history_dim: post-commit abf92e3 the attention nets consume the
        # action-history block (fused 192->224). The trainer persists this in
        # best_info.json (NOT in the orbax config), so read it from there; default
        # 0 keeps OLD (pre-abf92e3) 192-dim checkpoints loading correctly.
        # Most robust: infer from the RESTORED params — the feature_extractor's
        # fusion input dim is 192 (no action history) or 224 (consumes it). This
        # works even for step_* checkpoints that have no best_info.json.
        action_history_dim = 0
        def _find_fusion_in(tree):
            if isinstance(tree, dict):
                for k, v in tree.items():
                    if 'fusion_0' in str(k) and isinstance(v, dict) and 'kernel' in v:
                        return v['kernel'].shape[0]
                    r = _find_fusion_in(v)
                    if r is not None:
                        return r
            return None
        fusion_in = _find_fusion_in(policy_params)
        if fusion_in is not None and fusion_in > 192:
            action_history_dim = 9  # V5: obs 75 - goal 2 - lidar 64
        else:
            # fall back to best_info.json (only present on 'best' checkpoints)
            best_info_path = Path(checkpoint_path) / 'best_info.json'
            if best_info_path.exists():
                try:
                    action_history_dim = int(json.load(open(best_info_path)).get('action_history_dim', 0))
                except Exception:
                    pass
        network = LIDARAttentionGaussianActor(
            goal_dim=2,
            num_lidar_beams=64,
            goal_hidden_sizes=(64, 64),
            fusion_hidden_sizes=tuple(hidden_sizes),
            action_size=3,
            num_attention_heads=int(config.get('num_attention_heads', 4)),
            lidar_hidden_size=int(config.get('lidar_hidden_size', 64)),
            action_history_dim=action_history_dim,
        )
    else:
        # Create GaussianActor with same architecture (incl. LayerNorm if used)
        network = GaussianActor(
            hidden_layer_sizes=tuple(hidden_sizes),
            action_size=3,  # Velocity: [vx, vy, vyaw]
            use_layer_norm=use_layer_norm,
        )

    # Count parameters
    num_params = sum(p.size for p in jax.tree_util.tree_leaves(policy_params))

    console.print(f"[green]IQL policy loaded (layers: {hidden_sizes}, params: {num_params:,})[/green]")

    return network, policy_params, config


def run_episode_sequential(env, policy_network, policy_params,
                           max_steps: int, seed: int):
    """Run a single evaluation episode sequentially."""
    rng = jax.random.PRNGKey(seed)
    state = env.reset(rng)

    # Extract initial info
    goal_pos = np.asarray(state.info['goal_position'])
    spawn_pos = np.asarray(state.info['spawn_position'])
    obstacle_positions = np.asarray(state.info.get('obstacle_positions', np.array([])))

    total_reward = 0.0
    step = 0
    done = False
    collision = False
    fell = False

    # Track trajectory and commands
    trajectory = [np.asarray(state.data.qpos[:2])]
    velocity_commands = []
    distances = [float(np.linalg.norm(goal_pos - trajectory[0]))]

    while not done and step < max_steps:
        # Get navigation observation (75D V5: 2 base + 64 LIDAR + 9 action history)
        obs = state.obs['state']

        # Get velocity command from policy
        obs_batch = jnp.expand_dims(obs, axis=0)  # Add batch dim

        # GaussianActor returns (mean, log_std), use mean for evaluation
        mean, _ = policy_network.apply(policy_params, obs_batch)
        velocity_cmd = mean[0]

        velocity_commands.append(np.asarray(velocity_cmd))

        # Step environment with velocity command
        state = env.step(state, velocity_cmd)

        # Track position
        robot_pos = np.asarray(state.data.qpos[:2])
        trajectory.append(robot_pos)
        distances.append(float(np.linalg.norm(goal_pos - robot_pos)))

        total_reward += float(state.reward)
        step += 1

        # Check termination
        done = bool(state.done)

        # Check collision using metrics
        if 'reward/collision' in state.metrics and float(state.metrics['reward/collision']) < -0.5:
            collision = True

        # Check if fell
        upvector_z = float(state.data.xmat[0, 2, 2])
        if upvector_z < 0.0:
            fell = True

    # Determine outcome
    final_distance = distances[-1]
    success = final_distance < 0.5

    # Failure reason classification
    failure_reason = None
    got_stuck = False
    timeout = step >= max_steps

    if not success:
        if fell:
            failure_reason = "robot_fell"
        elif collision:
            failure_reason = "collision"
        elif timeout:
            check_window = max(1000, int(step * 0.2))
            if step > check_window:
                early_distance = float(np.mean(distances[:check_window]))
                late_distance = float(np.mean(distances[-check_window:]))
                progress = early_distance - late_distance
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
        'success': float(success),
        'steps': step,
        'collided': float(collision),
        'fell': float(fell),
        'timeout': float(timeout),
        'got_stuck': float(got_stuck),
        'failure_reason': failure_reason,
        'initial_distance': distances[0],
        'final_distance': final_distance,
        'trajectory': np.array(trajectory),
        'velocity_commands': np.array(velocity_commands) if velocity_commands else np.zeros((1, 3)),
        'goal_position': goal_pos,
        'spawn_position': spawn_pos,
        'obstacle_positions': obstacle_positions,
    }


def convert_results_for_plotting(results):
    """Convert evaluation results to format expected by plotting functions."""
    episode_data = []

    for r in results:
        # Handle trajectory format
        if isinstance(r.get('trajectory'), (np.ndarray, jnp.ndarray)):
            traj = np.asarray(r['trajectory'])
        else:
            traj = np.zeros((1, 2))

        # Handle commands format
        if 'commands' in r:
            cmds = np.asarray(r['commands'])
        elif 'velocity_commands' in r:
            cmds = np.asarray(r['velocity_commands'])
        else:
            cmds = None

        # Handle obstacle positions
        if 'obstacle_positions' in r:
            obs_pos = np.asarray(r['obstacle_positions'])
        else:
            obs_pos = np.zeros((0, 2))

        # Handle goal/spawn positions
        if 'goal_pos' in r:
            goal_pos = np.asarray(r['goal_pos'])
        elif 'goal_position' in r:
            goal_pos = np.asarray(r['goal_position'])
        else:
            goal_pos = np.zeros(2)

        if 'spawn_pos' in r:
            spawn_pos = np.asarray(r['spawn_pos'])
        elif 'spawn_position' in r:
            spawn_pos = np.asarray(r['spawn_position'])
        else:
            spawn_pos = np.zeros(2)

        episode_data.append({
            'trajectory': traj,
            'goal_position': goal_pos,
            'success': bool(r.get('success', 0)),
            'collided': bool(r.get('collided', 0)),
            'fell': bool(r.get('fell', 0)),
            'steps': int(r.get('steps', 0)),
            'initial_distance': float(r.get('initial_distance', 0)),
            'final_distance': float(r.get('final_distance', 0)),
            'spawn_position': spawn_pos,
            'obstacle_positions': obs_pos,
            'velocity_commands': cmds,
            'failure_reason': r.get('failure_reason'),
        })

    return episode_data


def print_summary_box(algorithm, num_episodes, success_rate, collision_rate, timeout_rate,
                      fell_rate, avg_steps, failure_reasons, output_dir):
    """Print formatted summary box like eval_forest_student.py."""
    console.print("\n" + "╔" + "═" * 62 + "╗")
    console.print("║" + "EVALUATION SUMMARY".center(62) + "║")
    console.print("╠" + "═" * 62 + "╣")
    console.print(f"║  Algorithm: {algorithm.upper():<50}║")
    console.print(f"║  Episodes: {num_episodes:<51}║")
    console.print(f"║  Success Rate: {success_rate*100:.2f}%{' ' * 44}║")
    console.print(f"║  Collision Rate: {collision_rate*100:.2f}%{' ' * 42}║")
    console.print(f"║  Timeout Rate: {timeout_rate*100:.2f}%{' ' * 44}║")
    console.print(f"║  Fell Rate: {fell_rate*100:.2f}%{' ' * 47}║")
    console.print(f"║  Avg Steps to Goal: {avg_steps:.0f}{' ' * 40}║")

    if failure_reasons:
        console.print("╠" + "═" * 62 + "╣")
        console.print("║  Failure Breakdown:" + " " * 42 + "║")
        total_failures = sum(failure_reasons.values())
        for reason, count in sorted(failure_reasons.items(), key=lambda x: -x[1]):
            pct = count / total_failures * 100 if total_failures > 0 else 0
            line = f"    - {reason}: {count} ({pct:.1f}%)"
            console.print(f"║{line:<62}║")

    console.print("╚" + "═" * 62 + "╝")
    console.print(f"\nResults saved to: {output_dir}/evaluation_results.json")
    console.print(f"Plots saved to: {output_dir}/plots/")


def main(
    checkpoint_path: str = typer.Argument(..., help="Path to IQL checkpoint"),
    locomotion_checkpoint: str = typer.Option(
        "example_data/locomotion/training/Go1JoystickFlatTerrain_20251013_204628/checkpoints/000100270080",
        "--locomotion", "-l",
        help="Path to locomotion policy checkpoint"
    ),
    num_episodes: int = typer.Option(100, help="Number of evaluation episodes"),
    max_steps: int = typer.Option(3000, help="Maximum steps per episode"),
    seed: int = typer.Option(311, help="Random seed (default 311 for eval, 42 is for training)"),
    parallel: bool = typer.Option(True, "--parallel/--sequential", help="Use parallel (10-100x faster) or sequential"),
    batch_size: int = typer.Option(32, "-B", "--batch-size", help="Batch size for parallel evaluation"),
    room_xdim: float = typer.Option(30.0, "--room-xdim", help="Room X dimension in meters"),
    room_ydim: float = typer.Option(60.0, "--room-ydim", help="Room Y dimension in meters"),
    obstacle_intensity: float = typer.Option(0.04, "--obstacle-intensity", help="Obstacle density (trees/m^2)"),
    max_obstacles: int = typer.Option(600, "--max-obstacles", help="Maximum number of obstacles"),
    output_dir: str = typer.Option(None, "--output-dir", "-o", help="Output directory for results (auto-generated if not specified)"),
    save_results: bool = typer.Option(True, help="Save results to JSON"),
    generate_plots: bool = typer.Option(True, "--plots/--no-plots", help="Generate evaluation plots"),
    num_plot_episodes: int = typer.Option(10, help="Number of individual episodes to plot"),
):
    """Evaluate IQL policy in forest navigation."""
    console.print("[bold blue]IQL Policy Evaluation[/bold blue]")
    console.print(f"Mode: {'PARALLEL' if parallel else 'SEQUENTIAL'}")

    # Load policies
    locomotion_fn, locomotion_params = load_locomotion_policy(locomotion_checkpoint)
    policy_network, policy_params, config = load_iql_policy(checkpoint_path)

    # Create environment with specified room dimensions
    env_config = default_config()
    env_config.goal_config.goal_radius = 0.5  # More realistic success threshold
    env_config.room_config.room_xdim = int(room_xdim)
    env_config.room_config.room_ydim = int(room_ydim)
    env_config.obstacle_config.intensity = obstacle_intensity
    env_config.obstacle_config.max_obstacles = max_obstacles
    env = Go1NavigationForestEnvV5(config=env_config)

    console.print(f"Room size: {int(room_xdim)}x{int(room_ydim)}m, Obstacle intensity: {obstacle_intensity}, Max obstacles: {max_obstacles}")

    # Extract room size for plotting
    room_size = (env_config.room_config.room_xdim, env_config.room_config.room_ydim)
    obstacle_radius = env_config.obstacle_config.shape_config.circle_radius

    # Wrap with hierarchical controller
    env = HierarchicalNavigationWrapper(
        env=env,
        locomotion_apply_fn=locomotion_fn,
        locomotion_params=locomotion_params,
    )

    # Generate episode keys
    console.print(f"\n[yellow]Generating {num_episodes} episode seeds...[/yellow]")
    rng = jax.random.PRNGKey(seed)
    episode_keys = []
    for _ in range(num_episodes):
        rng, episode_rng = jax.random.split(rng)
        episode_keys.append(episode_rng)

    if parallel:
        # ===== PARALLEL EVALUATION =====
        console.print(f"\n[green]Running PARALLEL evaluation ({batch_size} episodes per batch)...[/green]")
        console.print("[dim]First batch takes 2-5 min for JIT compilation, then runs fast.[/dim]\n")

        # Create batched inference function for IQL
        inference_fn = create_iql_batched_inference(policy_network.apply, policy_params)

        # JIT compile reset and step functions
        reset_fn = jax.jit(env.reset)
        step_fn = jax.jit(env.step)

        # Run parallel evaluation in batches
        results = []
        num_batches = (num_episodes + batch_size - 1) // batch_size

        for batch_idx in range(num_batches):
            start_idx = batch_idx * batch_size
            end_idx = min(start_idx + batch_size, num_episodes)
            current_batch_size = end_idx - start_idx

            batch_rngs = jnp.stack(episode_keys[start_idx:end_idx])

            batch_results = run_episodes_parallel(
                student_inference_fn=inference_fn,
                env=env,
                reset_fn=reset_fn,
                step_fn=step_fn,
                rngs=batch_rngs,
                max_steps=max_steps,
                trajectory_mode=False,
            )

            batch_episode_results = extract_episode_results(batch_results)
            results.extend(batch_episode_results)

            if batch_idx == 0:
                console.print("[green]JIT compilation complete! Running remaining batches...[/green]")

            console.print(f"  Batch {batch_idx+1}/{num_batches}: {len(results)}/{num_episodes} episodes")

    else:
        # ===== SEQUENTIAL EVALUATION =====
        console.print(f"\n[yellow]Running SEQUENTIAL evaluation (slower)...[/yellow]")

        results = []

        for i in track(range(num_episodes), description="Evaluating"):
            result = run_episode_sequential(
                env=env,
                policy_network=policy_network,
                policy_params=policy_params,
                max_steps=max_steps,
                seed=seed + i,
            )
            results.append(result)

    # Compute statistics
    successes = sum(1 for r in results if r['success'])
    collisions = sum(1 for r in results if r['collided'])
    timeouts = sum(1 for r in results if r.get('timeout', False))
    fell_count = sum(1 for r in results if r.get('fell', False))

    success_rate = successes / num_episodes
    collision_rate = collisions / num_episodes
    timeout_rate = timeouts / num_episodes
    fell_rate = fell_count / num_episodes

    # Compute average steps for successful episodes
    successful_steps = [r['steps'] for r in results if r['success']]
    avg_steps = np.mean(successful_steps) if successful_steps else 0

    # Failure analysis
    failure_reasons = {}
    initial_distances = []
    final_distances = []

    for r in results:
        initial_distances.append(r.get('initial_distance', 0))
        final_distances.append(r.get('final_distance', 0))

        if not r['success']:
            reason = r.get('failure_reason', 'unknown')
            failure_reasons[reason] = failure_reasons.get(reason, 0) + 1

    # Create output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if output_dir:
        output_path = Path(output_dir)
    else:
        output_path = Path("data/navigation/offline_rl/evaluation") / f"iql_eval_{timestamp}"
    output_path.mkdir(parents=True, exist_ok=True)

    # Generate plots if requested
    if generate_plots and save_results:
        console.print("\n[yellow]Generating evaluation plots...[/yellow]")
        episode_data = convert_results_for_plotting(results)
        generate_all_plots(
            episode_data=episode_data,
            output_dir=output_path,
            room_size=room_size,
            max_steps=max_steps,
            obstacle_radius=obstacle_radius,
            num_individual_episodes=num_plot_episodes,
            random_seed=42,  # Use seed 42 for plot selection (matches PIL Control)
        )

    # Create structured JSON output (matching eval_forest_student.py format)
    if save_results:
        summary = {
            'timestamp': timestamp,
            'algorithm': 'iql',
            'checkpoint': str(checkpoint_path),
            'locomotion_checkpoint': str(locomotion_checkpoint),
            'num_episodes': num_episodes,
            'max_steps': max_steps,
            'parallel': parallel,
            'environment_config': {
                'room_xdim': room_size[0],
                'room_ydim': room_size[1],
                'goal_radius': 0.5,
                'obstacle_radius': obstacle_radius,
            },
            'metrics': {
                'success_rate': round(success_rate * 100, 2),
                'collision_rate': round(collision_rate * 100, 2),
                'timeout_rate': round(timeout_rate * 100, 2),
                'fell_rate': round(fell_rate * 100, 2),
                'avg_steps_to_goal': round(avg_steps, 0) if avg_steps > 0 else None,
                'initial_distance_mean': round(float(np.mean(initial_distances)), 2),
                'final_distance_mean': round(float(np.mean(final_distances)), 2),
            },
            'failure_analysis': {
                'total_failures': num_episodes - successes,
                'reasons': failure_reasons,
            },
        }

        with open(output_path / "evaluation_results.json", 'w') as f:
            json.dump(summary, f, indent=2)

    # Print summary box
    print_summary_box(
        algorithm='iql',
        num_episodes=num_episodes,
        success_rate=success_rate,
        collision_rate=collision_rate,
        timeout_rate=timeout_rate,
        fell_rate=fell_rate,
        avg_steps=avg_steps,
        failure_reasons=failure_reasons,
        output_dir=output_path,
    )

    return success_rate


if __name__ == "__main__":
    typer.run(main)
