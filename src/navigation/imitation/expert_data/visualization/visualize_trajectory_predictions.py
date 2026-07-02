"""
Trajectory Prediction Visualization Tool

Generates diagnostic visualizations showing what trajectory models predict
in various random scenarios without running full episodes.

For each scenario:
- Creates random forest environment with obstacles
- Random robot and goal spawn positions
- Runs single forward pass through trajectory model
- Visualizes: obstacles, robot, goal, predicted trajectory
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
import matplotlib.patches as patches
import typer
from rich.console import Console

# Add project root to path - go up 5 levels: visualization/ -> expert_data/ -> imitation/ -> navigation/ -> src/
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))))

from navigation.envs.go1_navigation_forest_env_v5 import Go1NavigationForestEnvV5, default_config
from navigation.networks.student_policy_network import TrajectoryPolicyNetwork
from navigation.imitation.core.observation_utils import parse_obs_mask, apply_obs_mask, get_mask_description
from orbax import checkpoint as ocp
from typing import Optional, List

console = Console()
app = typer.Typer(help="Visualize trajectory predictions in random scenarios")


def load_trajectory_policy(checkpoint_path, trajectory_horizon=10, trajectory_scale=5.0):
    """Load trajectory prediction policy."""
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_absolute():
        checkpoint_path = checkpoint_path.absolute()

    console.print(f"\n[cyan]Loading trajectory policy from:[/cyan] {checkpoint_path}")

    checkpointer = ocp.PyTreeCheckpointer()
    checkpoint_data = checkpointer.restore(str(checkpoint_path))

    params = checkpoint_data['params']

    # Infer architecture
    dense_layers = sorted([k for k in params['params'].keys() if k.startswith('Dense_')])

    hidden_sizes = []
    for layer_name in dense_layers[:-1]:
        kernel_shape = params['params'][layer_name]['kernel'].shape
        hidden_sizes.append(kernel_shape[1])

    # Infer input dimension from first layer
    input_dim = params['params']['Dense_0']['kernel'].shape[0]

    # Infer horizon from output dimension
    output_layer = dense_layers[-1]
    output_dim = params['params'][output_layer]['kernel'].shape[1]
    inferred_horizon = output_dim // 2

    if inferred_horizon != trajectory_horizon:
        console.print(f"[yellow]⚠️  Using checkpoint horizon: {inferred_horizon}[/yellow]")
        trajectory_horizon = inferred_horizon

    # Recreate network
    network = TrajectoryPolicyNetwork(
        hidden_layer_sizes=tuple(hidden_sizes),
        trajectory_horizon=trajectory_horizon,
        trajectory_scale=trajectory_scale
    )

    num_params = sum(p.size for p in jax.tree_util.tree_leaves(params))

    # Try to load obs_mask from best_info.json
    checkpoint_obs_mask = None
    best_info_path = checkpoint_path / "best_info.json"
    if best_info_path.exists():
        with open(best_info_path, 'r') as f:
            best_info = json.load(f)
        if best_info.get('obs_mask') is not None:
            checkpoint_obs_mask = best_info['obs_mask']

    console.print(f"[green]✓ Trajectory policy loaded[/green]")
    console.print(f"  Layers: {hidden_sizes}")
    console.print(f"  Input dim: {input_dim}")
    console.print(f"  Horizon: {trajectory_horizon} waypoints")
    console.print(f"  Scale: ±{trajectory_scale}m")
    console.print(f"  Parameters: {num_params:,}")
    if 'best_val_loss' in checkpoint_data:
        console.print(f"  Best val loss: {float(checkpoint_data['best_val_loss']):.6f}")
    if checkpoint_obs_mask is not None:
        console.print(f"  Obs mask: {len(checkpoint_obs_mask)}D (from checkpoint)")

    return network, params, trajectory_horizon, trajectory_scale, input_dim, checkpoint_obs_mask


def create_forest_environment(room_xdim: float = 30.0, room_ydim: float = 60.0):
    """Create forest navigation environment with configurable room size."""
    config = default_config()
    config.room_config.room_xdim = int(room_xdim)
    config.room_config.room_ydim = int(room_ydim)
    env = Go1NavigationForestEnvV5(config)
    return env


def plot_scenario(scenario_idx, robot_pos, robot_heading, goal_pos, obstacle_positions,
                  predicted_trajectory, save_path, room_size=(30, 60)):
    """
    Plot single scenario with obstacles, robot, goal, and predicted trajectory.

    Args:
        scenario_idx: Scenario number
        robot_pos: (x, y) robot position
        robot_heading: Robot heading angle in radians
        goal_pos: (x, y) goal position
        obstacle_positions: (N, 2) array of obstacle positions
        predicted_trajectory: (H, 2) array of predicted waypoints in WORLD frame
        save_path: Path to save plot
        room_size: (width, height) of room
    """
    fig, ax = plt.subplots(figsize=(10, 10))

    # Set room bounds
    width, height = room_size
    ax.set_xlim(-width/2, width/2)
    ax.set_ylim(-height/2, height/2)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)

    # Draw room boundary
    room_rect = patches.Rectangle(
        (-width/2, -height/2), width, height,
        linewidth=2, edgecolor='black', facecolor='lightgray', alpha=0.1
    )
    ax.add_patch(room_rect)

    # Draw obstacles (trees) - use actual inflated radius
    obstacle_radius = 0.3  # Visible tree trunk radius
    for obs_pos in obstacle_positions:
        circle = plt.Circle(obs_pos, obstacle_radius, color='green', alpha=0.6, zorder=2)
        ax.add_patch(circle)

    # Draw goal
    ax.plot(goal_pos[0], goal_pos[1], 'r*', markersize=20, label='Goal', zorder=5)
    ax.add_patch(plt.Circle(goal_pos, 0.5, color='red', alpha=0.2, zorder=1))  # Goal radius

    # Draw robot
    ax.plot(robot_pos[0], robot_pos[1], 'bo', markersize=10, label='Robot', zorder=4)

    # Draw robot heading arrow
    arrow_length = 1.0
    dx = arrow_length * np.cos(robot_heading)
    dy = arrow_length * np.sin(robot_heading)
    ax.arrow(robot_pos[0], robot_pos[1], dx, dy,
             head_width=0.3, head_length=0.3, fc='blue', ec='blue', zorder=4)

    # Draw predicted trajectory
    if len(predicted_trajectory) > 0:
        traj = np.array(predicted_trajectory)
        ax.plot(traj[:, 0], traj[:, 1], 'o-', color='orange',
                linewidth=2, markersize=6, label='Predicted Trajectory', zorder=3)

        # Label first few waypoints
        for i in range(min(3, len(traj))):
            ax.text(traj[i, 0] + 0.3, traj[i, 1] + 0.3, f'{i}',
                   fontsize=8, color='orange', weight='bold')

    # Add distance info
    distance_to_goal = np.linalg.norm(np.array(goal_pos) - np.array(robot_pos))
    ax.text(0.02, 0.98, f'Scenario {scenario_idx}\nDistance: {distance_to_goal:.1f}m',
            transform=ax.transAxes, fontsize=10, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_title(f'Trajectory Prediction Visualization - Scenario {scenario_idx}')
    ax.legend(loc='upper right')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


@app.command()
def main(
    student_checkpoint: str = typer.Argument(..., help="Path to trajectory student checkpoint"),
    num_scenarios: int = typer.Option(30, "--num-scenarios", "-n", help="Number of scenarios to generate"),
    seed: int = typer.Option(42, "--seed", help="Random seed"),
    trajectory_horizon: int = typer.Option(10, "--horizon", help="Trajectory horizon (waypoints)"),
    trajectory_scale: float = typer.Option(5.0, "--scale", help="Trajectory scale (meters)"),
    room_xdim: float = typer.Option(30.0, "--room-xdim", help="Room X dimension in meters (evaluation room)"),
    room_ydim: float = typer.Option(60.0, "--room-ydim", help="Room Y dimension in meters (evaluation room)"),
    train_room_xdim: float = typer.Option(30.0, "--train-room-xdim", help="Room X dimension used during training (for observation scaling)"),
    train_room_ydim: float = typer.Option(30.0, "--train-room-ydim", help="Room Y dimension used during training (for observation scaling)"),
    rescale_obs: bool = typer.Option(False, "--rescale-obs/--no-rescale-obs", help="Rescale observations to match training distribution (default: off, use environment's natural normalization)"),
    obs_mask: Optional[str] = typer.Option(None, "--obs-mask", help="Observation mask: '67d', '66d', or explicit indices. Auto-detected from checkpoint if not specified."),
    output_dir: str = typer.Option(None, "--output-dir", "-o", help="Output directory (default: auto-generated)")
):
    """
    Generate trajectory prediction visualizations for random scenarios.

    Creates N random forest scenarios and visualizes what the trajectory model
    predicts for each one, without running full episodes.
    """
    console.print("\n[bold]=" * 70)
    console.print("[bold cyan]Trajectory Prediction Visualization[/bold cyan]")
    console.print("[bold]=" * 70)

    # Setup output directory
    if output_dir:
        output_dir = Path(output_dir)
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = Path("data/navigation/imitation/evaluation/forest/short_horizon") / f"visualization_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)

    console.print(f"\n[cyan]Configuration:[/cyan]")
    console.print(f"  Checkpoint: {student_checkpoint}")
    console.print(f"  Scenarios: {num_scenarios}")
    console.print(f"  Seed: {seed}")
    console.print(f"  Output: {output_dir}")

    # Load trajectory policy
    network, params, horizon, scale, input_dim, checkpoint_obs_mask = load_trajectory_policy(
        student_checkpoint, trajectory_horizon, trajectory_scale
    )

    # Determine obs_mask: CLI > checkpoint > None
    final_obs_mask: Optional[List[int]] = None
    obs_mask_source = None

    if obs_mask is not None:
        final_obs_mask = parse_obs_mask(obs_mask)
        obs_mask_source = "CLI argument"
    elif checkpoint_obs_mask is not None:
        final_obs_mask = checkpoint_obs_mask
        obs_mask_source = "checkpoint"

    if final_obs_mask is not None:
        console.print(f"\n[cyan]Observation mask ({obs_mask_source}):[/cyan]")
        console.print(f"  {get_mask_description(final_obs_mask)}")
        console.print(f"  Input dimension: {len(final_obs_mask)}")

        # Verify mask matches network input dimension
        if len(final_obs_mask) != input_dim:
            console.print(f"[red]ERROR: Obs mask size ({len(final_obs_mask)}) doesn't match network input ({input_dim})[/red]")
            raise ValueError(f"Observation mask size mismatch: {len(final_obs_mask)} vs {input_dim}")

    # Create environment
    console.print(f"\n[cyan]Creating forest environment...[/cyan]")
    env = create_forest_environment(room_xdim=room_xdim, room_ydim=room_ydim)
    console.print(f"[green]✓ Environment created[/green]")
    console.print(f"  Room size: {room_xdim}m × {room_ydim}m")
    # Tree density is ~0.04 trees/m² based on environment defaults
    expected_trees = int(room_xdim * room_ydim * 0.04)
    console.print(f"  Expected obstacles: ~{expected_trees} trees")

    # Compute observation scaling factors (only used if rescale_obs is True)
    import math
    train_diagonal = math.sqrt(train_room_xdim**2 + train_room_ydim**2)
    eval_diagonal = math.sqrt(room_xdim**2 + room_ydim**2)

    if rescale_obs:
        obs_scale_distance = eval_diagonal / train_diagonal  # Scale normalized_distance
        obs_scale_x = room_xdim / train_room_xdim  # Scale normalized_robot_x
        obs_scale_y = room_ydim / train_room_ydim  # Scale normalized_robot_y

        console.print(f"\n[yellow]⚠️  OBSERVATION RESCALING ENABLED:[/yellow]")
        console.print(f"    Training room: {train_room_xdim}m × {train_room_ydim}m (diagonal: {train_diagonal:.1f}m)")
        console.print(f"    Eval room: {room_xdim}m × {room_ydim}m (diagonal: {eval_diagonal:.1f}m)")
        console.print(f"    Scale factors: distance={obs_scale_distance:.2f}x, pos_x={obs_scale_x:.2f}x, pos_y={obs_scale_y:.2f}x")
        console.print(f"    WARNING: Position values may go outside training range [-0.5, 0.5]!")
    else:
        obs_scale_distance = 1.0
        obs_scale_x = 1.0
        obs_scale_y = 1.0

        if abs(eval_diagonal / train_diagonal - 1.0) > 0.01:
            console.print(f"\n[cyan]ℹ️  Using environment's natural normalization (no rescaling):[/cyan]")
            console.print(f"    Training room: {train_room_xdim}m × {train_room_ydim}m")
            console.print(f"    Eval room: {room_xdim}m × {room_ydim}m")
            console.print(f"    Position observations: always in [-0.5, 0.5] (environment normalized)")
            console.print(f"    Distance observations: normalized by eval room diagonal")

    # JIT compile reset for performance (30 resets would be too slow otherwise)
    console.print(f"\n[cyan]JIT compiling environment reset...[/cyan]")
    reset_fn = jax.jit(env.reset)
    console.print(f"[green]✓ JIT compilation complete[/green]")

    # Simple inference function (no JIT needed, only 30 forward passes)
    def inference_fn(obs_np):
        """Run trajectory prediction on numpy observation array."""
        # Convert numpy to JAX array and add batch dimension
        obs = jnp.array(obs_np)

        # Scale observations for generalization to different room sizes
        # Observation format: [goal_dir_x, goal_dir_y, norm_distance, norm_robot_x, norm_robot_y, heading, ...lidar]
        obs = obs.at[2].multiply(obs_scale_distance)  # normalized_distance
        obs = obs.at[3].multiply(obs_scale_x)  # normalized_robot_x
        obs = obs.at[4].multiply(obs_scale_y)  # normalized_robot_y

        # Apply observation mask if specified
        if final_obs_mask is not None:
            obs = obs[jnp.array(final_obs_mask)]

        obs_batch = jnp.expand_dims(obs, axis=0)
        # Get prediction: (1, horizon*2)
        # Note: params is already the right structure from checkpoint
        trajectory_flat = network.apply(params, obs_batch)
        # Remove batch dimension, reshape, and convert to numpy
        trajectory = trajectory_flat[0].reshape(horizon, 2)
        return np.array(trajectory)

    console.print(f"[green]✓ Inference function ready[/green]")

    # Generate scenarios
    console.print(f"\n[bold]=" * 70)
    console.print(f"[bold cyan]Generating {num_scenarios} Scenarios[/bold cyan]")
    console.print(f"[bold]=" * 70)

    rng = jax.random.PRNGKey(seed)
    scenarios_metadata = []

    for i in range(num_scenarios):
        scenario_idx = i + 1

        # Reset environment to get new random scenario
        rng, reset_key = jax.random.split(rng)
        state = reset_fn(reset_key)

        # Extract scenario info and convert JAX arrays to numpy
        robot_pos = np.array(state.data.qpos[:2])
        goal_pos = np.array(state.info['goal_position'])
        obstacle_positions = np.array(state.info['obstacle_positions'])

        # Get robot heading from quaternion in qpos
        # qpos[3:7] contains the quaternion (w, x, y, z)
        quat = np.array(state.data.qpos[3:7])
        robot_heading = float(np.arctan2(2.0 * (quat[0] * quat[3] + quat[1] * quat[2]),
                                          1.0 - 2.0 * (quat[2]**2 + quat[3]**2)))

        # Get LIDAR observation and convert to numpy
        obs_jax = state.obs['state']
        obs_np = np.array(obs_jax)

        # Run trajectory prediction (returns (horizon, 2) numpy array)
        predicted_traj_robot_frame = inference_fn(obs_np)

        # Transform predicted trajectory from robot frame to world frame
        cos_h = np.cos(robot_heading)
        sin_h = np.sin(robot_heading)
        rotation_matrix = np.array([[cos_h, -sin_h], [sin_h, cos_h]])

        predicted_traj_world = []
        for waypoint_robot in predicted_traj_robot_frame:
            waypoint_world = robot_pos + rotation_matrix @ waypoint_robot
            predicted_traj_world.append(waypoint_world)
        predicted_traj_world = np.array(predicted_traj_world)

        # Calculate metrics
        distance_to_goal = np.linalg.norm(goal_pos - robot_pos)

        # Save scenario metadata
        scenario_metadata = {
            'scenario_idx': scenario_idx,
            'robot_position': robot_pos.tolist(),
            'robot_heading': float(robot_heading),
            'goal_position': goal_pos.tolist(),
            'distance_to_goal': float(distance_to_goal),
            'num_obstacles': len(obstacle_positions),
            'predicted_trajectory_robot_frame': predicted_traj_robot_frame.tolist(),
            'predicted_trajectory_world_frame': predicted_traj_world.tolist()
        }
        scenarios_metadata.append(scenario_metadata)

        # Plot and save
        save_path = output_dir / f"scenario_{scenario_idx:03d}.png"
        plot_scenario(
            scenario_idx, robot_pos, robot_heading, goal_pos,
            obstacle_positions, predicted_traj_world, save_path,
            room_size=(room_xdim, room_ydim)
        )

        if scenario_idx % 10 == 0:
            console.print(f"  ✓ Generated {scenario_idx}/{num_scenarios} scenarios")

    # Save metadata
    metadata_path = output_dir / "scenarios_metadata.json"
    with open(metadata_path, 'w') as f:
        json.dump({
            'checkpoint': student_checkpoint,
            'num_scenarios': num_scenarios,
            'seed': seed,
            'trajectory_horizon': horizon,
            'trajectory_scale': scale,
            'room_xdim': room_xdim,
            'room_ydim': room_ydim,
            'train_room_xdim': train_room_xdim,
            'train_room_ydim': train_room_ydim,
            'rescale_obs': rescale_obs,
            'obs_scale_distance': obs_scale_distance,
            'obs_scale_x': obs_scale_x,
            'obs_scale_y': obs_scale_y,
            'obs_mask': final_obs_mask,
            'obs_mask_source': obs_mask_source,
            'scenarios': scenarios_metadata
        }, f, indent=2)

    console.print(f"\n[bold green]✓ Visualization Complete![/bold green]")
    console.print(f"\n[cyan]Output:[/cyan]")
    console.print(f"  Images: {output_dir}/")
    console.print(f"  Metadata: {metadata_path}")
    console.print(f"\n[bold]=" * 70)


if __name__ == "__main__":
    app()
