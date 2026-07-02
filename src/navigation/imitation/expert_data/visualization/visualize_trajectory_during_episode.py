#!/usr/bin/env python3
"""
Visualize predicted trajectories during episode execution.

Shows:
- Actual robot path (solid line)
- Predicted trajectory waypoints at regular intervals (arrows/dots)
- Obstacles and goal

This helps understand what the model is "thinking" at each point.
"""

import jax
import jax.numpy as jnp
import numpy as np
import sys
import os
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.collections import LineCollection
import typer

# Add project root to path - go up 5 levels: visualization/ -> expert_data/ -> imitation/ -> navigation/ -> src/
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))))

from navigation.envs.go1_navigation_forest_env_v5 import Go1NavigationForestEnvV5, default_config
from navigation.envs.hierarchical_navigation_wrapper import HierarchicalNavigationWrapper
from navigation.networks.student_policy_network import TrajectoryPolicyNetwork
from navigation.networks.locomotion_policy_network import LocomotionPolicyNetwork
from navigation.imitation.forest.trajectory_to_velocity_wrapper import trajectory_to_velocity
from orbax import checkpoint as ocp

app = typer.Typer(help="Visualize predicted trajectories during episode execution")


def load_trajectory_policy(checkpoint_path: str, horizon: int):
    """Load trained trajectory prediction policy."""
    checkpoint_path = Path(checkpoint_path)
    checkpointer = ocp.PyTreeCheckpointer()
    checkpoint_data = checkpointer.restore(str(checkpoint_path))

    params = checkpoint_data['params']

    # Get network config from checkpoint
    config = checkpoint_data.get('config', {})
    hidden_sizes = config.get('hidden_sizes', [512, 256, 128])
    if isinstance(hidden_sizes, str):
        hidden_sizes = [int(x) for x in hidden_sizes.split(',')]

    network = TrajectoryPolicyNetwork(
        hidden_layer_sizes=hidden_sizes,
        trajectory_horizon=horizon
    )

    return network, params


def load_locomotion_policy(checkpoint_path: str):
    """Load frozen locomotion policy."""
    checkpoint_path = Path(checkpoint_path)
    checkpointer = ocp.PyTreeCheckpointer()
    checkpoint_data = checkpointer.restore(str(checkpoint_path))

    normalizer_params = checkpoint_data[0]
    policy_params = checkpoint_data[1]

    network = LocomotionPolicyNetwork()

    return network, normalizer_params, policy_params


def transform_waypoints_to_world(waypoints: np.ndarray, robot_x: float, robot_y: float, heading: float):
    """
    Transform predicted waypoints from robot frame to world frame.

    Args:
        waypoints: (H, 2) array of (x, y) in robot frame (+x forward, +y left)
        robot_x, robot_y: Robot position in world frame
        heading: Robot heading in radians

    Returns:
        world_waypoints: (H, 2) array of (x, y) in world frame
    """
    cos_h = np.cos(heading)
    sin_h = np.sin(heading)

    world_waypoints = np.zeros_like(waypoints)
    for i in range(len(waypoints)):
        # Rotate from robot frame to world frame
        rx, ry = waypoints[i]
        wx = cos_h * rx - sin_h * ry
        wy = sin_h * rx + cos_h * ry
        # Translate to world position
        world_waypoints[i, 0] = robot_x + wx
        world_waypoints[i, 1] = robot_y + wy

    return world_waypoints


@app.command()
def main(
    student_checkpoint: str = typer.Option(..., help="Path to trained trajectory student checkpoint"),
    locomotion_checkpoint: str = typer.Option(..., help="Path to locomotion policy checkpoint"),
    horizon: int = typer.Option(10, help="Trajectory prediction horizon"),
    max_steps: int = typer.Option(3000, help="Maximum steps per episode"),
    sample_interval: int = typer.Option(100, help="Record predictions every N steps"),
    seed: int = typer.Option(42, help="Random seed"),
    output_path: str = typer.Option(None, help="Output path for the plot"),
    lookahead_index: int = typer.Option(1, help="Which waypoint to track for pure pursuit"),
):
    """Run a single episode and visualize predicted trajectories."""

    print("=" * 60)
    print("Trajectory Prediction Visualization")
    print("=" * 60)
    print(f"Student checkpoint: {student_checkpoint}")
    print(f"Horizon: {horizon}")
    print(f"Sample interval: {sample_interval} steps")
    print()

    # Load policies
    print("Loading trajectory policy...")
    traj_network, traj_params = load_trajectory_policy(student_checkpoint, horizon)

    print("Loading locomotion policy...")
    loco_network, loco_norm_params, loco_policy_params = load_locomotion_policy(locomotion_checkpoint)

    # Create environment
    print("Creating environment...")
    env_config = default_config()
    base_env = Go1NavigationForestEnvV5(config=env_config)
    env = HierarchicalNavigationWrapper(
        base_env=base_env,
        locomotion_network=loco_network,
        locomotion_normalizer_params=loco_norm_params,
        locomotion_policy_params=loco_policy_params,
    )

    # JIT compile inference
    @jax.jit
    def predict_trajectory(params, obs):
        return traj_network.apply(params, obs)

    # Initialize episode
    rng = jax.random.PRNGKey(seed)
    state = env.reset(rng)

    # Storage for visualization
    robot_positions = []
    robot_headings = []
    predicted_trajectories = []  # List of (step, world_waypoints)

    # Extract initial state
    obs = state.obs

    # Get room dimensions for denormalization
    room_xdim = env_config.get('room_xdim', 30.0)
    room_ydim = env_config.get('room_ydim', 60.0)

    print(f"Running episode (max {max_steps} steps)...")

    step = 0
    done = False

    while not done and step < max_steps:
        # Extract robot state from observation
        robot_x_norm = float(obs[3])
        robot_y_norm = float(obs[4])
        heading = float(obs[5])

        # Denormalize position
        robot_x = robot_x_norm * room_xdim
        robot_y = robot_y_norm * room_ydim

        robot_positions.append((robot_x, robot_y))
        robot_headings.append(heading)

        # Predict trajectory
        traj_pred = predict_trajectory(traj_params, obs)
        traj_pred = np.array(traj_pred)

        # Reshape to (H, 2)
        waypoints = traj_pred.reshape(horizon, 2)

        # Record prediction at sample intervals
        if step % sample_interval == 0:
            world_waypoints = transform_waypoints_to_world(waypoints, robot_x, robot_y, heading)
            predicted_trajectories.append((step, robot_x, robot_y, world_waypoints.copy()))

        # Convert trajectory to velocity command
        velocity_cmd = trajectory_to_velocity(
            trajectory=traj_pred,
            lookahead_index=lookahead_index,
            max_speed=1.0,
            max_yaw_rate=1.0
        )

        # Step environment
        state = env.step(state, velocity_cmd)
        obs = state.obs
        done = state.done
        step += 1

    # Get final position
    robot_x_norm = float(obs[3])
    robot_y_norm = float(obs[4])
    robot_x = robot_x_norm * room_xdim
    robot_y = robot_y_norm * room_ydim
    robot_positions.append((robot_x, robot_y))

    # Get goal and obstacles
    goal_x = float(obs[0]) * room_xdim + robot_x  # goal_dir is relative
    goal_y = float(obs[1]) * room_ydim + robot_y
    # Actually goal is stored differently - let me extract from env
    goal_x = float(state.info.get('goal_pos', [0, 0])[0]) if 'goal_pos' in state.info else robot_x
    goal_y = float(state.info.get('goal_pos', [0, 0])[1]) if 'goal_pos' in state.info else robot_y

    # Try to get obstacle positions
    obstacle_positions = []
    if hasattr(base_env, '_obstacle_positions'):
        obstacle_positions = base_env._obstacle_positions

    print(f"Episode completed: {step} steps")
    print(f"Recorded {len(predicted_trajectories)} trajectory predictions")

    # Create visualization
    print("Creating visualization...")
    fig, ax = plt.subplots(1, 1, figsize=(14, 16))

    # Plot obstacles
    obstacle_radius = env_config.get('obstacle_radius', 0.3)
    for ox, oy in obstacle_positions:
        circle = Circle((ox, oy), obstacle_radius, color='rosybrown', alpha=0.6)
        ax.add_patch(circle)

    # Plot actual robot path
    positions = np.array(robot_positions)
    ax.plot(positions[:, 0], positions[:, 1], 'g-', linewidth=2, label='Actual Path', zorder=5)

    # Plot start and end
    ax.scatter(positions[0, 0], positions[0, 1], c='blue', s=200, marker='o', zorder=10, label='Start')
    ax.scatter(positions[-1, 0], positions[-1, 1], c='green', s=200, marker='X', zorder=10, label='End')

    # Plot goal
    ax.scatter(goal_x, goal_y, c='gold', s=300, marker='*', edgecolors='black', zorder=10, label='Goal')

    # Color map for predicted trajectories (time progression)
    cmap = plt.cm.viridis
    n_predictions = len(predicted_trajectories)

    # Plot predicted trajectories at sample points
    for i, (t, rx, ry, waypoints) in enumerate(predicted_trajectories):
        color = cmap(i / max(n_predictions - 1, 1))

        # Plot robot position at this time
        ax.scatter(rx, ry, c=[color], s=80, marker='o', edgecolors='black', linewidth=0.5, zorder=6)

        # Plot predicted waypoints
        ax.plot(waypoints[:, 0], waypoints[:, 1], 'o-', color=color,
                linewidth=1.5, markersize=4, alpha=0.7, zorder=4)

        # Draw arrow from robot to first waypoint
        if len(waypoints) > 0:
            dx = waypoints[0, 0] - rx
            dy = waypoints[0, 1] - ry
            ax.arrow(rx, ry, dx * 0.8, dy * 0.8, head_width=0.3, head_length=0.2,
                    fc=color, ec=color, alpha=0.5, zorder=3)

    # Add colorbar for time
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, step))
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, shrink=0.6, label='Time Step')

    # Labels and formatting
    ax.set_xlabel('X Position (m)', fontsize=12)
    ax.set_ylabel('Y Position (m)', fontsize=12)
    ax.set_title(f'Trajectory Predictions During Episode\nHorizon={horizon}, Steps={step}, Samples every {sample_interval} steps',
                 fontsize=14)
    ax.legend(loc='upper right', fontsize=10)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)

    # Set axis limits based on robot path
    margin = 5
    ax.set_xlim(positions[:, 0].min() - margin, positions[:, 0].max() + margin)
    ax.set_ylim(positions[:, 1].min() - margin, positions[:, 1].max() + margin)

    # Save or show
    if output_path is None:
        output_path = f"trajectory_visualization_h{horizon}_seed{seed}.png"

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Saved: {output_path}")

    plt.close()


if __name__ == "__main__":
    app()
