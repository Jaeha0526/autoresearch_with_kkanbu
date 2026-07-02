"""
Forest Navigation: Expert Demonstration Collection

Collects expert demonstrations for Privileged Imitation Learning (PIL).
Expert uses A* planning with perfect obstacle positions, student will use LIDAR.
"""

import jax
import jax.numpy as jnp
import sys
import os
import typer

# Add project root to path - go up 5 levels: collect_demos/ -> expert_data/ -> imitation/ -> navigation/ -> src/
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))))

# Import environment registry for V1/V2 support
from navigation.envs import load as load_env, get_default_config
from navigation.envs.hierarchical_navigation_wrapper import HierarchicalNavigationWrapper
from navigation.planning.forest_navigation_expert import ForestNavigationExpert
from navigation.imitation.forest.forest_data_collector import create_forest_data_collector
from navigation.networks.locomotion_policy_network import LocomotionPolicyNetwork
from orbax import checkpoint as ocp

EPSILON = 1e-6

def load_locomotion_policy(checkpoint_path):
    """Load frozen locomotion policy."""
    # Convert to absolute path if necessary (match working script pattern)
    from pathlib import Path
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

def main(
    num_episodes: int = typer.Option(3000, "--num-episodes", "-n", help="Number of episodes to collect"),
    max_steps: int = typer.Option(10000, "--max-steps", help="Maximum steps per episode"),
    output_path: str = typer.Option("data/navigation/demonstrations/forest/expert_3k.hdf5", "--output", "-o", help="Output HDF5 file path"),
    locomotion_checkpoint: str = typer.Option(
        "example_data/locomotion/training/Go1JoystickFlatTerrain_20251013_204628/checkpoints/000100270080",
        "--locomotion-checkpoint", "-l",
        help="Path to locomotion checkpoint"
    ),
    seed: int = typer.Option(42, "--seed", "-s", help="Random seed for episode generation"),
    env_version: str = typer.Option(
        "v1",
        "--env-version", "-v",
        help="Environment version: 'v1' (70D obs) or 'v2' (69D obs, scale-invariant)"
    ),
):
    """Collect expert demonstrations for forest navigation with PIL.

    Environment versions:
        v1: Go1NavigationForestEnv (70D observation)
        v2: Go1NavigationForestEnvV2 (69D observation, scale-invariant)
    """
    print("="*70)
    print("Forest Navigation: Expert Demonstration Collection")
    print("="*70)

    # Determine environment name based on version
    if env_version.lower() == "v2":
        env_name = "Go1NavigationForestEnvV2"
        expected_obs_size = 69  # 5D base + 64D LIDAR
    else:
        env_name = "Go1NavigationForestEnv"
        expected_obs_size = 70  # 6D base + 64D LIDAR

    print(f"\nConfiguration:")
    print(f"  Environment: {env_name}")
    print(f"  Environment version: {env_version}")
    print(f"  Expected obs size: {expected_obs_size}")
    print(f"  Episodes: {num_episodes}")
    print(f"  Max steps: {max_steps}")
    print(f"  Output: {output_path}")
    print(f"  Seed: {seed}")
    print()

    # Create output directory
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # Load locomotion policy
    print("Loading locomotion policy...")
    locomotion_apply_fn, locomotion_params = load_locomotion_policy(locomotion_checkpoint)
    print("✓ Locomotion policy loaded")

    # Create forest environment
    print(f"\nCreating {env_name}...")
    config = get_default_config(env_name)
    base_env = load_env(env_name, config=config)

    env = HierarchicalNavigationWrapper(
        env=base_env,
        locomotion_apply_fn=locomotion_apply_fn,
        locomotion_params=locomotion_params,
        locomotion_obs_size=48,
    )
    print(f"✓ {env_name} created (room: {base_env.room_xdim}m × {base_env.room_ydim}m)")

    # Create forest expert
    print("\nCreating forest expert...")
    expert = ForestNavigationExpert(
        room_xdim=base_env.room_xdim,
        room_ydim=base_env.room_ydim,
        max_speed=1.0,
        max_yaw_rate=1.0,
        lookahead_distance=1.0,
        replan_distance=2.0,
        goal_threshold=0.5,
    )
    print("✓ Forest expert created (A* + Pure Pursuit)")

    # Create data collector
    print("\nCreating data collector...")
    collector = create_forest_data_collector(env, expert)
    print("✓ Forest data collector ready")

    # Collect demonstrations
    print("\nStarting demonstration collection...")
    print(f"This will take ~{num_episodes * 8 / 3600:.1f} hours ({num_episodes} episodes × 8 seconds each)")
    print()

    rng = jax.random.PRNGKey(seed)
    dataset = collector.collect_dataset(
        num_episodes=num_episodes,
        rng=rng,
        save_path=output_path,
        max_steps_per_episode=max_steps
    )

    print("\n" + "="*70)
    print("✓ Demonstration collection complete!")
    print("="*70)
    print(f"\nDataset saved to: {output_path}")
    print(f"Total transitions: {len(dataset['observations']):,}")
    print(f"Observation shape: {dataset['observations'].shape}")
    print(f"Action shape: {dataset['actions'].shape}")
    print()
    print("Next step: Train student policy")
    print("  python src/navigation/scripts/train_forest_student.py")

if __name__ == "__main__":
    typer.run(main)
