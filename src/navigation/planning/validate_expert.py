"""
Validate Pure Pursuit expert achieves high success rate in actual environment.
"""

import jax
import jax.numpy as jnp
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from navigation.planning.pure_pursuit_expert import PurePursuitExpert
import navigation.envs as envs
from navigation.envs.hierarchical_navigation_wrapper import HierarchicalNavigationWrapper
from navigation.networks.locomotion_policy_network import LocomotionPolicyNetwork
from orbax import checkpoint as ocp

EPSILON = 1e-6


def load_locomotion_policy(locomotion_checkpoint):
    """Load pretrained locomotion policy."""
    print(f"Loading locomotion policy from: {locomotion_checkpoint}")

    checkpointer = ocp.PyTreeCheckpointer()
    checkpoint_data = checkpointer.restore(locomotion_checkpoint)

    # Extract components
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
        # Normalize observations
        mean = normalizer_params['mean']['state']
        summed_var = normalizer_params['summed_variance']['state']
        count = normalizer_params['count']
        normalized_obs = (obs - mean) / jnp.sqrt(summed_var / count + EPSILON)

        # Apply policy network
        actions = policy_network.apply(
            {'params': policy_params['params']},
            normalized_obs
        )

        # Take only first N outputs (joint actions) and apply tanh
        return jnp.tanh(actions[..., :action_size])

    print(f"✓ Locomotion policy loaded (layers: {layer_sizes})")
    return apply_fn, (normalizer_params, policy_params)


def extract_privileged_state(state):
    """
    Extract privileged information from environment state.

    Expert has perfect knowledge of:
    - Robot position
    - Robot velocity
    - Robot heading
    - Goal position
    """
    data = state.data  # MJX simulation data (perfect state)
    info = state.info

    # FIXED: Extract yaw from quaternion properly
    # qpos[3:7] = [qw, qx, qy, qz] (orientation quaternion)
    quat = data.qpos[3:7]
    robot_heading = jnp.arctan2(2.0 * (quat[0] * quat[3] + quat[1] * quat[2]),
                                 1.0 - 2.0 * (quat[2]**2 + quat[3]**2))

    return {
        'robot_pos': data.qpos[:2],       # Perfect [x, y]
        'robot_vel': data.qvel[:2],       # Perfect [vx, vy]
        'robot_heading': robot_heading,    # FIXED: Proper yaw from quaternion
        'goal_pos': info['goal_position']  # Known goal
    }


def validate_expert(num_episodes=100, max_steps=500):
    """
    Validate expert achieves high success rate.

    Args:
        num_episodes: Number of episodes to test
        max_steps: Maximum steps per episode

    Returns:
        success_rate: Fraction of episodes where goal was reached
    """
    print("=" * 60)
    print("Validating Pure Pursuit Expert")
    print("=" * 60)

    # Load locomotion policy
    current_dir = os.getcwd()
    # locomotion_checkpoint = f"{current_dir}/example_data/locomotion/training/Go1JoystickFlatTerrain_20250915_031720/checkpoints/000100270080"
    locomotion_checkpoint = f"{current_dir}/data/locomotion/training/Go1JoystickFlatTerrain_20251013_204628/checkpoints/000100270080"
    locomotion_apply_fn, locomotion_params = load_locomotion_policy(locomotion_checkpoint)

    # Create environment
    print("Loading environment...")
    base_env = envs.load("Go1NavigationForestEnvV5")

    # Wrap with hierarchical wrapper
    env = HierarchicalNavigationWrapper(
        env=base_env,
        locomotion_apply_fn=locomotion_apply_fn,
        locomotion_params=locomotion_params
    )
    print("✓ Hierarchical environment ready")

    # Create expert with max locomotion training limits
    expert = PurePursuitExpert(max_speed=1.5, max_yaw_rate=1.2)

    # JIT-compile environment functions for speed
    print("JIT-compiling environment functions...")
    reset_fn = jax.jit(env.reset)
    step_fn = jax.jit(env.step)
    print("✓ JIT compilation setup complete")
    print()

    # Run episodes
    successes = 0
    total_steps = 0
    rng = jax.random.PRNGKey(42)

    print(f"Running {num_episodes} episodes...")
    print("⏳ First episode will take 2-5 minutes for initial JIT compilation...")
    print("   Subsequent episodes will be much faster (~1-2 seconds each).")
    print()

    for episode_idx in range(num_episodes):
        rng, reset_key = jax.random.split(rng)
        state = reset_fn(reset_key)

        if episode_idx == 0:
            print("✓ Initial JIT compilation complete! Episodes will now run quickly.")
            print()

        done = False
        steps = 0

        while not done and steps < max_steps:
            # Extract privileged state for expert
            priv_state = extract_privileged_state(state)

            # Expert computes optimal action
            action = expert.compute_action(**priv_state)

            # Step environment with JIT-compiled function
            state = step_fn(state, action)
            done = state.done
            steps += 1

        # Check if goal was reached
        goal_reached = state.metrics['reward/goal_reached'] > 0.5
        if goal_reached:
            successes += 1

        total_steps += steps

        # Progress
        if (episode_idx + 1) % 10 == 0:
            current_success_rate = successes / (episode_idx + 1)
            print(f"  Episode {episode_idx + 1}/{num_episodes}: "
                  f"Success rate = {current_success_rate:.1%}")

    success_rate = successes / num_episodes
    avg_steps = total_steps / num_episodes

    print("=" * 60)
    print("Validation Results:")
    print(f"  Success rate: {success_rate:.1%}")
    print(f"  Successful episodes: {successes}/{num_episodes}")
    print(f"  Average steps per episode: {avg_steps:.1f}")
    print("=" * 60)

    # Check if meets requirement
    if success_rate >= 0.95:
        print("✓ Expert achieves ≥95% success rate!")
        return success_rate
    else:
        print(f"✗ Expert only achieves {success_rate:.1%} success rate (target: ≥95%)")
        return success_rate


if __name__ == "__main__":
    success_rate = validate_expert(num_episodes=100)
    sys.exit(0 if success_rate >= 0.95 else 1)
