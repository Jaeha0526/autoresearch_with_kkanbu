"""
Compare Angular Tracking between Baseline and Improved Locomotion Policies.

This script runs the angular tracking investigation on both policies and generates
side-by-side comparison plots.

Usage:
    python compare_angular_tracking.py
"""

import jax
import jax.numpy as jnp
import numpy as np
import sys
import os
from typing import Dict
import matplotlib.pyplot as plt
import argparse

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import navigation.envs as envs
from navigation.envs.hierarchical_navigation_wrapper import HierarchicalNavigationWrapper
from navigation.networks.locomotion_policy_network import LocomotionPolicyNetwork
from orbax import checkpoint as ocp

EPSILON = 1e-6


def load_locomotion_policy(checkpoint_path):
    """Load pretrained locomotion policy."""
    print(f"Loading locomotion policy from: {checkpoint_path}")

    if not os.path.isabs(checkpoint_path):
        checkpoint_path = os.path.abspath(checkpoint_path)

    checkpointer = ocp.PyTreeCheckpointer()
    checkpoint_data = checkpointer.restore(checkpoint_path)

    normalizer_params = checkpoint_data[0]
    policy_params = checkpoint_data[1]

    dense_layers = [k for k in policy_params['params'].keys()
                    if k.startswith('hidden_') or k.startswith('Dense_')]
    dense_layers.sort(key=lambda x: int(x.split('_')[-1]))

    layer_sizes = []
    for layer_name in dense_layers:
        kernel = policy_params['params'][layer_name]['kernel']
        layer_sizes.append(kernel.shape[1])

    policy_network = LocomotionPolicyNetwork(
        layer_sizes=layer_sizes,
        dense_layers=dense_layers
    )

    last_layer_name = dense_layers[-1]
    output_size = policy_params['params'][last_layer_name]['kernel'].shape[1]
    action_size = int(output_size / 2)

    def apply_fn(params, obs):
        if isinstance(obs, dict):
            obs_array = obs['state']
        else:
            obs_array = obs

        mean = normalizer_params['mean']['state']
        summed_var = normalizer_params['summed_variance']['state']
        count = normalizer_params['count']

        normalized_obs = (obs_array - mean) / jnp.sqrt(summed_var / count + EPSILON)
        actions = policy_network.apply({'params': policy_params['params']}, normalized_obs)
        return jnp.tanh(actions[..., :action_size])

    print(f"✓ Locomotion policy loaded (layers: {layer_sizes})")
    return apply_fn, (normalizer_params, policy_params)


def test_command_sequence(env, command: jnp.ndarray, num_steps: int = 100):
    """Test a constant command for multiple steps."""
    rng = jax.random.PRNGKey(42)
    state = env.reset(rng)

    commanded_vels = []
    actual_vels = []
    headings = []

    for step in range(num_steps):
        state = env.step(state, command)
        commanded_vels.append(command)

        # FIXED: Extract [vx, vy, vyaw] correctly
        # qvel[0:3] = [vx, vy, vz] (linear velocity)
        # qvel[3:6] = [wx, wy, wz] (angular velocity)
        # We want [vx, vy, wz] where wz = vyaw
        actual_vel = jnp.array([state.data.qvel[0], state.data.qvel[1], state.data.qvel[5]])
        actual_vels.append(actual_vel)

        # FIXED: Extract yaw angle from quaternion
        # qpos[3:7] = [qw, qx, qy, qz] (orientation quaternion)
        quat = state.data.qpos[3:7]
        yaw = jnp.arctan2(2.0 * (quat[0] * quat[3] + quat[1] * quat[2]),
                          1.0 - 2.0 * (quat[2]**2 + quat[3]**2))
        headings.append(yaw)

    commanded_vels = jnp.array(commanded_vels)
    actual_vels = jnp.array(actual_vels)
    headings = jnp.array(headings)

    # Compute statistics (after warmup of 20 steps)
    warmup = 20
    cmd_mean = jnp.mean(commanded_vels[warmup:], axis=0)
    act_mean = jnp.mean(actual_vels[warmup:], axis=0)

    # Tracking ratios (handle near-zero commands)
    tracking_vx = float(act_mean[0] / (cmd_mean[0] + 1e-6))
    tracking_vy = float(act_mean[1] / (cmd_mean[1] + 1e-6))
    tracking_vyaw = float(act_mean[2] / (cmd_mean[2] + 1e-6))

    # Heading change
    heading_change = float(headings[-1] - headings[0])
    expected_heading_change = float(cmd_mean[2] * num_steps * 0.02)  # dt=0.02

    return {
        'commanded_vels': commanded_vels,
        'actual_vels': actual_vels,
        'headings': headings,
        'tracking_vx': tracking_vx,
        'tracking_vy': tracking_vy,
        'tracking_vyaw': tracking_vyaw,
        'heading_change': heading_change,
        'expected_heading_change': expected_heading_change,
    }


def run_tracking_tests(checkpoint_path):
    """Run all tracking tests for a given locomotion checkpoint."""
    policy_fn, policy_params = load_locomotion_policy(checkpoint_path)

    print("Loading navigation environment...")
    base_env = envs.load("Go1NavigationEnv")

    env = HierarchicalNavigationWrapper(
        env=base_env,
        locomotion_apply_fn=policy_fn,
        locomotion_params=policy_params
    )

    print("JIT-compiling environment functions...")
    reset_fn = jax.jit(env.reset)
    step_fn = jax.jit(env.step)

    class EnvWrapper:
        def __init__(self, env, reset_fn, step_fn):
            self.env = env
            self._reset_fn = reset_fn
            self._step_fn = step_fn

        def reset(self, rng):
            return self._reset_fn(rng)

        def step(self, state, action):
            return self._step_fn(state, action)

    wrapped_env = EnvWrapper(env, reset_fn, step_fn)

    # Test cases
    test_cases = [
        ("Pure rotation: vyaw=0.3", jnp.array([0.0, 0.0, 0.3])),
        ("Pure rotation: vyaw=0.6", jnp.array([0.0, 0.0, 0.6])),
        ("Pure rotation: vyaw=1.0", jnp.array([0.0, 0.0, 1.0])),
        ("Forward + turn: vx=0.5, vyaw=0.5", jnp.array([0.5, 0.0, 0.5])),
        ("Forward + turn: vx=1.0, vyaw=0.5", jnp.array([1.0, 0.0, 0.5])),
        ("Forward + turn: vx=1.0, vyaw=1.0", jnp.array([1.0, 0.0, 1.0])),
        ("Pure forward: vx=1.0", jnp.array([1.0, 0.0, 0.0])),
    ]

    all_results = {}
    for test_name, command in test_cases:
        print(f"Testing: {test_name}")
        results = test_command_sequence(wrapped_env, command, num_steps=100)
        all_results[test_name] = results

    return all_results


def plot_comparison(baseline_results, improved_results, output_path):
    """Create side-by-side comparison visualization."""
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle('Angular Tracking Comparison: Baseline vs Improved Locomotion', fontsize=16)

    test_names = list(baseline_results.keys())

    # Plot 1: Tracking ratios comparison
    ax = axes[0, 0]
    baseline_vyaw_tracking = [r['tracking_vyaw'] for r in baseline_results.values()]
    improved_vyaw_tracking = [r['tracking_vyaw'] for r in improved_results.values()]
    x = np.arange(len(test_names))
    width = 0.35
    ax.bar(x - width/2, baseline_vyaw_tracking, width, label='Baseline', alpha=0.8, color='steelblue')
    ax.bar(x + width/2, improved_vyaw_tracking, width, label='Improved', alpha=0.8, color='darkorange')
    ax.axhline(y=1.0, color='green', linestyle='--', alpha=0.5, label='Perfect')
    ax.set_ylabel('vyaw Tracking Ratio')
    ax.set_title('Angular Velocity Tracking Comparison')
    ax.set_xticks(x)
    ax.set_xticklabels(test_names, rotation=45, ha='right', fontsize=8)
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Plot 2: vx tracking comparison
    ax = axes[0, 1]
    baseline_vx_tracking = [r['tracking_vx'] for r in baseline_results.values()]
    improved_vx_tracking = [r['tracking_vx'] for r in improved_results.values()]
    ax.bar(x - width/2, baseline_vx_tracking, width, label='Baseline', alpha=0.8, color='steelblue')
    ax.bar(x + width/2, improved_vx_tracking, width, label='Improved', alpha=0.8, color='darkorange')
    ax.axhline(y=1.0, color='green', linestyle='--', alpha=0.5)
    ax.set_ylabel('vx Tracking Ratio')
    ax.set_title('Forward Velocity Tracking Comparison')
    ax.set_xticks(x)
    ax.set_xticklabels(test_names, rotation=45, ha='right', fontsize=8)
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Plot 3: Heading change comparison
    ax = axes[0, 2]
    baseline_heading = [r['heading_change'] for r in baseline_results.values()]
    improved_heading = [r['heading_change'] for r in improved_results.values()]
    expected_heading = [r['expected_heading_change'] for r in baseline_results.values()]
    ax.plot(x, expected_heading, 'g--', marker='o', label='Expected', linewidth=2)
    ax.plot(x, baseline_heading, 'o-', label='Baseline', linewidth=2)
    ax.plot(x, improved_heading, 's-', label='Improved', linewidth=2)
    ax.set_ylabel('Heading Change (radians)')
    ax.set_title('Heading Change Comparison')
    ax.set_xticks(x)
    ax.set_xticklabels(test_names, rotation=45, ha='right', fontsize=8)
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Bottom row: velocity time series for vyaw=1.0 test
    test_name = "Pure rotation: vyaw=1.0"

    # Plot 4: Baseline time series
    ax = axes[1, 0]
    steps = np.arange(len(baseline_results[test_name]['actual_vels']))
    ax.plot(steps, baseline_results[test_name]['actual_vels'][:, 0], label='vx')
    ax.plot(steps, baseline_results[test_name]['actual_vels'][:, 1], label='vy')
    ax.plot(steps, baseline_results[test_name]['actual_vels'][:, 2], label='vyaw', linewidth=2)
    ax.set_xlabel('Step')
    ax.set_ylabel('Velocity')
    ax.set_title(f'Baseline: {test_name}')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Plot 5: Improved time series
    ax = axes[1, 1]
    ax.plot(steps, improved_results[test_name]['actual_vels'][:, 0], label='vx')
    ax.plot(steps, improved_results[test_name]['actual_vels'][:, 1], label='vy')
    ax.plot(steps, improved_results[test_name]['actual_vels'][:, 2], label='vyaw', linewidth=2)
    ax.set_xlabel('Step')
    ax.set_ylabel('Velocity')
    ax.set_title(f'Improved: {test_name}')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Plot 6: vyaw direct comparison
    ax = axes[1, 2]
    ax.plot(steps, baseline_results[test_name]['actual_vels'][:, 2], label='Baseline vyaw', linewidth=2)
    ax.plot(steps, improved_results[test_name]['actual_vels'][:, 2], label='Improved vyaw', linewidth=2)
    ax.axhline(y=1.0, color='green', linestyle='--', alpha=0.5, label='Command: vyaw=1.0')
    ax.set_xlabel('Step')
    ax.set_ylabel('Angular Velocity (rad/s)')
    ax.set_title('vyaw Tracking: Baseline vs Improved')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"✓ Comparison plot saved to: {output_path}")


def print_summary_table(baseline_results, improved_results):
    """Print summary comparison table."""
    print("\n" + "="*80)
    print("ANGULAR TRACKING COMPARISON SUMMARY")
    print("="*80)
    print(f"{'Test Name':<40} {'Baseline vyaw':<15} {'Improved vyaw':<15} {'Improvement':<15}")
    print("-"*80)

    for name in baseline_results.keys():
        baseline_vyaw = baseline_results[name]['tracking_vyaw']
        improved_vyaw = improved_results[name]['tracking_vyaw']
        improvement = ((improved_vyaw - baseline_vyaw) / (abs(baseline_vyaw) + 1e-6)) * 100
        print(f"{name:<40} {baseline_vyaw:>13.1%}  {improved_vyaw:>13.1%}  {improvement:>13.1f}%")


def main():
    parser = argparse.ArgumentParser(description="Compare angular tracking between locomotion policies")
    parser.add_argument('--baseline', default="example_data/locomotion/training/Go1JoystickFlatTerrain_20250915_031720/checkpoints/000100270080",
                        help="Path to baseline locomotion checkpoint")
    parser.add_argument('--improved', default="data/locomotion/training/Go1JoystickFlatTerrain_20251013_193040/checkpoints/000038993920",
                        help="Path to improved locomotion checkpoint")
    parser.add_argument('--output', default="data/navigation/angular_tracking_comparison.png",
                        help="Output path for comparison plot")
    args = parser.parse_args()

    print("="*80)
    print("LOCOMOTION ANGULAR TRACKING COMPARISON")
    print("="*80)
    print()

    print("Testing BASELINE locomotion policy...")
    print("-"*80)
    baseline_results = run_tracking_tests(args.baseline)

    print("\n" + "="*80)
    print("Testing IMPROVED locomotion policy...")
    print("-"*80)
    improved_results = run_tracking_tests(args.improved)

    print_summary_table(baseline_results, improved_results)
    plot_comparison(baseline_results, improved_results, args.output)

    print("\n" + "="*80)
    print("COMPARISON COMPLETE")
    print("="*80)
    print(f"Results saved to: {args.output}")


if __name__ == "__main__":
    main()
