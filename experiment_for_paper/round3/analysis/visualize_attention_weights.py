"""
Attention Weight Visualization for Hypothesis 2 Testing.

Tests whether the LIDAR attention mechanism degenerates at extreme obstacle density.
Loads the trained PIL Trajectory Attention model, feeds it synthetic observations
simulating different density conditions, and visualizes the resulting attention weights.

Hypothesis: At density 0.16 (4x training density), attention weights become near-uniform
because all LIDAR beams detect close obstacles, collapsing the weighted pooling into
an uninformative average.

Usage (requires GPU node since checkpoint was saved with GPU sharding):
    srun --gres=gpu:1 -p gpu python experiment_for_paper/round3/analysis/visualize_attention_weights.py
    # Or via SLURM batch script
"""

import sys
import os
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

# Add project root to path
project_root = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(project_root / "src"))

import jax
import jax.numpy as jnp
import flax.linen as nn
from orbax import checkpoint as ocp

from navigation.networks.student_policy_network import (
    LIDARAttentionTrajectoryNetwork,
    LIDARAttentionFeatureExtractor,
)


def load_attention_model(checkpoint_path):
    """
    Load the PIL Trajectory Attention model and return network + params.

    Checkpoint format (from BehavioralCloningTrajectoryTrainer):
        {'params': network_params, 'step': int, 'optimizer_state': ...,
         'best_val_loss': float, 'training_history': ...}

    The network_params contain nested Flax parameters for the
    LIDARAttentionTrajectoryNetwork, which includes a sub-module
    'feature_extractor' (LIDARAttentionFeatureExtractor).
    """
    checkpoint_path = Path(checkpoint_path)

    # Read architecture info from best_info.json
    best_info_path = checkpoint_path / "best_info.json"
    with open(best_info_path, 'r') as f:
        checkpoint_info = json.load(f)

    architecture_type = checkpoint_info.get('architecture_type', 'mlp')
    assert architecture_type == 'lidar_attention', (
        f"Expected lidar_attention, got {architecture_type}"
    )

    lidar_hidden_size = checkpoint_info.get('lidar_hidden_size', 64)
    num_attention_heads = checkpoint_info.get('num_attention_heads', 4)
    goal_hidden_sizes = tuple(checkpoint_info.get('goal_hidden_sizes', [64, 64]))
    fusion_hidden_sizes = tuple(checkpoint_info.get('fusion_hidden_sizes', [256, 128]))
    trajectory_horizon = checkpoint_info.get('trajectory_horizon', 10)
    trajectory_scale = checkpoint_info.get('trajectory_scale', 5.0)

    # Load checkpoint
    checkpointer = ocp.PyTreeCheckpointer()
    try:
        checkpoint_data = checkpointer.restore(str(checkpoint_path))
    except ValueError as e:
        if "sharding" in str(e).lower():
            print("  Checkpoint was saved with GPU sharding.")
            print("  Attempting restore with SingleDeviceSharding...")
            try:
                from orbax.checkpoint import ArrayRestoreArgs
                # Try loading with explicit CPU sharding
                checkpoint_data = checkpointer.restore(
                    str(checkpoint_path),
                    restore_args=jax.tree_util.tree_map(
                        lambda _: ArrayRestoreArgs(
                            sharding=jax.sharding.SingleDeviceSharding(
                                jax.devices()[0]
                            )
                        ),
                        None
                    )
                )
            except Exception:
                print("\n  ERROR: This checkpoint requires a GPU node to load.")
                print("  Run via SLURM:")
                print("    srun --gres=gpu:1 -p gpu python "
                      "experiment_for_paper/round3/analysis/"
                      "visualize_attention_weights.py")
                raise
        else:
            raise

    # Extract network params: checkpoint_data['params'] is the Flax param dict
    # The full param tree for apply is {'params': checkpoint_data['params']}
    network_params = checkpoint_data['params']
    full_params = {'params': network_params}

    # Infer goal_dim from the feature extractor's first Dense layer
    # The feature extractor is nested: params['feature_extractor']['Dense_0']
    fe_params = network_params.get('feature_extractor', network_params)
    if 'Dense_0' in fe_params:
        goal_dim = fe_params['Dense_0']['kernel'].shape[0]
    else:
        goal_dim = 5  # V2 default

    # Create the full network
    network = LIDARAttentionTrajectoryNetwork(
        goal_dim=goal_dim,
        num_lidar_beams=64,
        goal_hidden_sizes=goal_hidden_sizes,
        lidar_hidden_size=lidar_hidden_size,
        num_attention_heads=num_attention_heads,
        fusion_hidden_sizes=fusion_hidden_sizes,
        trajectory_horizon=trajectory_horizon,
        trajectory_scale=trajectory_scale,
    )

    # Also create the standalone feature extractor
    extractor = LIDARAttentionFeatureExtractor(
        goal_dim=goal_dim,
        num_lidar_beams=64,
        goal_hidden_sizes=goal_hidden_sizes,
        lidar_hidden_size=lidar_hidden_size,
        num_attention_heads=num_attention_heads,
    )

    print(f"Loaded attention model:")
    print(f"  Goal dim: {goal_dim}")
    print(f"  LIDAR hidden: {lidar_hidden_size}, Heads: {num_attention_heads}")
    print(f"  Goal branch: {goal_hidden_sizes}")
    print(f"  Fusion: {fusion_hidden_sizes}")
    print(f"  Trajectory horizon: {trajectory_horizon}")

    return network, extractor, full_params, goal_dim, checkpoint_info


def create_synthetic_observations(goal_dim, num_beams=64, num_samples=50,
                                  density_regime='training'):
    """
    Create synthetic observations simulating different density conditions.

    LIDAR convention (invert_lidar=True for this model):
    - 1.0 = obstacle at distance 0 (closest)
    - 0.0 = no obstacle within max_range (10m)
    - Value = 1 - (distance / max_range)

    Args:
        goal_dim: Number of goal features (5 for V2)
        num_beams: Number of LIDAR beams (64)
        num_samples: Number of observations per regime
        density_regime: 'sparse' (0.01), 'training' (0.04),
                       'dense' (0.08), 'extreme' (0.16)

    Returns:
        observations: jnp.array of shape (num_samples, goal_dim + num_beams)
        lidar_raw: np.array of shape (num_samples, num_beams) - just the LIDAR part
    """
    rng = np.random.RandomState(42)

    # Goal features: [goal_dir_x, goal_dir_y, dist_near, dist_far, heading]
    goal_features = np.zeros((num_samples, goal_dim), dtype=np.float32)
    angles = rng.uniform(0, 2 * np.pi, num_samples)
    goal_features[:, 0] = np.cos(angles)  # goal_dir_x
    goal_features[:, 1] = np.sin(angles)  # goal_dir_y
    if goal_dim >= 3:
        goal_features[:, 2] = rng.uniform(0.1, 1.0, num_samples)  # dist_near
    if goal_dim >= 4:
        goal_features[:, 3] = rng.uniform(0.1, 1.0, num_samples)  # dist_far
    if goal_dim >= 5:
        goal_features[:, 4] = rng.uniform(-np.pi, np.pi, num_samples)  # heading

    # LIDAR readings based on density regime
    # Inverted convention: 1.0=close, 0.0=far
    lidar = np.zeros((num_samples, num_beams), dtype=np.float32)

    if density_regime == 'sparse':
        # 0.01 density: ~2-5 beams detect obstacles, rest at max range
        for i in range(num_samples):
            n_active = rng.randint(1, 6)
            active_beams = rng.choice(num_beams, n_active, replace=False)
            lidar[i, active_beams] = rng.uniform(0.3, 0.8, n_active)
    elif density_regime == 'training':
        # 0.04 density: ~10-20 beams detect obstacles
        for i in range(num_samples):
            n_active = rng.randint(8, 22)
            active_beams = rng.choice(num_beams, n_active, replace=False)
            lidar[i, active_beams] = rng.uniform(0.2, 0.8, n_active)
    elif density_regime == 'dense':
        # 0.08 density: ~25-45 beams detect obstacles
        for i in range(num_samples):
            n_active = rng.randint(25, 48)
            active_beams = rng.choice(num_beams, n_active, replace=False)
            lidar[i, active_beams] = rng.uniform(0.3, 0.9, n_active)
    elif density_regime == 'extreme':
        # 0.16 density: nearly ALL beams detect close obstacles
        for i in range(num_samples):
            n_active = rng.randint(55, 64)
            active_beams = rng.choice(num_beams, n_active, replace=False)
            lidar[i, active_beams] = rng.uniform(0.5, 0.95, n_active)
            # Remaining beams also see something (further away)
            remaining = np.array([b for b in range(num_beams) if b not in active_beams])
            if len(remaining) > 0:
                lidar[i, remaining] = rng.uniform(0.2, 0.6, len(remaining))

    observations = np.concatenate([goal_features, lidar], axis=1)
    return jnp.array(observations), lidar


def extract_attention_weights(network, full_params, observations, goal_dim):
    """
    Extract the 64-dimensional attention weights from the network.

    Strategy: The LIDARAttentionFeatureExtractor outputs a concatenation of
    [goal_features, lidar_features, attention_weights] where attention_weights
    has shape (batch, 64). We run the feature extractor sub-module with its
    parameters extracted from the full network's param tree.

    The full network (LIDARAttentionTrajectoryNetwork) has params structured as:
        params/feature_extractor/Dense_0/...    (goal branch layer 0)
        params/feature_extractor/Dense_1/...    (goal branch layer 1)
        params/feature_extractor/lidar_proj/... (LIDAR projection)
        params/feature_extractor/pos_proj/...   (positional projection)
        params/feature_extractor/lidar_attention/... (self-attention)
        params/feature_extractor/attn_weights/...    (sigmoid attention)
        params/feature_extractor/lidar_out/...       (output projection)
        params/fusion_0/...
        params/fusion_1/...
        params/trajectory_out/...

    We extract the feature_extractor subtree and apply the standalone extractor.
    """
    # Extract feature extractor params from the full network's param tree
    fe_params_nested = full_params['params']['feature_extractor']
    fe_apply_params = {'params': fe_params_nested}

    # Create standalone feature extractor with matching architecture
    extractor = LIDARAttentionFeatureExtractor(
        goal_dim=goal_dim,
        num_lidar_beams=64,
        goal_hidden_sizes=network.goal_hidden_sizes,
        lidar_hidden_size=network.lidar_hidden_size,
        num_attention_heads=network.num_attention_heads,
    )

    # Run the feature extractor
    # Output shape: (batch, goal_hidden[-1] + lidar_hidden + 64)
    fused = extractor.apply(fe_apply_params, observations)

    # The attention weights are the last 64 values in the fused output
    # fused = [goal_features(64), lidar_features(64), attention_weights(64)]
    goal_out_dim = network.goal_hidden_sizes[-1]
    lidar_out_dim = network.lidar_hidden_size
    attention_start = goal_out_dim + lidar_out_dim
    attention_weights = fused[:, attention_start:]

    assert attention_weights.shape[1] == 64, (
        f"Expected 64 attention weights, got {attention_weights.shape[1]}. "
        f"Fused output dim: {fused.shape[1]}, "
        f"goal_out: {goal_out_dim}, lidar_out: {lidar_out_dim}"
    )

    return np.array(attention_weights)


def plot_attention_comparison(all_weights, all_lidar, output_dir):
    """
    Create comparison plots of attention weights across density regimes.

    Generates:
    1. Polar heatmaps showing mean attention weight per beam
    2. Histograms of attention weight distributions
    3. Attention entropy comparison
    4. LIDAR-attention correlation scatter plots
    """
    regimes = ['sparse', 'training', 'dense', 'extreme']
    regime_labels = [
        'Sparse (0.01)', 'Training (0.04)', 'Dense (0.08)', 'Extreme (0.16)'
    ]
    colors = ['#2196F3', '#4CAF50', '#FF9800', '#F44336']

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ================================================================
    # Figure 1: Main comparison (3x4 grid)
    # ================================================================
    fig = plt.figure(figsize=(24, 18))

    beam_angles = np.linspace(0, 2 * np.pi, 64, endpoint=False)

    # Row 1: Polar attention heatmaps
    for i, (regime, label) in enumerate(zip(regimes, regime_labels)):
        ax = fig.add_subplot(3, 4, i + 1, projection='polar')
        weights = all_weights[regime]
        mean_weights = np.mean(weights, axis=0)

        bars = ax.bar(beam_angles, mean_weights, width=2 * np.pi / 64,
                      alpha=0.7, color=colors[i], edgecolor='black',
                      linewidth=0.5)
        ax.set_title(
            f'{label}\nmean={np.mean(mean_weights):.3f}'
            f'\nstd across beams={np.std(mean_weights):.3f}',
            pad=20, fontsize=11
        )
        ax.set_ylim(0, 1.0)
        ax.set_rticks([0.25, 0.5, 0.75, 1.0])
        ax.set_rgrids([0.25, 0.5, 0.75, 1.0], fontsize=7)

    # Row 2: Distributions and summary statistics
    # 2a: Attention weight histograms
    ax_hist = fig.add_subplot(3, 4, 5)
    for i, (regime, label) in enumerate(zip(regimes, regime_labels)):
        weights = all_weights[regime].flatten()
        ax_hist.hist(weights, bins=50, alpha=0.5, label=label,
                     color=colors[i], density=True)
    ax_hist.set_xlabel('Attention Weight', fontsize=12)
    ax_hist.set_ylabel('Density', fontsize=12)
    ax_hist.set_title('Attention Weight Distribution', fontsize=13)
    ax_hist.legend(fontsize=9)
    ax_hist.set_xlim(0, 1)

    # 2b: Entropy comparison
    ax_entropy = fig.add_subplot(3, 4, 6)
    entropies = {}
    for i, (regime, label) in enumerate(zip(regimes, regime_labels)):
        weights = all_weights[regime]
        # Normalize weights to form a probability distribution per sample
        w_norm = weights / (weights.sum(axis=1, keepdims=True) + 1e-8)
        H = -np.sum(w_norm * np.log(w_norm + 1e-8), axis=1)
        H_max = np.log(64)  # Maximum entropy for 64 beams (uniform)
        H_normalized = H / H_max
        entropies[regime] = H_normalized
        ax_entropy.hist(H_normalized, bins=30, alpha=0.5, label=label,
                        color=colors[i], density=True)
    ax_entropy.set_xlabel('Normalized Entropy (1.0 = uniform)', fontsize=12)
    ax_entropy.set_ylabel('Density', fontsize=12)
    ax_entropy.set_title('Attention Entropy Distribution', fontsize=13)
    ax_entropy.legend(fontsize=9)
    ax_entropy.axvline(x=1.0, color='red', linestyle='--', alpha=0.5)

    # 2c: Sparsity boxplot
    ax_sparsity = fig.add_subplot(3, 4, 7)
    sparsity_data = []
    for regime in regimes:
        weights = all_weights[regime]
        frac_high = np.mean(weights > 0.5, axis=1)
        sparsity_data.append(frac_high)
    bp = ax_sparsity.boxplot(
        sparsity_data, labels=['0.01', '0.04', '0.08', '0.16'],
        patch_artist=True
    )
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.5)
    ax_sparsity.set_xlabel('Obstacle Density', fontsize=12)
    ax_sparsity.set_ylabel('Fraction of Beams with w > 0.5', fontsize=12)
    ax_sparsity.set_title('Attention Sparsity', fontsize=13)

    # 2d: Mean attention vs density
    ax_mean = fig.add_subplot(3, 4, 8)
    densities = [0.01, 0.04, 0.08, 0.16]
    mean_vals = [np.mean(all_weights[r]) for r in regimes]
    std_vals = [np.std(np.mean(all_weights[r], axis=1)) for r in regimes]
    ax_mean.errorbar(densities, mean_vals, yerr=std_vals, marker='o',
                     markersize=8, linewidth=2, capsize=5, color='darkblue')
    ax_mean.set_xlabel('Obstacle Density', fontsize=12)
    ax_mean.set_ylabel('Mean Attention Weight', fontsize=12)
    ax_mean.set_title('Mean Weight vs Density', fontsize=13)
    ax_mean.set_xscale('log')
    ax_mean.set_ylim(0, 1)

    # Row 3: LIDAR-Attention correlation
    for i, (regime, label) in enumerate(zip(regimes, regime_labels)):
        ax_corr = fig.add_subplot(3, 4, 9 + i)
        lidar_vals = all_lidar[regime].flatten()
        attn_vals = all_weights[regime].flatten()
        # Subsample for clarity
        idx = np.random.RandomState(0).choice(
            len(lidar_vals), min(2000, len(lidar_vals)), replace=False
        )
        ax_corr.scatter(lidar_vals[idx], attn_vals[idx], alpha=0.2, s=5,
                        color=colors[i])
        corr = np.corrcoef(lidar_vals, attn_vals)[0, 1]
        ax_corr.set_xlabel('LIDAR Reading (inv.)', fontsize=10)
        ax_corr.set_ylabel('Attention Weight', fontsize=10)
        ax_corr.set_title(f'{label}\nr={corr:.3f}', fontsize=11)
        ax_corr.set_xlim(-0.05, 1.05)
        ax_corr.set_ylim(-0.05, 1.05)

    plt.suptitle(
        'LIDAR Attention Weight Analysis: '
        'Hypothesis 2 (Degeneration at Extreme Density)',
        fontsize=16, fontweight='bold', y=1.01
    )
    plt.tight_layout()
    plt.savefig(output_dir / "attention_weight_analysis.png",
                dpi=150, bbox_inches='tight')
    print(f"Saved main visualization to: {output_dir / 'attention_weight_analysis.png'}")
    plt.close()

    # ================================================================
    # Figure 2: Per-beam attention profiles (individual samples)
    # ================================================================
    fig2, axes = plt.subplots(2, 4, figsize=(20, 10))

    for i, (regime, label) in enumerate(zip(regimes, regime_labels)):
        weights = all_weights[regime]
        lidar_data = all_lidar[regime]

        # Top row: 5 sample attention profiles overlaid
        ax = axes[0, i]
        for j in range(min(8, len(weights))):
            ax.plot(range(64), weights[j], alpha=0.3, linewidth=0.8,
                    color=colors[i])
        ax.plot(range(64), np.mean(weights, axis=0), color='black',
                linewidth=2, label='Mean')
        ax.fill_between(
            range(64),
            np.mean(weights, axis=0) - np.std(weights, axis=0),
            np.mean(weights, axis=0) + np.std(weights, axis=0),
            alpha=0.2, color='gray'
        )
        ax.set_xlabel('Beam Index', fontsize=10)
        ax.set_ylabel('Attention Weight', fontsize=10)
        ax.set_title(f'{label}', fontsize=12)
        ax.set_ylim(0, 1)
        ax.set_xlim(0, 63)

        # Bottom row: mean attention vs mean LIDAR per beam
        ax2 = axes[1, i]
        mean_lidar = np.mean(lidar_data, axis=0)
        mean_attn = np.mean(weights, axis=0)
        ax2.scatter(mean_lidar, mean_attn, s=20, color=colors[i], alpha=0.7)
        # Fit line
        if np.std(mean_lidar) > 1e-6:
            z = np.polyfit(mean_lidar, mean_attn, 1)
            p = np.poly1d(z)
            x_line = np.linspace(mean_lidar.min(), mean_lidar.max(), 100)
            ax2.plot(x_line, p(x_line), '--', color='black', alpha=0.5)
            r = np.corrcoef(mean_lidar, mean_attn)[0, 1]
            ax2.set_title(f'Per-beam correlation: r={r:.3f}', fontsize=11)
        ax2.set_xlabel('Mean LIDAR Reading', fontsize=10)
        ax2.set_ylabel('Mean Attention Weight', fontsize=10)
        ax2.set_xlim(-0.05, 1.05)
        ax2.set_ylim(0, 1)

    fig2.suptitle('Per-Beam Attention Profiles Across Density Regimes',
                  fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_dir / "attention_per_beam_profiles.png",
                dpi=150, bbox_inches='tight')
    print(f"Saved per-beam profiles to: {output_dir / 'attention_per_beam_profiles.png'}")
    plt.close()

    # ================================================================
    # Print summary statistics
    # ================================================================
    print("\n" + "=" * 80)
    print("ATTENTION WEIGHT SUMMARY STATISTICS")
    print("=" * 80)
    print(f"{'Regime':<18} {'Mean':>8} {'Std':>8} {'Min':>8} {'Max':>8} "
          f"{'Entropy':>10} {'High%':>8}")
    print("-" * 75)
    for regime, label in zip(regimes, regime_labels):
        w = all_weights[regime]
        e = np.mean(entropies[regime])
        frac = np.mean(w > 0.5) * 100
        print(f"{label:<18} {np.mean(w):>8.4f} {np.std(w):>8.4f} "
              f"{np.min(w):>8.4f} {np.max(w):>8.4f} {e:>10.4f} {frac:>7.1f}%")

    # Key hypothesis test result
    print("\n" + "-" * 75)
    sparse_entropy = np.mean(entropies['sparse'])
    extreme_entropy = np.mean(entropies['extreme'])
    print(f"HYPOTHESIS 2 TEST:")
    print(f"  Sparse entropy:  {sparse_entropy:.4f}")
    print(f"  Extreme entropy: {extreme_entropy:.4f}")
    print(f"  Entropy increase: {extreme_entropy - sparse_entropy:.4f} "
          f"({(extreme_entropy - sparse_entropy) / sparse_entropy * 100:.1f}%)")
    if extreme_entropy > 0.95:
        print("  RESULT: Attention is near-uniform at extreme density "
              "(entropy > 0.95) -> SUPPORTS Hypothesis 2")
    elif extreme_entropy > sparse_entropy + 0.1:
        print("  RESULT: Attention becomes more uniform at extreme density "
              "-> PARTIALLY SUPPORTS Hypothesis 2")
    else:
        print("  RESULT: Attention remains selective at extreme density "
              "-> DOES NOT SUPPORT Hypothesis 2")

    return entropies


def main():
    checkpoint_path = (
        project_root / "experiment_for_paper" / "round3"
        / "pil_trajectory_attention" / "training"
        / "bc_trajectory_training_20260116_190822" / "checkpoints" / "best"
    )

    print("=" * 60)
    print("ATTENTION WEIGHT VISUALIZATION")
    print("Testing Hypothesis 2: Attention Degeneration at Extreme Density")
    print("=" * 60)
    print(f"Checkpoint: {checkpoint_path}")
    print(f"JAX devices: {jax.devices()}")
    print()

    # Load model
    network, extractor, full_params, goal_dim, ckpt_info = (
        load_attention_model(checkpoint_path)
    )

    # Generate synthetic observations for each density regime
    regimes = ['sparse', 'training', 'dense', 'extreme']
    all_weights = {}
    all_lidar = {}

    for regime in regimes:
        print(f"\nProcessing {regime} density regime...")
        obs, lidar_raw = create_synthetic_observations(
            goal_dim, density_regime=regime, num_samples=50
        )
        print(f"  Observation shape: {obs.shape}")
        print(f"  LIDAR stats: mean={np.mean(lidar_raw):.3f}, "
              f"active_beams={np.mean(np.sum(lidar_raw > 0.1, axis=1)):.1f}/64")

        # Extract attention weights
        weights = extract_attention_weights(network, full_params, obs, goal_dim)
        all_weights[regime] = weights
        all_lidar[regime] = lidar_raw
        print(f"  Attention weights: mean={np.mean(weights):.4f}, "
              f"std={np.std(weights):.4f}, "
              f"range=[{np.min(weights):.4f}, {np.max(weights):.4f}]")

    # Generate plots
    output_dir = project_root / "experiment_for_paper" / "round3" / "analysis" / "attention_weights"
    plot_attention_comparison(all_weights, all_lidar, output_dir)

    # Save raw data
    np.savez(
        output_dir / "attention_weights_by_density.npz",
        sparse=all_weights['sparse'],
        training=all_weights['training'],
        dense=all_weights['dense'],
        extreme=all_weights['extreme'],
        lidar_sparse=all_lidar['sparse'],
        lidar_training=all_lidar['training'],
        lidar_dense=all_lidar['dense'],
        lidar_extreme=all_lidar['extreme'],
    )
    print(f"\nSaved raw data to: {output_dir / 'attention_weights_by_density.npz'}")
    print("\nDone.")


if __name__ == "__main__":
    main()
