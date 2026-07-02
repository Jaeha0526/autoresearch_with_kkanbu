"""
Behavioral Cloning Trainer for Trajectory Prediction.

Trains a student policy via supervised learning to predict future trajectories.
The student learns to map noisy observations to waypoint sequences.

This is nearly identical to bc_trainer.py but expects 'trajectories' field
in the HDF5 dataset instead of 'actions' field.

Supports learning rate scheduling:
- constant: Fixed learning rate
- cosine: Cosine annealing with optional warmup
- linear: Linear decay with optional warmup
- reduce_on_plateau: Reduce LR when validation loss plateaus (adaptive)

Supports early stopping based on relative validation loss improvement.
"""

import os
import json
import functools
import h5py
from datetime import datetime
from pathlib import Path
from typing import Dict, Tuple, Optional, Any, List
import shutil

import jax
import jax.numpy as jnp
import flax.linen as nn
import optax
from flax.training import train_state
from orbax import checkpoint as ocp
from tqdm import tqdm
import matplotlib.pyplot as plt

from navigation.networks.student_policy_network import TrajectoryPolicyNetwork, get_num_parameters
from navigation.imitation.bc_trainer.bc_trainer import create_lr_schedule, ReduceLROnPlateau
from navigation.imitation.bc_trainer.observation_utils import apply_obs_mask, get_mask_description, mask_to_string

# Optional: observation space config for autoresearch integration
try:
    from autoresearch.configs.observation_space import ObsSpaceConfig
except ImportError:
    ObsSpaceConfig = None


class BehavioralCloningTrajectoryTrainer:
    """
    Train trajectory prediction policy via behavioral cloning from expert demonstrations.

    Key Difference from velocity BC:
    - Predicts waypoint sequences (2*H dimensional) instead of velocities (3D)
    - Dataset contains 'trajectories' field instead of 'actions'
    - Loss is MSE over waypoint coordinates instead of velocity components
    """

    def __init__(
        self,
        network: TrajectoryPolicyNetwork,
        dataset_path: str,
        learning_rate: float = 1e-3,
        batch_size: int = 256,
        validation_split: float = 0.1,
        save_dir: str = "data/navigation/imitation/training/forest_trajectory",
        checkpoint_frequency: int = 1000,
        seed: int = 0,
        # LR scheduler parameters
        num_steps: int = 150000,
        lr_schedule: str = "constant",
        warmup_steps: int = 0,
        min_lr_ratio: float = 0.01,
        # ReduceLROnPlateau parameters
        plateau_factor: float = 0.5,
        plateau_patience: int = 5,
        # Early stopping parameters
        patience: int = 20,
        min_improvement: float = 0.001,
        early_stopping: bool = True,
        # Observation masking for ablation studies
        obs_mask: Optional[List[int]] = None,
        # Architecture metadata
        architecture_type: str = "mlp",
        # Observation space config (autoresearch integration)
        obs_space_config: Optional[Any] = None,
        # LIDAR augmentation parameters
        lidar_augment: bool = False,
        lidar_augment_prob: float = 0.3,
        lidar_augment_min_beams: int = 3,
        lidar_augment_max_beams: int = 15,
        goal_dim: int = 2,
        # Auxiliary self-supervised task parameters
        auxiliary_proximity: bool = False,
        auxiliary_weight: float = 0.1,
        # Mixup augmentation
        gradient_penalty: float = 0.0,
        collision_weight: float = 0.0,
        variance_penalty: float = 0.0,
        mixup: bool = False,
        mixup_alpha: float = 0.2,
        # Beam dropout: set random beams to max range (1.0) to simulate sparse obstacles
        beam_dropout: bool = False,
        beam_dropout_prob: float = 0.3,
        beam_dropout_min_beams: int = 5,
        beam_dropout_max_beams: int = 25,
        # Gaussian noise on LIDAR readings
        lidar_noise: bool = False,
        lidar_noise_std: float = 0.02,
        lidar_noise_prob: float = 0.5,
    ):
        """
        Initialize BC trainer for trajectory prediction.

        Args:
            network: Trajectory prediction network (TrajectoryPolicyNetwork)
            dataset_path: Path to HDF5 dataset with trajectory targets
            learning_rate: Adam optimizer learning rate (peak LR if using schedule)
            batch_size: Batch size for gradient updates
            validation_split: Fraction of data for validation
            save_dir: Directory to save checkpoints and plots
            checkpoint_frequency: Save checkpoint every N steps
            seed: Random seed for reproducibility
            num_steps: Total training steps (needed for LR schedule)
            lr_schedule: LR schedule type ("constant", "cosine", "linear", "reduce_on_plateau")
            warmup_steps: Number of warmup steps (0 to disable)
            min_lr_ratio: Minimum LR as fraction of peak LR (for cosine/linear/reduce_on_plateau)
            plateau_factor: Factor to multiply LR by when reducing (for reduce_on_plateau)
            plateau_patience: Evaluations without improvement before reducing LR (for reduce_on_plateau)
            patience: Number of evaluations without improvement before early stopping
            min_improvement: Minimum relative improvement threshold (e.g., 0.001 = 0.1%)
            early_stopping: Whether to enable early stopping
            obs_mask: Optional list of observation indices to keep (for ablation studies).
                      If None, all observations are used. E.g., [0,1,5,6,...,69] for 67D.
            architecture_type: Type of network architecture ("mlp" or "lidar_attention")
            obs_space_config: Optional ObsSpaceConfig from autoresearch module. When provided,
                its dimensions are used for network initialization and metadata logging.
            auxiliary_proximity: Enable auxiliary self-supervised task to predict min LIDAR distance.
            auxiliary_weight: Weight of auxiliary proximity loss relative to BC loss.
        """
        self.network = network
        self.architecture_type = architecture_type
        self.obs_space_config = obs_space_config
        self.dataset_path = dataset_path
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.validation_split = validation_split
        self.checkpoint_frequency = checkpoint_frequency
        self.seed = seed

        # LR scheduler config
        self.num_steps = num_steps
        self.lr_schedule_type = lr_schedule
        self.warmup_steps = warmup_steps
        self.min_lr_ratio = min_lr_ratio
        self.plateau_factor = plateau_factor
        self.plateau_patience = plateau_patience

        # Early stopping config
        self.patience = patience
        self.min_improvement = min_improvement
        self.early_stopping = early_stopping
        self.patience_counter = 0
        self.stopped_early = False
        self.stopped_at_step = None

        # Observation masking config
        self.obs_mask = obs_mask

        # Auxiliary proximity task config
        self.auxiliary_proximity = auxiliary_proximity
        self.auxiliary_weight = auxiliary_weight

        # Gradient penalty (smoothness regularization)
        self.gradient_penalty = gradient_penalty

        # Collision weighting
        self.collision_weight = collision_weight

        # Variance penalty (IRM-inspired)
        self.variance_penalty = variance_penalty

        # Mixup config
        self.mixup = mixup
        self.mixup_alpha = mixup_alpha

        # LIDAR augmentation config
        self.lidar_augment = lidar_augment
        self.lidar_augment_prob = lidar_augment_prob
        self.lidar_augment_min_beams = lidar_augment_min_beams
        self.lidar_augment_max_beams = lidar_augment_max_beams
        self.goal_dim = goal_dim

        # Beam dropout config
        self.beam_dropout = beam_dropout
        self.beam_dropout_prob = beam_dropout_prob
        self.beam_dropout_min_beams = beam_dropout_min_beams
        self.beam_dropout_max_beams = beam_dropout_max_beams

        # Gaussian noise config
        self.lidar_noise = lidar_noise
        self.lidar_noise_std = lidar_noise_std
        self.lidar_noise_prob = lidar_noise_prob

        # Initialize PRNG
        self.rng = jax.random.PRNGKey(seed)

        # Load dataset
        print("=" * 60)
        print("Loading Expert Trajectory Demonstrations")
        print("=" * 60)
        self.train_data, self.val_data = self._load_and_split_dataset()

        # Initialize network parameters
        print("\n" + "=" * 60)
        print("Initializing Trajectory Prediction Network")
        print("=" * 60)
        self.rng, init_key = jax.random.split(self.rng)
        dummy_obs = jnp.zeros((1, self.train_data['observations'].shape[1]))
        params = network.init(init_key, dummy_obs)

        num_params = get_num_parameters(params)
        print(f"Network parameters: {num_params:,}")
        if self.architecture_type == "lidar_attention":
            print(f"Architecture: LIDAR Attention")
            print(f"  Goal branch: {network.goal_hidden_sizes}")
            print(f"  LIDAR branch: {network.lidar_hidden_size}D, {network.num_attention_heads} heads")
            print(f"  Fusion: {network.fusion_hidden_sizes}")
        elif hasattr(network, 'hidden_layer_sizes'):
            print(f"Architecture: {network.hidden_layer_sizes}")
        else:
            print(f"Architecture: {self.architecture_type}")
        print(f"Trajectory horizon: {network.trajectory_horizon} waypoints")
        print(f"Output dimension: {2 * network.trajectory_horizon}")

        # Initialize auxiliary proximity head if enabled
        self.aux_head = None
        self.aux_params = None
        if self.auxiliary_proximity:
            class AuxProximityHead(nn.Module):
                @nn.compact
                def __call__(self, x):
                    x = nn.Dense(32)(x)
                    x = nn.relu(x)
                    x = nn.Dense(1)(x)
                    return nn.sigmoid(x)  # Output in [0, 1] to match LIDAR range

            self.aux_head = AuxProximityHead()
            self.rng, aux_key = jax.random.split(self.rng)
            # Aux head takes trajectory output (2*horizon dims), not raw obs
            traj_dim = 2 * network.trajectory_horizon
            dummy_traj = jnp.zeros((1, traj_dim))
            self.aux_params = self.aux_head.init(aux_key, dummy_traj)
            aux_num_params = get_num_parameters(self.aux_params)
            print(f"Auxiliary proximity head parameters: {aux_num_params:,}")

        # Store warmup config for plateau scheduler
        self.warmup_steps = warmup_steps
        self.peak_lr = learning_rate

        # Initialize ReduceLROnPlateau scheduler (if using)
        self.plateau_scheduler = None
        if lr_schedule == "reduce_on_plateau":
            min_lr = learning_rate * min_lr_ratio
            self.plateau_scheduler = ReduceLROnPlateau(
                initial_lr=learning_rate,
                factor=plateau_factor,
                patience=plateau_patience,
                min_lr=min_lr,
                min_improvement=min_improvement,
            )
            # For reduce_on_plateau with warmup, start with warmup schedule
            # After warmup completes, we manually control LR via plateau scheduler
            if warmup_steps > 0:
                # Create warmup schedule that ramps from 0 to peak LR
                self.lr_schedule_fn = optax.linear_schedule(
                    init_value=0.0,
                    end_value=learning_rate,
                    transition_steps=warmup_steps,
                )
            else:
                self.lr_schedule_fn = optax.constant_schedule(learning_rate)

            print(f"\nLearning rate schedule: reduce_on_plateau")
            print(f"  Initial LR: {learning_rate}")
            if warmup_steps > 0:
                print(f"  Warmup steps: {warmup_steps}")
            print(f"  Factor: {plateau_factor} (multiply LR by this when reducing)")
            print(f"  Patience: {plateau_patience} evaluations")
            print(f"  Min LR: {min_lr:.2e}")
        else:
            # Create standard learning rate schedule
            self.lr_schedule_fn = create_lr_schedule(
                learning_rate=learning_rate,
                num_steps=num_steps,
                schedule_type=lr_schedule,
                warmup_steps=warmup_steps,
                min_lr_ratio=min_lr_ratio,
            )

            # Print LR schedule info
            print(f"\nLearning rate schedule: {lr_schedule}")
            print(f"  Peak LR: {learning_rate}")
            if warmup_steps > 0:
                print(f"  Warmup steps: {warmup_steps}")
            if lr_schedule != "constant":
                print(f"  Min LR ratio: {min_lr_ratio} (min_lr={learning_rate * min_lr_ratio:.2e})")

        # Create optimizer with schedule
        optimizer = optax.adam(self.lr_schedule_fn)

        # Create training state
        self.state = train_state.TrainState.create(
            apply_fn=network.apply,
            params=params,
            tx=optimizer
        )

        # Training metrics
        self.training_history = {
            'step': [],
            'train_loss': [],
            'val_loss': [],
            'learning_rate': [],
        }
        if self.auxiliary_proximity:
            self.training_history['aux_loss'] = []

        self.best_val_loss = float('inf')
        self.best_step = 0

        # Set up save directory (convert to absolute path)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        save_dir_path = Path(save_dir)
        if not save_dir_path.is_absolute():
            save_dir_path = save_dir_path.absolute()

        self.save_dir = save_dir_path / f"bc_trajectory_training_{timestamp}"
        self.checkpoints_dir = self.save_dir / "checkpoints"
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)

        if self.lidar_augment:
            print(f"\n  LIDAR augmentation: ON (prob={self.lidar_augment_prob}, beams={self.lidar_augment_min_beams}-{self.lidar_augment_max_beams}, goal_dim={self.goal_dim})")
        if self.auxiliary_proximity:
            print(f"  Auxiliary proximity task: ON (weight={self.auxiliary_weight})")

        print(f"\nCheckpoints will be saved to: {self.checkpoints_dir}")
        print("=" * 60)

    def _load_and_split_dataset(self) -> Tuple[Dict, Dict]:
        """
        Load HDF5 dataset with trajectory targets and split into train/validation.

        Returns:
            train_data: Training observations and trajectories
            val_data: Validation observations and trajectories
        """
        with h5py.File(self.dataset_path, 'r') as f:
            observations = jnp.array(f['observations'][:])
            trajectories = jnp.array(f['trajectories'][:])  # Key difference: 'trajectories' not 'actions'
            episode_starts = jnp.array(f['episode_starts'][:])

        print(f"Loaded dataset from: {self.dataset_path}")
        print(f"  Total transitions: {len(observations):,}")
        print(f"  Total episodes: {len(episode_starts) - 1}")
        print(f"  Original observation shape: {observations.shape}")

        # Apply observation mask if specified
        if self.obs_mask is not None:
            original_dim = observations.shape[1]
            observations = apply_obs_mask(observations, self.obs_mask)
            print(f"  Observation mask applied: {original_dim}D -> {observations.shape[1]}D")
            print(f"    Mask: {get_mask_description(self.obs_mask)}")
        else:
            print(f"  Observation shape: {observations.shape}")

        print(f"  Trajectory shape: {trajectories.shape}")

        # Split into train/val
        num_samples = len(observations)
        num_val = int(num_samples * self.validation_split)
        num_train = num_samples - num_val

        # Shuffle indices
        self.rng, shuffle_key = jax.random.split(self.rng)
        indices = jax.random.permutation(shuffle_key, num_samples)

        train_indices = indices[:num_train]
        val_indices = indices[num_train:]

        train_data = {
            'observations': observations[train_indices],
            'trajectories': trajectories[train_indices]
        }

        val_data = {
            'observations': observations[val_indices],
            'trajectories': trajectories[val_indices]
        }

        print(f"\nDataset split:")
        print(f"  Training samples: {num_train:,} ({(1-self.validation_split)*100:.0f}%)")
        print(f"  Validation samples: {num_val:,} ({self.validation_split*100:.0f}%)")

        return train_data, val_data

    def _compute_loss(self, observations, trajectories):
        """
        Compute MSE loss between predicted and target trajectories.

        Args:
            observations: Batch of observations
            trajectories: Batch of target trajectories

        Returns:
            loss: Mean squared error over waypoint coordinates
        """
        pred_trajectories = self.state.apply_fn(self.state.params, observations)
        mse = jnp.mean((pred_trajectories - trajectories) ** 2)
        return mse

    @staticmethod
    @functools.partial(jax.jit, static_argnums=(5,))
    def _train_step(state, observations, trajectories, variance_penalty=0.0, collision_weight=0.0, goal_dim=2):
        """
        Single training step with optional collision weighting and variance penalty.
        """
        def loss_fn(params):
            pred_trajectories = state.apply_fn(params, observations)
            per_sample_loss = jnp.mean((pred_trajectories - trajectories) ** 2, axis=-1)

            # Collision weighting: upweight samples near obstacles
            # Always compute both paths (JAX-compatible, no Python if on traced values)
            lidar = observations[:, goal_dim:]
            min_lidar = jnp.min(lidar, axis=-1)
            weights = 1.0 + collision_weight * (1.0 - min_lidar)
            weighted_loss = jnp.mean(per_sample_loss * weights) / jnp.mean(weights)
            unweighted_loss = jnp.mean(per_sample_loss)
            # When collision_weight=0, weights=1.0 so both are equal anyway
            mean_loss = jnp.where(collision_weight > 0, weighted_loss, unweighted_loss)

            # IRM-inspired: penalize variance of per-sample losses
            var_loss = jnp.var(per_sample_loss) * variance_penalty
            return mean_loss + var_loss

        loss, grads = jax.value_and_grad(loss_fn)(state.params)
        new_state = state.apply_gradients(grads=grads)

        return new_state, loss

    @staticmethod
    @functools.partial(jax.jit, static_argnums=(5,))
    def _train_step_with_aux(state, observations, trajectories, aux_params, aux_weight, goal_dim):
        """
        Single training step with auxiliary proximity prediction task.

        The auxiliary task predicts the minimum LIDAR distance from the observations,
        providing a self-supervised signal that encourages obstacle-aware representations.

        Args:
            state: Training state (params, optimizer state)
            observations: Batch of observations
            trajectories: Batch of target trajectories
            aux_params: Parameters for auxiliary proximity head
            aux_apply: Apply function for auxiliary proximity head
            aux_weight: Weight of auxiliary loss relative to BC loss
            goal_dim: Number of goal dimensions (prefix of observation vector)

        Returns:
            new_state: Updated training state
            total_loss: Combined BC + auxiliary loss
            bc_loss: BC loss component
            aux_loss: Auxiliary proximity loss component
        """
        def loss_fn(params):
            # Main BC loss
            pred_trajectories = state.apply_fn(params, observations)
            bc_loss = jnp.mean((pred_trajectories - trajectories) ** 2)

            # Auxiliary loss: predict min LIDAR distance from trajectory features
            # The target is self-supervised: min of input LIDAR beams
            lidar = observations[:, goal_dim:]
            target_min_dist = jnp.min(lidar, axis=-1, keepdims=True)

            # Predict from trajectory output using simple linear probe (no aux_apply needed)
            # aux_params has structure: {'params': {'Dense_0': {'kernel', 'bias'}, 'Dense_1': {'kernel', 'bias'}}}
            ap = aux_params['params']
            h = jnp.dot(pred_trajectories, ap['Dense_0']['kernel']) + ap['Dense_0']['bias']
            h = nn.relu(h)
            pred_min_dist = jax.nn.sigmoid(jnp.dot(h, ap['Dense_1']['kernel']) + ap['Dense_1']['bias'])
            aux_loss = jnp.mean((pred_min_dist - target_min_dist) ** 2)

            total_loss = bc_loss + aux_weight * aux_loss
            return total_loss, (bc_loss, aux_loss)

        (total_loss, (bc_loss, aux_loss)), grads = jax.value_and_grad(loss_fn, has_aux=True)(state.params)
        new_state = state.apply_gradients(grads=grads)

        return new_state, total_loss, bc_loss, aux_loss

    def _augment_lidar(self, observations: jnp.ndarray, rng_key: jnp.ndarray) -> jnp.ndarray:
        """Add synthetic obstacles to LIDAR readings to simulate denser environments.

        For each sample (with probability lidar_augment_prob):
        - Pick random subset of LIDAR beams (3-15 beams)
        - Set them to random low values (0.0-0.3, simulating nearby obstacles)
        - This simulates having more obstacles in the environment
        """
        batch_size = observations.shape[0]
        goal_dim = self.goal_dim

        # Split keys for each operation
        rng1, rng2, rng3, rng4 = jax.random.split(rng_key, 4)

        # Decide which samples to augment
        augment_mask = jax.random.uniform(rng1, (batch_size,)) < self.lidar_augment_prob

        # For each sample, create random LIDAR perturbation
        num_lidar = observations.shape[1] - goal_dim

        # Random number of beams to perturb (uniform between min and max)
        num_perturb = jax.random.randint(rng2, (batch_size,),
                                         self.lidar_augment_min_beams,
                                         self.lidar_augment_max_beams + 1)

        # Create perturbation: random beam indices get low values
        beam_probs = jax.random.uniform(rng3, (batch_size, num_lidar))
        # Threshold to select which beams to perturb (lower = more likely selected)
        thresholds = num_perturb[:, None] / num_lidar
        perturb_mask = beam_probs < thresholds

        # Random low values for "synthetic obstacles" (close = low value in normalized LIDAR)
        synthetic_values = jax.random.uniform(rng4, (batch_size, num_lidar)) * 0.3

        # Apply: where perturb_mask is True, use minimum of original and synthetic
        lidar = observations[:, goal_dim:]
        perturbed_lidar = jnp.where(perturb_mask, jnp.minimum(lidar, synthetic_values), lidar)

        # Only apply to augmented samples
        augmented_lidar = jnp.where(augment_mask[:, None], perturbed_lidar, lidar)

        # Reconstruct full observation
        return jnp.concatenate([observations[:, :goal_dim], augmented_lidar], axis=1)

    def _beam_dropout(self, observations: jnp.ndarray, rng_key: jnp.ndarray) -> jnp.ndarray:
        """Set random LIDAR beams to max range (1.0) to simulate sparser environments.

        The opposite of LIDAR augmentation: instead of ADDING synthetic obstacles,
        REMOVE obstacle detections by setting beams to max range. This forces the
        network to navigate with incomplete LIDAR information, improving robustness
        when few beams detect obstacles (e.g., at low density or in open areas).
        """
        batch_size = observations.shape[0]
        goal_dim = self.goal_dim
        rng1, rng2, rng3 = jax.random.split(rng_key, 3)

        # Decide which samples to dropout
        dropout_mask = jax.random.uniform(rng1, (batch_size,)) < self.beam_dropout_prob
        num_lidar = observations.shape[1] - goal_dim

        # Random number of beams to drop
        num_drop = jax.random.randint(rng2, (batch_size,),
                                       self.beam_dropout_min_beams,
                                       self.beam_dropout_max_beams + 1)

        # Select beams to drop
        beam_probs = jax.random.uniform(rng3, (batch_size, num_lidar))
        thresholds = num_drop[:, None] / num_lidar
        drop_beam_mask = beam_probs < thresholds

        # Set dropped beams to max range (1.0 in normalized space)
        lidar = observations[:, goal_dim:]
        dropped_lidar = jnp.where(drop_beam_mask, 1.0, lidar)

        # Only apply to selected samples
        final_lidar = jnp.where(dropout_mask[:, None], dropped_lidar, lidar)

        return jnp.concatenate([observations[:, :goal_dim], final_lidar], axis=1)

    def _lidar_noise(self, observations: jnp.ndarray, rng_key: jnp.ndarray) -> jnp.ndarray:
        """Add Gaussian noise to LIDAR readings to simulate measurement uncertainty."""
        batch_size = observations.shape[0]
        goal_dim = self.goal_dim
        rng1, rng2 = jax.random.split(rng_key)

        noise_mask = jax.random.uniform(rng1, (batch_size,)) < self.lidar_noise_prob
        lidar = observations[:, goal_dim:]
        noise = jax.random.normal(rng2, lidar.shape) * self.lidar_noise_std
        noisy_lidar = jnp.clip(lidar + noise, 0.0, 1.0)
        final_lidar = jnp.where(noise_mask[:, None], noisy_lidar, lidar)
        return jnp.concatenate([observations[:, :goal_dim], final_lidar], axis=1)

    def _get_batch(self, data: Dict, batch_size: int) -> Tuple[jnp.ndarray, jnp.ndarray]:
        """
        Sample random batch from dataset.

        Args:
            data: Dictionary with 'observations' and 'trajectories'
            batch_size: Number of samples to return

        Returns:
            observations: Batch of observations
            trajectories: Batch of trajectories
        """
        self.rng, batch_key = jax.random.split(self.rng)
        num_samples = len(data['observations'])
        indices = jax.random.choice(batch_key, num_samples, shape=(batch_size,), replace=False)

        obs = data['observations'][indices]
        traj = data['trajectories'][indices]
        if self.lidar_augment:
            self.rng, aug_key = jax.random.split(self.rng)
            obs = self._augment_lidar(obs, aug_key)
        if self.beam_dropout:
            self.rng, drop_key = jax.random.split(self.rng)
            obs = self._beam_dropout(obs, drop_key)
        if self.lidar_noise:
            self.rng, noise_key = jax.random.split(self.rng)
            obs = self._lidar_noise(obs, noise_key)
        if self.mixup:
            # Mixup: interpolate between pairs of samples
            self.rng, mix_key1, mix_key2 = jax.random.split(self.rng, 3)
            lam = jax.random.beta(mix_key1, self.mixup_alpha, self.mixup_alpha, shape=(batch_size, 1))
            perm = jax.random.permutation(mix_key2, batch_size)
            obs = lam * obs + (1 - lam) * obs[perm]
            traj = lam * traj + (1 - lam) * traj[perm]
        return obs, traj

    def _evaluate(self, data: Dict) -> float:
        """
        Evaluate current policy on dataset.

        Args:
            data: Dictionary with 'observations' and 'trajectories'

        Returns:
            loss: Mean squared error on full dataset
        """
        # Evaluate on full dataset (or batched if too large)
        num_samples = len(data['observations'])

        if num_samples > 10000:
            # Batch evaluation for large datasets
            total_loss = 0.0
            num_batches = (num_samples + self.batch_size - 1) // self.batch_size

            for i in range(num_batches):
                start_idx = i * self.batch_size
                end_idx = min((i + 1) * self.batch_size, num_samples)

                obs_batch = data['observations'][start_idx:end_idx]
                traj_batch = data['trajectories'][start_idx:end_idx]

                batch_loss = self._compute_loss(obs_batch, traj_batch)
                total_loss += batch_loss * (end_idx - start_idx)

            return total_loss / num_samples
        else:
            # Single pass for small datasets
            return self._compute_loss(
                data['observations'],
                data['trajectories']
            )

    def _evaluate_sampled(self, data: Dict, max_samples: int = 50000) -> float:
        """
        Evaluate on random subset of data for faster evaluation on large datasets.

        Args:
            data: Dictionary with 'observations' and 'trajectories'
            max_samples: Maximum number of samples to evaluate on

        Returns:
            loss: Mean squared error on sampled subset
        """
        num_samples = len(data['observations'])

        if num_samples <= max_samples:
            # Dataset is small enough, evaluate on full set
            return self._evaluate(data)

        # Sample random subset
        self.rng, sample_key = jax.random.split(self.rng)
        indices = jax.random.choice(sample_key, num_samples, shape=(max_samples,), replace=False)

        sampled_obs = data['observations'][indices]
        sampled_trajectories = data['trajectories'][indices]

        # Batch evaluation to avoid OOM with large attention models
        eval_batch_size = self.batch_size
        total_loss = 0.0
        for i in range(0, max_samples, eval_batch_size):
            end_idx = min(i + eval_batch_size, max_samples)
            batch_loss = self._compute_loss(
                sampled_obs[i:end_idx],
                sampled_trajectories[i:end_idx]
            )
            total_loss += batch_loss * (end_idx - i)

        return total_loss / max_samples

    def _get_current_lr(self, step: int) -> float:
        """Get the current learning rate for a given step."""
        if self.plateau_scheduler is not None:
            # During warmup phase, use warmup schedule
            if step < self.warmup_steps:
                return float(self.lr_schedule_fn(step))
            # After warmup, use plateau scheduler's LR
            return self.plateau_scheduler.get_lr()
        return float(self.lr_schedule_fn(step))

    def _update_optimizer_lr(self, new_lr: float):
        """
        Update optimizer with new learning rate.

        This creates a new optimizer with a constant schedule at the new LR
        and reinitializes the optimizer state. Used by ReduceLROnPlateau.

        Args:
            new_lr: New learning rate to use
        """
        # Create new optimizer with constant schedule at new LR
        new_schedule = optax.constant_schedule(new_lr)
        new_optimizer = optax.adam(new_schedule)

        # Reinitialize optimizer state with current params
        new_opt_state = new_optimizer.init(self.state.params)

        # Update training state with new optimizer
        self.state = train_state.TrainState(
            step=self.state.step,
            apply_fn=self.state.apply_fn,
            params=self.state.params,
            tx=new_optimizer,
            opt_state=new_opt_state,
        )

    def train(self, num_steps: int, eval_frequency: int = 100) -> train_state.TrainState:
        """
        Train trajectory prediction policy via behavioral cloning.

        Args:
            num_steps: Number of gradient steps
            eval_frequency: Evaluate on validation set every N steps

        Returns:
            final_state: Trained model state
        """
        print("\n" + "=" * 60)
        print("Starting Trajectory Prediction Training")
        print("=" * 60)
        print(f"Total training steps: {num_steps:,}")
        print(f"Batch size: {self.batch_size}")
        print(f"Peak learning rate: {self.learning_rate}")
        print(f"LR schedule: {self.lr_schedule_type}")
        if self.warmup_steps > 0:
            print(f"Warmup steps: {self.warmup_steps}")
        if self.lr_schedule_type != "constant":
            print(f"Min LR: {self.learning_rate * self.min_lr_ratio:.2e}")
        print(f"Evaluation frequency: {eval_frequency} steps")
        print(f"Checkpoint frequency: {self.checkpoint_frequency} steps")
        if self.early_stopping:
            print(f"Early stopping: patience={self.patience}, min_improvement={self.min_improvement:.2%}")
        else:
            print(f"Early stopping: disabled")
        print("=" * 60 + "\n")

        start_time = datetime.now()

        # Initial evaluation (use sampled eval for train to avoid OOM on large datasets)
        train_loss = self._evaluate_sampled(self.train_data, max_samples=50000)
        val_loss = self._evaluate(self.val_data)
        current_lr = self._get_current_lr(0)

        print(f"Step 0 | Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f} | LR: {current_lr:.2e}")

        self.training_history['step'].append(0)
        self.training_history['train_loss'].append(float(train_loss))
        self.training_history['val_loss'].append(float(val_loss))
        self.training_history['learning_rate'].append(float(current_lr))
        if self.auxiliary_proximity:
            self.training_history['aux_loss'].append(0.0)  # No aux loss at step 0

        # Initialize best_val_loss with step 0 result
        self.best_val_loss = val_loss
        self.best_step = 0

        # Training loop
        for step in tqdm(range(1, num_steps + 1), desc="Training"):
            # Sample batch
            obs_batch, traj_batch = self._get_batch(self.train_data, self.batch_size)

            # Training step
            if self.auxiliary_proximity:
                self.state, train_loss, bc_loss, aux_loss = self._train_step_with_aux(
                    self.state, obs_batch, traj_batch,
                    self.aux_params, self.auxiliary_weight, self.goal_dim
                )
            else:
                self.state, train_loss = self._train_step(
                    self.state, obs_batch, traj_batch,
                    self.variance_penalty, self.collision_weight, self.goal_dim
                )

            # Evaluate periodically
            if step % eval_frequency == 0:
                val_loss = self._evaluate(self.val_data)
                # For large datasets, sample training set for faster evaluation
                train_loss_full = self._evaluate_sampled(self.train_data, max_samples=50000)
                current_lr = self._get_current_lr(step)

                # Record metrics
                self.training_history['step'].append(step)
                self.training_history['train_loss'].append(float(train_loss_full))
                self.training_history['val_loss'].append(float(val_loss))
                self.training_history['learning_rate'].append(float(current_lr))
                if self.auxiliary_proximity:
                    self.training_history['aux_loss'].append(float(aux_loss))

                # Print progress
                elapsed = (datetime.now() - start_time).total_seconds()
                if self.auxiliary_proximity:
                    print(f"Step {step:,} | Train: {train_loss_full:.6f} | Val: {val_loss:.6f} | "
                          f"Aux: {float(aux_loss):.6f} | LR: {current_lr:.2e} | Time: {elapsed:.1f}s")
                else:
                    print(f"Step {step:,} | Train: {train_loss_full:.6f} | Val: {val_loss:.6f} | "
                          f"LR: {current_lr:.2e} | Time: {elapsed:.1f}s")

                # Update plateau scheduler if using reduce_on_plateau
                if self.plateau_scheduler is not None:
                    # Only start plateau monitoring after warmup completes
                    if step >= self.warmup_steps:
                        # Check if we just finished warmup - transition to constant schedule at peak LR
                        if step == self.warmup_steps or (step < self.warmup_steps + eval_frequency and not hasattr(self, '_warmup_completed')):
                            self._warmup_completed = True
                            # Switch to constant schedule at peak LR (plateau scheduler will manage from here)
                            self._update_optimizer_lr(self.peak_lr)
                            if self.warmup_steps > 0:
                                print(f"  ↳ Warmup complete! LR now at peak: {self.peak_lr:.2e}")

                        new_lr, lr_reduced = self.plateau_scheduler.step(float(val_loss), step)
                        if lr_reduced:
                            self._update_optimizer_lr(new_lr)
                            print(f"  ↳ ReduceLROnPlateau: LR reduced to {new_lr:.2e}")
                    elif self.warmup_steps > 0:
                        print(f"  ↳ Warmup phase: {step}/{self.warmup_steps} steps")

                # Update best model with relative improvement check
                if self.best_val_loss > 0:
                    relative_improvement = (self.best_val_loss - val_loss) / self.best_val_loss
                else:
                    relative_improvement = 1.0 if val_loss < self.best_val_loss else 0.0

                is_meaningful_improvement = relative_improvement > self.min_improvement

                if is_meaningful_improvement:
                    # Meaningful improvement - reset patience counter
                    self.best_val_loss = val_loss
                    self.best_step = step
                    self.patience_counter = 0
                    # Save best checkpoint immediately when found (only to best/ folder)
                    self._save_checkpoint(step, is_best=True, best_only=True)
                    print(f"  ↳ New best! Improvement: {relative_improvement:.2%}")
                else:
                    # No meaningful improvement - increment counter
                    self.patience_counter += 1
                    if self.early_stopping:
                        print(f"  ↳ No improvement ({self.patience_counter}/{self.patience} patience)")

                # Check early stopping condition
                if self.early_stopping and self.patience_counter >= self.patience:
                    print(f"\n{'='*60}")
                    print(f"Early Stopping Triggered!")
                    print(f"{'='*60}")
                    print(f"No >{self.min_improvement:.2%} improvement for {self.patience} evaluations")
                    print(f"Best val loss: {self.best_val_loss:.6f} at step {self.best_step:,}")
                    self.stopped_early = True
                    self.stopped_at_step = step
                    break

                # Plot progress
                self._plot_training_progress()

            # Save checkpoint periodically
            if step % self.checkpoint_frequency == 0:
                is_best = (step == self.best_step)
                self._save_checkpoint(step, is_best=is_best)

        # Final evaluation and save (use sampled eval for train to avoid OOM on large datasets)
        train_loss = self._evaluate_sampled(self.train_data, max_samples=50000)
        val_loss = self._evaluate(self.val_data)

        print("\n" + "=" * 60)
        if self.stopped_early:
            print("Training Stopped Early!")
        else:
            print("Training Complete!")
        print("=" * 60)
        print(f"Final Train Loss: {train_loss:.6f}")
        print(f"Final Val Loss: {val_loss:.6f}")
        print(f"Best Val Loss: {self.best_val_loss:.6f} (step {self.best_step:,})")
        if self.stopped_early:
            print(f"Stopped at step: {self.stopped_at_step:,} / {num_steps:,}")
        print(f"Total time: {(datetime.now() - start_time).total_seconds():.1f}s")
        print(f"Checkpoints saved to: {self.checkpoints_dir}")
        print("=" * 60)

        # Save final checkpoint
        final_step = self.stopped_at_step if self.stopped_early else num_steps
        self._save_checkpoint(final_step, is_best=False)
        self._save_training_summary(num_steps)

        return self.state

    def _save_checkpoint(self, step: int, is_best: bool = False, best_only: bool = False):
        """
        Save model checkpoint.

        Args:
            step: Current training step
            is_best: Whether this is the best model so far
            best_only: If True, only save to best/ folder (skip numbered checkpoint)
        """
        checkpointer = ocp.PyTreeCheckpointer()
        checkpoint_data = {
            'params': self.state.params,
            'step': step,
            'optimizer_state': self.state.opt_state,
            'best_val_loss': self.best_val_loss,
            'training_history': self.training_history
        }

        # Save numbered checkpoint (unless best_only mode)
        if not best_only:
            checkpoint_path = self.checkpoints_dir / f"{step:012d}"

            # Remove existing checkpoint if it exists
            if checkpoint_path.exists():
                shutil.rmtree(checkpoint_path)

            checkpointer.save(checkpoint_path, checkpoint_data)

        # Save best checkpoint
        if is_best:
            best_path = self.checkpoints_dir / "best"
            if best_path.exists():
                shutil.rmtree(best_path)

            # Save directly to best/ folder
            checkpointer.save(best_path, checkpoint_data)

            # Save best info (including obs_mask and architecture for evaluation auto-detection)
            best_info = {
                'step': step,
                'val_loss': float(self.best_val_loss),
                'updated_at': datetime.now().isoformat(),
                'obs_mask': self.obs_mask,
                'obs_mask_str': mask_to_string(self.obs_mask) if self.obs_mask else None,
                'obs_dim': self.train_data['observations'].shape[1],
                'hidden_sizes': list(self.network.hidden_layer_sizes) if hasattr(self.network, 'hidden_layer_sizes') else None,
                'trajectory_horizon': self.network.trajectory_horizon,
                'trajectory_scale': self.network.trajectory_scale,
                'architecture_type': self.architecture_type,
            }
            # Add LIDAR attention specific fields if applicable
            if self.architecture_type == "lidar_attention":
                best_info['lidar_hidden_size'] = self.network.lidar_hidden_size
                best_info['num_attention_heads'] = self.network.num_attention_heads
                best_info['goal_hidden_sizes'] = list(self.network.goal_hidden_sizes)
                best_info['fusion_hidden_sizes'] = list(self.network.fusion_hidden_sizes)
            # Save action history config if present
            action_history_dim = getattr(self.network, 'action_history_dim', 0)
            if action_history_dim > 0:
                best_info['action_history_dim'] = action_history_dim
                best_info['action_history_k'] = action_history_dim // 3
            # Save observation space config if using autoresearch module
            if self.obs_space_config is not None:
                best_info['obs_space'] = self.obs_space_config.to_dict()
                best_info['obs_space_name'] = self.obs_space_config.name
            with open(best_path / "best_info.json", 'w') as f:
                json.dump(best_info, f, indent=2)

    def _plot_training_progress(self):
        """Plot and save training curves."""
        fig, ax = plt.subplots(figsize=(10, 6))

        steps = self.training_history['step']
        train_losses = self.training_history['train_loss']
        val_losses = self.training_history['val_loss']

        ax.plot(steps, train_losses, label='Train Loss', linewidth=2)
        ax.plot(steps, val_losses, label='Val Loss', linewidth=2)

        # Mark best point
        best_idx = val_losses.index(min(val_losses))
        ax.scatter(steps[best_idx], val_losses[best_idx],
                  color='red', s=100, zorder=5, label=f'Best (step {steps[best_idx]})')

        ax.set_xlabel('Training Step', fontsize=12)
        ax.set_ylabel('MSE Loss (Waypoint Coordinates) [log scale]', fontsize=12)
        ax.set_title('Trajectory Prediction Training Progress', fontsize=14, fontweight='bold')
        ax.set_yscale('log')  # Use logarithmic scale for y-axis
        ax.legend()
        ax.grid(True, alpha=0.3, which='both')  # Show grid for both major and minor ticks

        plt.tight_layout()
        plt.savefig(self.save_dir / "training_progress.png", dpi=150)
        plt.close()

    def _save_training_summary(self, total_steps: int):
        """Save complete training summary to JSON."""
        # Build training config
        training_config = {
            'learning_rate': self.learning_rate,
            'batch_size': self.batch_size,
            'validation_split': self.validation_split,
            'seed': self.seed,
            'lr_schedule': self.lr_schedule_type,
            'warmup_steps': self.warmup_steps,
            'min_lr_ratio': self.min_lr_ratio,
            'patience': self.patience,
            'min_improvement': self.min_improvement,
            'early_stopping_enabled': self.early_stopping,
            'obs_mask': self.obs_mask,
            'obs_mask_str': mask_to_string(self.obs_mask) if self.obs_mask else None,
            'obs_dim': self.train_data['observations'].shape[1],
            'lidar_augment': self.lidar_augment,
            'auxiliary_proximity': self.auxiliary_proximity,
        }

        if self.auxiliary_proximity:
            training_config['auxiliary_weight'] = self.auxiliary_weight

        if self.lidar_augment:
            training_config['lidar_augment_prob'] = self.lidar_augment_prob
            training_config['lidar_augment_min_beams'] = self.lidar_augment_min_beams
            training_config['lidar_augment_max_beams'] = self.lidar_augment_max_beams
            training_config['goal_dim'] = self.goal_dim

        # Add plateau scheduler parameters if using reduce_on_plateau
        if self.lr_schedule_type == "reduce_on_plateau":
            training_config['plateau_factor'] = self.plateau_factor
            training_config['plateau_patience'] = self.plateau_patience

        # Build training results
        training_results = {
            'best_step': self.best_step,
            'best_val_loss': float(self.best_val_loss),
            'final_train_loss': float(self.training_history['train_loss'][-1]),
            'final_val_loss': float(self.training_history['val_loss'][-1]),
            'total_steps_planned': total_steps,
            'actual_steps_trained': self.stopped_at_step if self.stopped_early else total_steps,
            'stopped_early': self.stopped_early,
        }

        # Add plateau scheduler results if using reduce_on_plateau
        if self.plateau_scheduler is not None:
            training_results['plateau_scheduler'] = {
                'num_reductions': self.plateau_scheduler.num_reductions,
                'final_lr': self.plateau_scheduler.get_lr(),
                'reduction_history': self.plateau_scheduler.reduction_history,
            }

        # Build network config based on architecture type
        network_config = {
            'architecture_type': self.architecture_type,
            'trajectory_horizon': self.network.trajectory_horizon,
            'output_dimension': 2 * self.network.trajectory_horizon,
            'trajectory_scale': self.network.trajectory_scale,
            'num_parameters': get_num_parameters(self.state.params)
        }
        if self.architecture_type == "lidar_attention":
            network_config['lidar_hidden_size'] = self.network.lidar_hidden_size
            network_config['num_attention_heads'] = self.network.num_attention_heads
            network_config['goal_hidden_sizes'] = list(self.network.goal_hidden_sizes)
            network_config['fusion_hidden_sizes'] = list(self.network.fusion_hidden_sizes)
        elif hasattr(self.network, 'hidden_layer_sizes'):
            network_config['hidden_layer_sizes'] = list(self.network.hidden_layer_sizes)

        # Add observation space config if using autoresearch module
        obs_space_info = None
        if self.obs_space_config is not None:
            obs_space_info = self.obs_space_config.to_dict()

        summary = {
            'dataset_path': self.dataset_path,
            'training_config': training_config,
            'network_config': network_config,
            'training_results': training_results,
            'training_history': self.training_history,
        }
        if obs_space_info is not None:
            summary['obs_space_config'] = obs_space_info

        summary_path = self.save_dir / "training_summary.json"
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)

        print(f"Training summary saved to: {summary_path}")

    def load_checkpoint(self, checkpoint_path: str):
        """
        Load checkpoint to resume training or for evaluation.

        Args:
            checkpoint_path: Path to checkpoint directory
        """
        checkpointer = ocp.PyTreeCheckpointer()
        checkpoint_data = checkpointer.restore(Path(checkpoint_path))

        # Restore state
        self.state = self.state.replace(
            params=checkpoint_data['params'],
            opt_state=checkpoint_data['optimizer_state']
        )

        self.best_val_loss = checkpoint_data['best_val_loss']
        self.training_history = checkpoint_data['training_history']

        print(f"Checkpoint loaded from: {checkpoint_path}")
        print(f"  Step: {checkpoint_data['step']:,}")
        print(f"  Best val loss: {self.best_val_loss:.6f}")
