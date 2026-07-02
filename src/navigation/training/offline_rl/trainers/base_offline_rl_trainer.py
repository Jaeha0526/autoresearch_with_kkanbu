"""
Base class for Offline RL Trainers.

Provides common infrastructure for IQL:
- LR scheduling (constant, cosine, linear, reduce_on_plateau)
- Early stopping based on validation metrics
- Checkpointing with Orbax
- Training history tracking and plotting
- Data loading via OfflineReplayBuffer
- Batch prefetching for performance optimization

Subclasses implement algorithm-specific:
- _init_networks(): Create algorithm-specific networks
- _train_step(): Algorithm-specific update logic
- _evaluate(): Algorithm-specific evaluation metrics
"""

import os
import sys
import json
from abc import ABC, abstractmethod
from datetime import datetime
from pathlib import Path
from typing import Dict, Tuple, Optional, Any, Callable

import jax
import jax.numpy as jnp
import optax
from flax.training import train_state
from orbax import checkpoint as ocp
from tqdm import tqdm
import matplotlib.pyplot as plt

# Add src directory to path for imports
# From: src/navigation/training/offline_rl/trainers/base_offline_rl_trainer.py -> src/
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))))

from navigation.training.offline_rl.buffers.offline_replay_buffer import OfflineReplayBuffer
from navigation.training.offline_rl.utils.reward_computation import create_reward_fn


def create_lr_schedule(
    learning_rate: float,
    num_steps: int,
    schedule_type: str = "cosine",
    warmup_steps: int = 0,
    min_lr_ratio: float = 0.01,
) -> optax.Schedule:
    """Create a learning rate schedule (same as bc_trainer)."""
    min_lr = learning_rate * min_lr_ratio

    if schedule_type == "constant":
        if warmup_steps > 0:
            return optax.join_schedules(
                schedules=[
                    optax.linear_schedule(0.0, learning_rate, warmup_steps),
                    optax.constant_schedule(learning_rate)
                ],
                boundaries=[warmup_steps]
            )
        else:
            return optax.constant_schedule(learning_rate)

    elif schedule_type == "cosine":
        decay_steps = num_steps - warmup_steps
        if warmup_steps > 0:
            return optax.join_schedules(
                schedules=[
                    optax.linear_schedule(0.0, learning_rate, warmup_steps),
                    optax.cosine_decay_schedule(learning_rate, decay_steps, alpha=min_lr_ratio)
                ],
                boundaries=[warmup_steps]
            )
        else:
            return optax.cosine_decay_schedule(learning_rate, num_steps, alpha=min_lr_ratio)

    elif schedule_type == "linear":
        decay_steps = num_steps - warmup_steps
        if warmup_steps > 0:
            return optax.join_schedules(
                schedules=[
                    optax.linear_schedule(0.0, learning_rate, warmup_steps),
                    optax.linear_schedule(learning_rate, min_lr, decay_steps)
                ],
                boundaries=[warmup_steps]
            )
        else:
            return optax.linear_schedule(learning_rate, min_lr, num_steps)

    else:
        raise ValueError(f"Unknown schedule type: {schedule_type}")


class ReduceLROnPlateau:
    """Reduce learning rate when validation loss plateaus (same as bc_trainer)."""

    def __init__(
        self,
        initial_lr: float = 1e-3,
        factor: float = 0.5,
        patience: int = 5,
        min_lr: float = 1e-6,
        min_improvement: float = 0.001,
    ):
        self.current_lr = initial_lr
        self.factor = factor
        self.patience = patience
        self.min_lr = min_lr
        self.min_improvement = min_improvement
        self.best_metric = float('inf')
        self.wait = 0
        self.num_reductions = 0
        self.reduction_history = []

    def step(self, val_metric: float, step: int) -> Tuple[float, bool]:
        """Update and return (new_lr, was_reduced)."""
        # Use abs() in denominator to handle negative losses properly
        if abs(self.best_metric) > 1e-8:
            relative_improvement = (self.best_metric - val_metric) / abs(self.best_metric)
        else:
            relative_improvement = 1.0 if val_metric < self.best_metric else 0.0

        if relative_improvement > self.min_improvement:
            self.best_metric = val_metric
            self.wait = 0
        else:
            self.wait += 1

        lr_reduced = False
        if self.wait >= self.patience and self.current_lr > self.min_lr:
            new_lr = max(self.current_lr * self.factor, self.min_lr)
            self.reduction_history.append({
                'step': step,
                'old_lr': self.current_lr,
                'new_lr': new_lr,
            })
            self.current_lr = new_lr
            self.num_reductions += 1
            self.wait = 0
            lr_reduced = True

        return self.current_lr, lr_reduced

    def get_lr(self) -> float:
        return self.current_lr


def soft_update(params: dict, target_params: dict, tau: float) -> dict:
    """Soft update: target = tau * params + (1 - tau) * target."""
    return jax.tree_util.tree_map(
        lambda p, tp: tau * p + (1 - tau) * tp,
        params, target_params
    )


def prefetch_batches_to_device(
    data: Dict[str, jnp.ndarray],
    batch_size: int,
    num_batches: int,
    rng: jax.Array,
) -> Dict[str, jnp.ndarray]:
    """
    Pre-sample multiple batches for use in jax.lax.scan.

    Returns arrays with shape (num_batches, batch_size, ...) that can be
    scanned over efficiently without Python overhead.
    """
    n_samples = len(data['observations'])

    # Generate all random indices at once
    indices = jax.random.randint(
        rng,
        shape=(num_batches, batch_size),
        minval=0,
        maxval=n_samples
    )

    # Gather batches for all keys
    batches = {}
    for key, values in data.items():
        # Shape: (num_batches, batch_size, ...)
        batches[key] = values[indices]

    return batches


class BaseOfflineRLTrainer(ABC):
    """
    Abstract base class for offline RL trainers.

    Provides common infrastructure; subclasses implement algorithm-specific logic.
    """

    def __init__(
        self,
        dataset_path: str,
        # Training hyperparameters
        learning_rate: float = 3e-4,
        batch_size: int = 256,
        discount: float = 0.99,
        target_update_rate: float = 0.005,
        # LR scheduling
        num_steps: int = 100000,
        lr_schedule: str = "constant",
        warmup_steps: int = 0,
        min_lr_ratio: float = 0.01,
        plateau_factor: float = 0.5,
        plateau_patience: int = 5,
        # Early stopping
        patience: int = 20,
        min_improvement: float = 0.001,
        early_stopping: bool = True,
        # Checkpointing
        save_dir: str = "data/navigation/training/offline_rl",
        checkpoint_frequency: int = 5000,
        # Data
        validation_split: float = 0.1,
        seed: int = 0,
        # Reward computation
        reward_type: str = "combined",
        reward_kwargs: Optional[Dict] = None,
        # Trajectory mode parameters (for deriving velocities from waypoints)
        waypoint_index: int = 0,
        velocity_dt: float = 0.5,
        proximity_scale: float = 5.0,
        # Normalization and regularization
        normalize_rewards: bool = False,
        normalize_actions: bool = False,
        critic_weight_decay: float = 0.0,
        # Performance optimization
        steps_per_update: int = 100,  # Run K steps in a single JIT call
        # Plotting options
        plot_log_scale: bool = False,  # Use log scale for loss plots
    ):
        """Initialize base trainer."""
        self.dataset_path = dataset_path
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.discount = discount
        self.target_update_rate = target_update_rate
        self.num_steps = num_steps
        self.lr_schedule_type = lr_schedule
        self.warmup_steps = warmup_steps
        self.min_lr_ratio = min_lr_ratio
        self.plateau_factor = plateau_factor
        self.plateau_patience = plateau_patience
        self.patience = patience
        self.min_improvement = min_improvement
        self.early_stopping = early_stopping
        self.checkpoint_frequency = checkpoint_frequency
        self.seed = seed
        self.steps_per_update = steps_per_update  # For batch prefetching optimization
        self.reward_type = reward_type
        self.normalize_rewards = normalize_rewards
        self.normalize_actions = normalize_actions
        self.critic_weight_decay = critic_weight_decay
        self.plot_log_scale = plot_log_scale

        # Initialize RNG
        self.rng = jax.random.PRNGKey(seed)

        # Store trajectory mode parameters
        self.waypoint_index = waypoint_index
        self.velocity_dt = velocity_dt
        self.proximity_scale = proximity_scale

        # Auto-detect observation format from dataset. V3 is 66D; V5 is
        # 66 + k*3 for any k >= 0 (action_history_len steps of 3D actions).
        # Prefer the dataset's env_version HDF5 attr when set; fall back to
        # dimension-based detection (any dim > 66 divisible by 3 past 66 → V5).
        import h5py
        with h5py.File(dataset_path, 'r') as f:
            detected_obs_dim = f['observations'].shape[1]
            env_version_attr = str(f.attrs.get('env_version', '')).lower()
        if env_version_attr == "v5" or (detected_obs_dim > 66 and (detected_obs_dim - 66) % 3 == 0):
            self.obs_format = "v5"
        elif env_version_attr == "v3" or detected_obs_dim == 66:
            self.obs_format = "v3"
        else:
            raise ValueError(
                f"Unsupported dataset obs format: env_version={env_version_attr!r}, "
                f"obs_dim={detected_obs_dim}. Expected V3 (66D) or V5 (66 + k*3 D for k >= 0)."
            )
        print(f"  Observation format: {self.obs_format} ({detected_obs_dim}D)")

        # Create reward function with trajectory parameters if needed
        reward_kwargs = reward_kwargs or {}
        reward_kwargs.setdefault('obs_format', self.obs_format)
        # V3/V5 obs[0] = dist / reference_distance, clipped to [0,1].
        # Default reference_distance for 30x30 room = sqrt(2*30^2) ≈ 42.4264.
        # If the room differs, caller must override via reward_kwargs.
        reward_kwargs.setdefault('reference_distance', 42.42640687119285)
        if reward_type == "path_following":
            # Pass path-following-specific parameters to reward function
            reward_kwargs.setdefault('proximity_scale', proximity_scale)
            reward_kwargs.setdefault('waypoint_index', waypoint_index)
        reward_fn = create_reward_fn(reward_type, **reward_kwargs)

        # Load dataset
        print("=" * 60)
        print("Loading Offline RL Dataset")
        print("=" * 60)
        self.replay_buffer = OfflineReplayBuffer(
            dataset_path=dataset_path,
            reward_fn=reward_fn,
            validation_split=validation_split,
            seed=seed,
            # Trajectory mode parameters for velocity derivation
            waypoint_index=waypoint_index,
            velocity_dt=velocity_dt,
        )
        self.obs_dim = self.replay_buffer.obs_dim
        self.action_dim = self.replay_buffer.action_dim

        # Store normalization and regularization parameters
        self.normalize_rewards = normalize_rewards
        self.normalize_actions = normalize_actions
        self.critic_weight_decay = critic_weight_decay

        # Compute normalization statistics from dataset
        if self.normalize_rewards or self.normalize_actions:
            stats = self.replay_buffer.get_stats()
            if self.normalize_rewards:
                self.reward_mean = float(stats['reward_mean'])
                self.reward_std = float(stats['reward_std'])
                print(f"  Reward normalization: mean={self.reward_mean:.4f}, std={self.reward_std:.4f}")
            if self.normalize_actions:
                self.action_mean = stats['action_mean']
                self.action_std = stats['action_std']
                print(f"  Action normalization: enabled")

        # Set up save directory
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        save_dir_path = Path(save_dir)
        if not save_dir_path.is_absolute():
            save_dir_path = save_dir_path.absolute()

        self.save_dir = save_dir_path / f"{self._algorithm_name}_{timestamp}"
        self.checkpoints_dir = self.save_dir / "checkpoints"
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)

        # Initialize networks (implemented by subclass)
        self._init_networks()

        # Set up LR scheduling
        self._setup_lr_schedule()

        # Training state
        self.training_history = {
            'step': [],
            'train_loss': [],
            'val_loss': [],
            'q_loss': [],
            'v_loss': [],
            'policy_loss': [],
            'learning_rate': [],
            # Value estimate diagnostics
            'q_mean': [],
            'v_mean': [],
            'advantage_mean': [],
            'weights_mean': [],
            # Validation-side diagnostics
            'val_q_loss': [],
            'val_v_loss': [],
            'val_q_mean': [],
            'val_v_mean': [],
            'val_advantage_mean': [],
            # Smoothed validation loss (EMA)
            'val_loss_smooth': [],
        }

        self._val_loss_ema = None  # Will be initialized on first evaluation
        self.best_val_loss = float('inf')
        self.best_step = 0
        self.patience_counter = 0
        self.stopped_early = False
        self.stopped_at_step = None

        print(f"\nCheckpoints will be saved to: {self.checkpoints_dir}")

    @property
    @abstractmethod
    def _algorithm_name(self) -> str:
        """Return algorithm name for directory naming."""
        pass

    @abstractmethod
    def _init_networks(self):
        """Initialize algorithm-specific networks and train states."""
        pass

    @abstractmethod
    def _train_step(self, batch: Dict[str, jnp.ndarray]) -> Dict[str, float]:
        """Execute one training step. Return metrics dict."""
        pass

    @abstractmethod
    def _evaluate(self, data: Dict[str, jnp.ndarray]) -> Dict[str, float]:
        """Evaluate on data. Return metrics dict including 'val_loss'."""
        pass

    @abstractmethod
    def _get_checkpoint_data(self) -> Dict:
        """Return data to save in checkpoint."""
        pass

    @abstractmethod
    def _load_checkpoint_data(self, data: Dict):
        """Load from checkpoint data."""
        pass

    def _normalize_batch(self, batch: Dict[str, jnp.ndarray]) -> Dict[str, jnp.ndarray]:
        """
        Normalize batch data (rewards and optionally actions).

        This is called before passing the batch to _train_step.
        """
        if not (self.normalize_rewards or self.normalize_actions):
            return batch

        # Create a copy to avoid modifying original
        normalized = {k: v for k, v in batch.items()}

        if self.normalize_rewards:
            normalized['rewards'] = (batch['rewards'] - self.reward_mean) / self.reward_std

        if self.normalize_actions:
            normalized['actions'] = (batch['actions'] - self.action_mean) / self.action_std

        return normalized

    def _setup_lr_schedule(self):
        """Set up learning rate scheduling."""
        self.plateau_scheduler = None

        if self.lr_schedule_type == "reduce_on_plateau":
            min_lr = self.learning_rate * self.min_lr_ratio
            self.plateau_scheduler = ReduceLROnPlateau(
                initial_lr=self.learning_rate,
                factor=self.plateau_factor,
                patience=self.plateau_patience,
                min_lr=min_lr,
                min_improvement=self.min_improvement,
            )
            if self.warmup_steps > 0:
                self.lr_schedule_fn = optax.linear_schedule(
                    init_value=0.0,
                    end_value=self.learning_rate,
                    transition_steps=self.warmup_steps,
                )
            else:
                self.lr_schedule_fn = optax.constant_schedule(self.learning_rate)

            print(f"\nLearning rate schedule: reduce_on_plateau")
            print(f"  Initial LR: {self.learning_rate}")
            if self.warmup_steps > 0:
                print(f"  Warmup steps: {self.warmup_steps}")
            print(f"  Factor: {self.plateau_factor}")
            print(f"  Patience: {self.plateau_patience}")
            print(f"  Min LR: {min_lr:.2e}")
        else:
            self.lr_schedule_fn = create_lr_schedule(
                learning_rate=self.learning_rate,
                num_steps=self.num_steps,
                schedule_type=self.lr_schedule_type,
                warmup_steps=self.warmup_steps,
                min_lr_ratio=self.min_lr_ratio,
            )
            print(f"\nLearning rate schedule: {self.lr_schedule_type}")
            print(f"  Peak LR: {self.learning_rate}")
            if self.warmup_steps > 0:
                print(f"  Warmup steps: {self.warmup_steps}")
            if self.lr_schedule_type != "constant":
                print(f"  Min LR ratio: {self.min_lr_ratio}")

    def _get_current_lr(self, step: int) -> float:
        """Get current learning rate."""
        if self.plateau_scheduler is not None:
            if step < self.warmup_steps:
                return float(self.lr_schedule_fn(step))
            return self.plateau_scheduler.get_lr()
        return float(self.lr_schedule_fn(step))

    def _update_optimizer_lr(self, new_lr: float):
        """Update optimizer with new LR (for plateau scheduler). Override in subclass."""
        pass

    def train(self, num_steps: int, eval_frequency: int = 500) -> Dict:
        """
        Main training loop with batch prefetching optimization.

        Args:
            num_steps: Number of gradient steps
            eval_frequency: Evaluate every N steps

        Returns:
            Training history and final metrics
        """
        print("\n" + "=" * 60)
        print(f"Starting {self._algorithm_name} Training")
        print("=" * 60)
        print(f"Total training steps: {num_steps:,}")
        print(f"Batch size: {self.batch_size}")
        print(f"Steps per update: {self.steps_per_update} (batch prefetch)")
        print(f"Discount: {self.discount}")
        print(f"Target update rate: {self.target_update_rate}")
        print(f"Evaluation frequency: {eval_frequency} steps")
        print(f"Checkpoint frequency: {self.checkpoint_frequency} steps")
        if self.early_stopping:
            print(f"Early stopping: patience={self.patience}, min_improvement={self.min_improvement:.2%}")
        else:
            print("Early stopping: disabled")
        print("=" * 60 + "\n")

        start_time = datetime.now()

        # Initial evaluation
        val_data = self._normalize_batch(self.replay_buffer.get_all_val_data())
        val_metrics = self._evaluate(val_data)
        val_loss = val_metrics.get('val_loss', val_metrics.get('total_loss', 0))
        current_lr = self._get_current_lr(0)

        # Initialize EMA with first val_loss
        self._val_loss_ema = float(val_loss)

        print(f"Step 0 | Val Loss: {val_loss:.6f} | LR: {current_lr:.2e}")

        self.training_history['step'].append(0)
        self.training_history['val_loss'].append(float(val_loss))
        self.training_history['train_loss'].append(float(val_loss))
        self.training_history['learning_rate'].append(float(current_lr))
        # Record initial validation diagnostics
        self.training_history['q_loss'].append(float(val_metrics.get('q_loss', 0)))
        self.training_history['v_loss'].append(float(val_metrics.get('v_loss', 0)))
        self.training_history['policy_loss'].append(float(val_metrics.get('policy_loss', 0)))
        self.training_history['q_mean'].append(float(val_metrics.get('q_mean', 0)))
        self.training_history['v_mean'].append(float(val_metrics.get('v_mean', 0)))
        self.training_history['advantage_mean'].append(float(val_metrics.get('advantage_mean', 0)))
        self.training_history['weights_mean'].append(float(val_metrics.get('weights_mean', 0)))
        self.training_history['val_q_loss'].append(float(val_metrics.get('q_loss', 0)))
        self.training_history['val_v_loss'].append(float(val_metrics.get('v_loss', 0)))
        self.training_history['val_q_mean'].append(float(val_metrics.get('q_mean', 0)))
        self.training_history['val_v_mean'].append(float(val_metrics.get('v_mean', 0)))
        self.training_history['val_advantage_mean'].append(float(val_metrics.get('advantage_mean', 0)))
        self.training_history['val_loss_smooth'].append(self._val_loss_ema)

        self.best_val_loss = self._val_loss_ema
        self.best_step = 0

        # Get train data for prefetching
        train_data = self.replay_buffer.get_all_train_data()

        # Training loop with batch prefetching
        step = 0
        pbar = tqdm(total=num_steps, desc="Training")

        while step < num_steps:
            # Calculate how many steps to run in this batch
            remaining_steps = num_steps - step
            steps_this_batch = min(self.steps_per_update, remaining_steps)

            # Check if we need to evaluate within this batch
            next_eval_step = ((step // eval_frequency) + 1) * eval_frequency
            steps_until_eval = next_eval_step - step

            if steps_until_eval < steps_this_batch:
                # Run only until evaluation point
                steps_this_batch = steps_until_eval

            # Prefetch batches for this update
            self.rng, prefetch_key = jax.random.split(self.rng)
            prefetched_batches = prefetch_batches_to_device(
                train_data,
                self.batch_size,
                steps_this_batch,
                prefetch_key
            )

            # Run training steps on prefetched batches
            for i in range(steps_this_batch):
                # Extract batch i from prefetched data
                batch = {k: v[i] for k, v in prefetched_batches.items()}

                # Normalize batch if enabled
                batch = self._normalize_batch(batch)

                # Training step
                train_metrics = self._train_step(batch)

                step += 1
                pbar.update(1)

            # Evaluate periodically
            if step % eval_frequency == 0 or step >= num_steps:
                val_data = self._normalize_batch(self.replay_buffer.get_all_val_data())
                val_metrics = self._evaluate(val_data)
                val_loss = val_metrics.get('val_loss', val_metrics.get('total_loss', 0))
                current_lr = self._get_current_lr(step)

                # Compute EMA-smoothed validation loss
                self._val_loss_ema = 0.1 * float(val_loss) + 0.9 * self._val_loss_ema
                val_loss_smooth = self._val_loss_ema

                # Record metrics
                self.training_history['step'].append(step)
                self.training_history['val_loss'].append(float(val_loss))
                self.training_history['val_loss_smooth'].append(val_loss_smooth)
                self.training_history['train_loss'].append(float(train_metrics.get('total_loss', 0)))
                self.training_history['q_loss'].append(float(train_metrics.get('q_loss', 0)))
                self.training_history['v_loss'].append(float(train_metrics.get('v_loss', 0)))
                self.training_history['policy_loss'].append(float(train_metrics.get('policy_loss', 0)))
                self.training_history['learning_rate'].append(float(current_lr))
                # Train-side value diagnostics
                self.training_history['q_mean'].append(float(train_metrics.get('q_mean', 0)))
                self.training_history['v_mean'].append(float(train_metrics.get('v_mean', 0)))
                self.training_history['advantage_mean'].append(float(train_metrics.get('advantage_mean', 0)))
                self.training_history['weights_mean'].append(float(train_metrics.get('weights_mean', 0)))
                # Validation-side diagnostics
                self.training_history['val_q_loss'].append(float(val_metrics.get('q_loss', 0)))
                self.training_history['val_v_loss'].append(float(val_metrics.get('v_loss', 0)))
                self.training_history['val_q_mean'].append(float(val_metrics.get('q_mean', 0)))
                self.training_history['val_v_mean'].append(float(val_metrics.get('v_mean', 0)))
                self.training_history['val_advantage_mean'].append(float(val_metrics.get('advantage_mean', 0)))

                # Print progress (show both raw and smoothed val loss)
                elapsed = (datetime.now() - start_time).total_seconds()
                print(f"Step {step:,} | Val: {val_loss:.4f} (smooth: {val_loss_smooth:.4f}) | "
                      f"Q: {train_metrics.get('q_loss', 0):.4f} | "
                      f"V: {train_metrics.get('v_loss', 0):.4f} | "
                      f"Pi: {train_metrics.get('policy_loss', 0):.4f} | "
                      f"LR: {current_lr:.2e} | Time: {elapsed:.1f}s")

                # Update plateau scheduler
                if self.plateau_scheduler is not None and step >= self.warmup_steps:
                    if step == self.warmup_steps or (not hasattr(self, '_warmup_completed')):
                        self._warmup_completed = True
                        self._update_optimizer_lr(self.learning_rate)
                        if self.warmup_steps > 0:
                            print(f"  ↳ Warmup complete! LR now at peak: {self.learning_rate:.2e}")

                    new_lr, lr_reduced = self.plateau_scheduler.step(val_loss_smooth, step)
                    if lr_reduced:
                        self._update_optimizer_lr(new_lr)
                        print(f"  ↳ ReduceLROnPlateau: LR reduced to {new_lr:.2e}")

                # Check for improvement using smoothed val loss (more stable)
                if abs(self.best_val_loss) > 1e-8:
                    relative_improvement = (self.best_val_loss - val_loss_smooth) / abs(self.best_val_loss)
                else:
                    relative_improvement = 1.0 if val_loss_smooth < self.best_val_loss else 0.0

                is_meaningful_improvement = relative_improvement > self.min_improvement

                if is_meaningful_improvement:
                    self.best_val_loss = val_loss_smooth
                    self.best_step = step
                    self.patience_counter = 0
                    self._save_checkpoint(step, is_best=True, best_only=True)
                    print(f"  ↳ New best (smooth)! Improvement: {relative_improvement:.2%}")
                else:
                    self.patience_counter += 1
                    if self.early_stopping:
                        print(f"  ↳ No improvement ({self.patience_counter}/{self.patience} patience)")

                # Check early stopping
                if self.early_stopping and self.patience_counter >= self.patience:
                    print(f"\n{'='*60}")
                    print("Early Stopping Triggered!")
                    print(f"{'='*60}")
                    print(f"Best val loss: {self.best_val_loss:.6f} at step {self.best_step:,}")
                    self.stopped_early = True
                    self.stopped_at_step = step
                    break

                # Plot progress
                self._plot_training_progress()

            # Periodic checkpoint
            if step % self.checkpoint_frequency == 0:
                is_best = (step == self.best_step)
                self._save_checkpoint(step, is_best=is_best)

        # Close progress bar
        pbar.close()

        # Final summary
        print("\n" + "=" * 60)
        if self.stopped_early:
            print("Training Stopped Early!")
        else:
            print("Training Complete!")
        print("=" * 60)
        print(f"Best val loss (smoothed): {self.best_val_loss:.6f}")
        print(f"Best step: {self.best_step:,}")
        print(f"EMA smoothing alpha: 0.1")
        print(f"Checkpoints: {self.checkpoints_dir}")
        total_elapsed = (datetime.now() - start_time).total_seconds()
        print(f"Total time: {total_elapsed:.1f}s")
        print("=" * 60)

        # Save final summary
        self._save_training_summary()

        return self.training_history

    def _save_checkpoint(self, step: int, is_best: bool = False, best_only: bool = False):
        """Save checkpoint using Orbax."""
        checkpoint_data = self._get_checkpoint_data()
        checkpoint_data.update({
            'step': step,
            'best_val_loss': self.best_val_loss,
            'best_step': self.best_step,
            'training_history': self.training_history,
        })

        checkpointer = ocp.PyTreeCheckpointer()

        if is_best:
            best_path = self.checkpoints_dir / "best"
            if best_path.exists():
                import shutil
                shutil.rmtree(best_path)
            checkpointer.save(str(best_path), checkpoint_data)

            # Save best_info.json for load_checkpoint.py auto-detection
            config = checkpoint_data.get('config', {})
            best_info = {
                'step': step,
                'val_loss': float(self.best_val_loss),
                'architecture_type': config.get('architecture_type', 'mlp'),
                # Persist obs_dim so load_checkpoint.py can size the runtime
                # observation normalizer correctly. With action-history wiring the
                # LIDAR-Attention extractor reads goal+lidar+history = obs_dim, so
                # the normalizer (sized to obs_dim) and the extractor agree.
                'obs_dim': int(self.obs_dim),
            }
            if config.get('architecture_type') == 'lidar_attention':
                best_info['lidar_hidden_size'] = config.get('lidar_hidden_size', 64)
                best_info['num_attention_heads'] = config.get('num_attention_heads', 4)
                best_info['goal_hidden_sizes'] = config.get('goal_hidden_sizes', [64, 64])
                best_info['fusion_hidden_sizes'] = config.get('fusion_hidden_sizes', [256, 256])
                # Persist the action-history width so load_checkpoint rebuilds the
                # attention nets with the same history branch they trained with.
                # Absent on pre-fix checkpoints -> load defaults to 0 (history-ignored).
                action_history_dim = int(getattr(self, 'action_history_dim', 0))
                if action_history_dim > 0:
                    best_info['action_history_dim'] = action_history_dim
                    best_info['action_history_k'] = action_history_dim // 3
            import json
            with open(best_path / "best_info.json", 'w') as f:
                json.dump(best_info, f, indent=2)

        if not best_only:
            step_path = self.checkpoints_dir / f"step_{step}"
            if step_path.exists():
                import shutil
                shutil.rmtree(step_path)
            checkpointer.save(str(step_path), checkpoint_data)

    def _plot_training_progress(self):
        """Plot training curves (3x2 grid with enhanced diagnostics)."""
        if len(self.training_history['step']) < 2:
            return

        steps = self.training_history['step']
        fig, axes = plt.subplots(3, 2, figsize=(14, 14))

        # [0,0] Val Loss: raw + smoothed EMA
        ax = axes[0, 0]
        ax.plot(steps, self.training_history['val_loss'],
                'b-', alpha=0.4, linewidth=0.8, label='Raw')
        ax.plot(steps, self.training_history['val_loss_smooth'],
                'b-', linewidth=2.0, label='Smoothed (EMA)')
        ax.axhline(y=self.best_val_loss, color='g', linestyle='--',
                    alpha=0.5, label=f'Best: {self.best_val_loss:.4f}')
        ax.set_xlabel('Step')
        ax.set_ylabel('Validation Loss')
        ax.set_title('Validation Loss (raw + smoothed)')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        if self.plot_log_scale:
            ax.set_yscale('log')

        # [0,1] Q-Loss + V-Loss decomposition
        ax = axes[0, 1]
        if self.training_history['q_loss']:
            ax.plot(steps, self.training_history['q_loss'],
                    'r-', linewidth=1.2, label='Q Loss (train)')
        if self.training_history['v_loss']:
            ax.plot(steps, self.training_history['v_loss'],
                    'orange', linewidth=1.2, label='V Loss (train)')
        if any(v != 0 for v in self.training_history['val_q_loss']):
            ax.plot(steps, self.training_history['val_q_loss'],
                    'r--', alpha=0.6, linewidth=0.8, label='Q Loss (val)')
        if any(v != 0 for v in self.training_history['val_v_loss']):
            ax.plot(steps, self.training_history['val_v_loss'],
                    'orange', linestyle='--', alpha=0.6, linewidth=0.8, label='V Loss (val)')
        ax.set_xlabel('Step')
        ax.set_ylabel('Loss')
        ax.set_title('Q-Loss + V-Loss Decomposition')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        if self.plot_log_scale:
            ax.set_yscale('log')

        # [1,0] Q-mean and V-mean over time
        ax = axes[1, 0]
        if self.training_history['q_mean']:
            ax.plot(steps, self.training_history['q_mean'],
                    'b-', linewidth=1.2, label='Q mean (train)')
        if self.training_history['v_mean']:
            ax.plot(steps, self.training_history['v_mean'],
                    'r-', linewidth=1.2, label='V mean (train)')
        if any(v != 0 for v in self.training_history['val_q_mean']):
            ax.plot(steps, self.training_history['val_q_mean'],
                    'b--', alpha=0.6, linewidth=0.8, label='Q mean (val)')
        if any(v != 0 for v in self.training_history['val_v_mean']):
            ax.plot(steps, self.training_history['val_v_mean'],
                    'r--', alpha=0.6, linewidth=0.8, label='V mean (val)')
        ax.set_xlabel('Step')
        ax.set_ylabel('Value')
        ax.set_title('Q-mean & V-mean (value stability)')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        # [1,1] Advantage mean over time
        ax = axes[1, 1]
        if self.training_history['advantage_mean']:
            ax.plot(steps, self.training_history['advantage_mean'],
                    'g-', linewidth=1.2, label='Advantage (train)')
        if any(v != 0 for v in self.training_history['val_advantage_mean']):
            ax.plot(steps, self.training_history['val_advantage_mean'],
                    'g--', alpha=0.6, linewidth=0.8, label='Advantage (val)')
        if self.training_history['weights_mean']:
            ax2 = ax.twinx()
            ax2.plot(steps, self.training_history['weights_mean'],
                     'purple', linewidth=1.0, alpha=0.7, label='AWR weights')
            ax2.set_ylabel('AWR Weights', color='purple')
            ax2.tick_params(axis='y', labelcolor='purple')
        ax.set_xlabel('Step')
        ax.set_ylabel('Advantage')
        ax.set_title('Advantage Mean & AWR Weights')
        ax.legend(fontsize=8, loc='upper left')
        ax.grid(True, alpha=0.3)

        # [2,0] Policy loss
        ax = axes[2, 0]
        if self.training_history['policy_loss']:
            ax.plot(steps, self.training_history['policy_loss'],
                    'g-', linewidth=1.2)
        ax.set_xlabel('Step')
        ax.set_ylabel('Policy Loss')
        ax.set_title('Actor Loss')
        ax.grid(True, alpha=0.3)
        if self.plot_log_scale:
            ax.set_yscale('log')

        # [2,1] Learning rate
        ax = axes[2, 1]
        ax.plot(steps, self.training_history['learning_rate'], 'purple', linewidth=1.2)
        ax.set_xlabel('Step')
        ax.set_ylabel('Learning Rate')
        ax.set_title('Learning Rate Schedule')
        ax.set_yscale('log')
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(self.save_dir / 'training_progress.png', dpi=150, bbox_inches='tight')
        plt.close()

    def _get_algorithm_config(self) -> Dict[str, Any]:
        """Return algorithm-specific config for summary. Override in subclasses."""
        return {}

    def _save_training_summary(self):
        """Save training summary to JSON."""
        # Base training config
        training_config = {
            'learning_rate': self.learning_rate,
            'batch_size': self.batch_size,
            'discount': self.discount,
            'target_update_rate': self.target_update_rate,
            'lr_schedule': self.lr_schedule_type,
            'warmup_steps': self.warmup_steps,
            'min_lr_ratio': self.min_lr_ratio,
            'num_steps': self.num_steps,
            'steps_per_update': self.steps_per_update,
        }

        # Add algorithm-specific config
        training_config.update(self._get_algorithm_config())

        # Early stopping config
        early_stopping_config = {
            'enabled': self.early_stopping,
            'patience': self.patience,
            'min_improvement': self.min_improvement,
        }

        summary = {
            'algorithm': self._algorithm_name,
            'timestamp': datetime.now().isoformat(),
            'dataset_path': str(self.dataset_path),
            'save_dir': str(self.save_dir),
            'training_config': training_config,
            'early_stopping': early_stopping_config,
            'reward_config': {
                'reward_type': self.reward_type,
                'obs_format': self.obs_format,
                'proximity_scale': self.proximity_scale,
                'waypoint_index': self.waypoint_index,
                'velocity_dt': self.velocity_dt,
            },
            'normalization': {
                'normalize_rewards': self.normalize_rewards,
                'normalize_actions': self.normalize_actions,
                'critic_weight_decay': self.critic_weight_decay,
            },
            'training_results': {
                'best_val_loss_smooth': float(self.best_val_loss),
                'best_step': self.best_step,
                'stopped_early': self.stopped_early,
                'actual_steps_trained': self.stopped_at_step,
                'val_loss_ema_alpha': 0.1,
            },
            'dataset_info': {
                'obs_dim': self.obs_dim,
                'action_dim': self.action_dim,
                'train_size': self.replay_buffer.train_size,
                'val_size': self.replay_buffer.val_size,
                'trajectory_mode': self.replay_buffer.trajectory_mode,
            },
        }

        with open(self.save_dir / 'training_summary.json', 'w') as f:
            json.dump(summary, f, indent=2)

        # Save full training history for post-hoc analysis
        with open(self.save_dir / 'training_progress.json', 'w') as f:
            json.dump(self.training_history, f, indent=2)

        print(f"\nTraining summary saved to: {self.save_dir / 'training_summary.json'}")
        print(f"Training history saved to: {self.save_dir / 'training_progress.json'}")
