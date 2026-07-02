"""
Behavioral Cloning Trainer for Privileged Imitation Learning.

Trains a student policy via supervised learning from expert demonstrations.
The student learns to map noisy observations to expert actions.

Supports learning rate scheduling:
- constant: Fixed learning rate
- cosine: Cosine annealing with optional warmup
- linear: Linear decay with optional warmup
- reduce_on_plateau: Reduce LR when validation loss plateaus (adaptive)

Supports early stopping based on relative validation loss improvement.
"""

import os
import json
import h5py
from datetime import datetime
from pathlib import Path
from typing import Dict, Tuple, Optional, Any, Literal, List
import shutil

import jax
import jax.numpy as jnp
import optax
from flax.training import train_state
from orbax import checkpoint as ocp
from tqdm import tqdm
import matplotlib.pyplot as plt

from navigation.networks.student_policy_network import StudentPolicyNetwork, get_num_parameters
from navigation.imitation.bc_trainer.observation_utils import apply_obs_mask, get_mask_description, mask_to_string


def create_lr_schedule(
    learning_rate: float,
    num_steps: int,
    schedule_type: str = "cosine",
    warmup_steps: int = 0,
    min_lr_ratio: float = 0.01,
) -> optax.Schedule:
    """
    Create a learning rate schedule.

    Args:
        learning_rate: Peak/initial learning rate
        num_steps: Total number of training steps
        schedule_type: Type of schedule ("constant", "cosine", "linear")
        warmup_steps: Number of warmup steps (0 to disable)
        min_lr_ratio: Minimum LR as fraction of initial (for cosine/linear)

    Returns:
        optax schedule function
    """
    min_lr = learning_rate * min_lr_ratio

    if schedule_type == "constant":
        # Simple constant learning rate (with optional warmup)
        if warmup_steps > 0:
            return optax.join_schedules(
                schedules=[
                    optax.linear_schedule(
                        init_value=0.0,
                        end_value=learning_rate,
                        transition_steps=warmup_steps
                    ),
                    optax.constant_schedule(learning_rate)
                ],
                boundaries=[warmup_steps]
            )
        else:
            return optax.constant_schedule(learning_rate)

    elif schedule_type == "cosine":
        # Cosine annealing with optional warmup
        decay_steps = num_steps - warmup_steps
        if warmup_steps > 0:
            return optax.join_schedules(
                schedules=[
                    optax.linear_schedule(
                        init_value=0.0,
                        end_value=learning_rate,
                        transition_steps=warmup_steps
                    ),
                    optax.cosine_decay_schedule(
                        init_value=learning_rate,
                        decay_steps=decay_steps,
                        alpha=min_lr_ratio  # Final LR = init_value * alpha
                    )
                ],
                boundaries=[warmup_steps]
            )
        else:
            return optax.cosine_decay_schedule(
                init_value=learning_rate,
                decay_steps=num_steps,
                alpha=min_lr_ratio
            )

    elif schedule_type == "linear":
        # Linear decay with optional warmup
        decay_steps = num_steps - warmup_steps
        if warmup_steps > 0:
            return optax.join_schedules(
                schedules=[
                    optax.linear_schedule(
                        init_value=0.0,
                        end_value=learning_rate,
                        transition_steps=warmup_steps
                    ),
                    optax.linear_schedule(
                        init_value=learning_rate,
                        end_value=min_lr,
                        transition_steps=decay_steps
                    )
                ],
                boundaries=[warmup_steps]
            )
        else:
            return optax.linear_schedule(
                init_value=learning_rate,
                end_value=min_lr,
                transition_steps=num_steps
            )

    else:
        raise ValueError(f"Unknown schedule type: {schedule_type}. "
                        f"Choose from: constant, cosine, linear, reduce_on_plateau")


class ReduceLROnPlateau:
    """
    Reduce learning rate when validation loss plateaus.

    This is an adaptive scheduler that monitors validation loss and reduces
    the learning rate by a factor when no improvement is seen for a number
    of evaluations (patience).

    Unlike cosine/linear schedules, this is NOT a function of step count -
    it adapts based on actual training progress.

    Example:
        LR: 1e-3 → (plateau) → 5e-4 → (plateau) → 2.5e-4 → ... → min_lr
    """

    def __init__(
        self,
        initial_lr: float = 1e-3,
        factor: float = 0.5,
        patience: int = 5,
        min_lr: float = 1e-6,
        min_improvement: float = 0.001,
    ):
        """
        Initialize ReduceLROnPlateau scheduler.

        Args:
            initial_lr: Starting learning rate
            factor: Factor to multiply LR by when reducing (e.g., 0.5 = halve)
            patience: Number of evaluations without improvement before reducing LR
            min_lr: Minimum learning rate (stop reducing below this)
            min_improvement: Minimum relative improvement to reset patience counter
        """
        self.initial_lr = initial_lr
        self.factor = factor
        self.patience = patience
        self.min_lr = min_lr
        self.min_improvement = min_improvement

        # State
        self.current_lr = initial_lr
        self.best_val_loss = float('inf')
        self.patience_counter = 0
        self.num_reductions = 0
        self.reduction_history = []  # Track when LR was reduced

    def step(self, val_loss: float, current_step: int) -> Tuple[float, bool]:
        """
        Update scheduler based on validation loss.

        Args:
            val_loss: Current validation loss
            current_step: Current training step (for logging)

        Returns:
            current_lr: The (possibly updated) learning rate
            lr_reduced: Whether LR was reduced in this step
        """
        lr_reduced = False

        # Check for improvement
        if self.best_val_loss > 0:
            relative_improvement = (self.best_val_loss - val_loss) / self.best_val_loss
        else:
            relative_improvement = 1.0 if val_loss < self.best_val_loss else 0.0

        if relative_improvement > self.min_improvement:
            # Improvement found - reset patience counter
            self.best_val_loss = val_loss
            self.patience_counter = 0
        else:
            # No improvement - increment counter
            self.patience_counter += 1

            # Check if we should reduce LR
            if self.patience_counter >= self.patience:
                new_lr = self.current_lr * self.factor

                if new_lr >= self.min_lr:
                    self.current_lr = new_lr
                    self.patience_counter = 0
                    self.num_reductions += 1
                    self.reduction_history.append({
                        'step': current_step,
                        'new_lr': new_lr,
                        'val_loss': val_loss
                    })
                    lr_reduced = True
                # If new_lr < min_lr, keep current_lr at min_lr level
                elif self.current_lr > self.min_lr:
                    self.current_lr = self.min_lr
                    self.patience_counter = 0
                    self.num_reductions += 1
                    self.reduction_history.append({
                        'step': current_step,
                        'new_lr': self.min_lr,
                        'val_loss': val_loss
                    })
                    lr_reduced = True

        return self.current_lr, lr_reduced

    def get_lr(self) -> float:
        """Get current learning rate."""
        return self.current_lr

    def get_state(self) -> Dict[str, Any]:
        """Get scheduler state for checkpointing."""
        return {
            'current_lr': self.current_lr,
            'best_val_loss': self.best_val_loss,
            'patience_counter': self.patience_counter,
            'num_reductions': self.num_reductions,
            'reduction_history': self.reduction_history,
        }

    def load_state(self, state: Dict[str, Any]):
        """Load scheduler state from checkpoint."""
        self.current_lr = state['current_lr']
        self.best_val_loss = state['best_val_loss']
        self.patience_counter = state['patience_counter']
        self.num_reductions = state['num_reductions']
        self.reduction_history = state.get('reduction_history', [])


class BehavioralCloningTrainer:
    """
    Train student policy via behavioral cloning from expert demonstrations.

    Key Concept:
    - Expert uses privileged state (perfect information)
    - Student uses noisy observations only
    - Training: Supervised learning with MSE loss
    """

    def __init__(
        self,
        network: StudentPolicyNetwork,
        dataset_path: str,
        learning_rate: float = 1e-3,
        batch_size: int = 256,
        validation_split: float = 0.1,
        save_dir: str = "data/navigation/imitation",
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
    ):
        """
        Initialize BC trainer.

        Args:
            network: Student policy network (StudentPolicyNetwork)
            dataset_path: Path to HDF5 dataset from ExpertDataCollector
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
        """
        self.network = network
        self.architecture_type = architecture_type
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

        # Initialize PRNG
        self.rng = jax.random.PRNGKey(seed)

        # Load dataset
        print("=" * 60)
        print("Loading Expert Demonstrations")
        print("=" * 60)
        self.train_data, self.val_data = self._load_and_split_dataset()

        # Initialize network parameters
        print("\n" + "=" * 60)
        print("Initializing Student Policy Network")
        print("=" * 60)
        self.rng, init_key = jax.random.split(self.rng)
        dummy_obs = jnp.zeros((1, self.train_data['observations'].shape[1]))
        params = network.init(init_key, dummy_obs)

        num_params = get_num_parameters(params)
        print(f"Network parameters: {num_params:,}")
        if hasattr(network, 'hidden_layer_sizes'):
            print(f"Architecture: {network.hidden_layer_sizes}")
        elif hasattr(network, 'fusion_hidden_sizes'):
            print(f"Architecture: LIDAR Attention (fusion: {network.fusion_hidden_sizes})")
        else:
            print(f"Architecture: {self.architecture_type}")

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
            'learning_rate': []
        }

        self.best_val_loss = float('inf')
        self.best_step = 0

        # Set up save directory (convert to absolute path)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        save_dir_path = Path(save_dir)
        if not save_dir_path.is_absolute():
            save_dir_path = save_dir_path.absolute()

        self.save_dir = save_dir_path / f"bc_training_{timestamp}"
        self.checkpoints_dir = self.save_dir / "checkpoints"
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)

        print(f"\nCheckpoints will be saved to: {self.checkpoints_dir}")
        print("=" * 60)

    def _load_and_split_dataset(self) -> Tuple[Dict, Dict]:
        """
        Load HDF5 dataset and split into train/validation.

        Returns:
            train_data: Training observations and actions
            val_data: Validation observations and actions
        """
        with h5py.File(self.dataset_path, 'r') as f:
            observations = jnp.array(f['observations'][:])
            actions = jnp.array(f['actions'][:])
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

        print(f"  Action shape: {actions.shape}")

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
            'actions': actions[train_indices]
        }

        val_data = {
            'observations': observations[val_indices],
            'actions': actions[val_indices]
        }

        print(f"\nDataset split:")
        print(f"  Training samples: {num_train:,} ({(1-self.validation_split)*100:.0f}%)")
        print(f"  Validation samples: {num_val:,} ({self.validation_split*100:.0f}%)")

        return train_data, val_data

    def _compute_loss(self, observations, actions):
        """
        Compute MSE loss between student actions and expert actions.

        Args:
            observations: Batch of observations
            actions: Batch of expert actions

        Returns:
            loss: Mean squared error
        """
        pred_actions = self.state.apply_fn(self.state.params, observations)
        mse = jnp.mean((pred_actions - actions) ** 2)
        return mse

    @staticmethod
    @jax.jit
    def _train_step(state, observations, actions):
        """
        Single training step: compute loss, gradients, and update params.

        Args:
            state: Training state (params, optimizer state)
            observations: Batch of observations
            actions: Batch of expert actions

        Returns:
            new_state: Updated training state
            loss: Training loss for this batch
        """
        def loss_fn(params):
            pred_actions = state.apply_fn(params, observations)
            return jnp.mean((pred_actions - actions) ** 2)

        loss, grads = jax.value_and_grad(loss_fn)(state.params)
        new_state = state.apply_gradients(grads=grads)

        return new_state, loss

    def _get_batch(self, data: Dict, batch_size: int) -> Tuple[jnp.ndarray, jnp.ndarray]:
        """
        Sample random batch from dataset.

        Args:
            data: Dictionary with 'observations' and 'actions'
            batch_size: Number of samples to return

        Returns:
            observations: Batch of observations
            actions: Batch of actions
        """
        self.rng, batch_key = jax.random.split(self.rng)
        num_samples = len(data['observations'])
        indices = jax.random.choice(batch_key, num_samples, shape=(batch_size,), replace=False)

        return data['observations'][indices], data['actions'][indices]

    def _evaluate(self, data: Dict) -> float:
        """
        Evaluate current policy on dataset.

        Args:
            data: Dictionary with 'observations' and 'actions'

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
                act_batch = data['actions'][start_idx:end_idx]

                batch_loss = self._compute_loss(obs_batch, act_batch)
                total_loss += batch_loss * (end_idx - start_idx)

            return total_loss / num_samples
        else:
            # Single pass for small datasets
            return self._compute_loss(
                data['observations'],
                data['actions']
            )

    def _evaluate_sampled(self, data: Dict, max_samples: int = 50000) -> float:
        """
        Evaluate on random subset of data for faster evaluation on large datasets.

        Args:
            data: Dictionary with 'observations' and 'actions'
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
        sampled_actions = data['actions'][indices]

        # Batch evaluation to avoid OOM / cuBLAS autotuning failures
        # with attention architectures on large sample counts
        total_loss = 0.0
        num_batches = (max_samples + self.batch_size - 1) // self.batch_size
        for i in range(num_batches):
            start_idx = i * self.batch_size
            end_idx = min((i + 1) * self.batch_size, max_samples)
            batch_loss = self._compute_loss(
                sampled_obs[start_idx:end_idx],
                sampled_actions[start_idx:end_idx],
            )
            total_loss += batch_loss * (end_idx - start_idx)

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

        For ReduceLROnPlateau, we need to recreate the optimizer when LR changes.
        This preserves momentum but updates the LR.
        """
        # Create new optimizer with updated LR
        new_schedule = optax.constant_schedule(new_lr)
        new_optimizer = optax.adam(new_schedule)

        # Reinitialize optimizer state with current params
        new_opt_state = new_optimizer.init(self.state.params)

        # Update state with new optimizer
        self.state = train_state.TrainState(
            step=self.state.step,
            apply_fn=self.state.apply_fn,
            params=self.state.params,
            tx=new_optimizer,
            opt_state=new_opt_state,
        )

    def train(self, num_steps: int, eval_frequency: int = 100) -> train_state.TrainState:
        """
        Train student policy via behavioral cloning.

        Args:
            num_steps: Number of gradient steps
            eval_frequency: Evaluate on validation set every N steps

        Returns:
            final_state: Trained model state
        """
        print("\n" + "=" * 60)
        print("Starting Behavioral Cloning Training")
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

        # Initialize best_val_loss with step 0 result
        self.best_val_loss = val_loss
        self.best_step = 0

        # Training loop
        for step in tqdm(range(1, num_steps + 1), desc="Training"):
            # Sample batch
            obs_batch, act_batch = self._get_batch(self.train_data, self.batch_size)

            # Training step
            self.state, train_loss = self._train_step(self.state, obs_batch, act_batch)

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

                # Print progress
                elapsed = (datetime.now() - start_time).total_seconds()
                print(f"Step {step:,} | Train: {train_loss_full:.6f} | Val: {val_loss:.6f} | "
                      f"LR: {current_lr:.2e} | Time: {elapsed:.1f}s")

                # Handle ReduceLROnPlateau scheduler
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
                            print(f"  ↳ LR reduced to {new_lr:.2e} (plateau patience reached)")
                            self._update_optimizer_lr(new_lr)
                            current_lr = new_lr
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
                # Check if this is also the best checkpoint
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

            # Save best info (including obs_mask for evaluation auto-detection)
            is_attention = self.architecture_type == "lidar_attention"
            best_info = {
                'step': step,
                'val_loss': float(self.best_val_loss),
                'updated_at': datetime.now().isoformat(),
                'obs_mask': self.obs_mask,
                'obs_mask_str': mask_to_string(self.obs_mask) if self.obs_mask else None,
                'obs_dim': self.train_data['observations'].shape[1],
                'hidden_sizes': list(self.network.hidden_layer_sizes) if hasattr(self.network, 'hidden_layer_sizes') else (list(self.network.fusion_hidden_sizes) if hasattr(self.network, 'fusion_hidden_sizes') else None),
                'architecture_type': getattr(self, 'architecture_type', 'mlp'),
            }
            if hasattr(self.network, 'lidar_hidden_size'):
                best_info['lidar_hidden_size'] = self.network.lidar_hidden_size
                best_info['num_attention_heads'] = self.network.num_attention_heads
                best_info['goal_hidden_sizes'] = list(self.network.goal_hidden_sizes)
                best_info['fusion_hidden_sizes'] = list(self.network.fusion_hidden_sizes)
                action_history_dim = getattr(self.network, 'action_history_dim', 0)
                if action_history_dim > 0:
                    best_info['action_history_dim'] = action_history_dim
                    best_info['action_history_k'] = action_history_dim // 3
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
        ax.set_ylabel('MSE Loss (log scale)', fontsize=12)
        ax.set_yscale('log')  # Use log scale for y-axis
        ax.set_title('Behavioral Cloning Training Progress', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3, which='both')  # Show grid for both major and minor ticks

        plt.tight_layout()
        plt.savefig(self.save_dir / "training_progress.png", dpi=150)
        plt.close()

    def _build_network_config_summary(self) -> Dict[str, Any]:
        """Build network_config dict for training_summary.json, mirroring bc_trainer_trajectory.py."""
        config: Dict[str, Any] = {
            'architecture_type': self.architecture_type,
            'action_size': self.network.action_size,
            'num_parameters': get_num_parameters(self.state.params),
        }
        if self.architecture_type == "lidar_attention":
            config['lidar_hidden_size'] = self.network.lidar_hidden_size
            config['num_attention_heads'] = self.network.num_attention_heads
            config['goal_hidden_sizes'] = list(self.network.goal_hidden_sizes)
            config['fusion_hidden_sizes'] = list(self.network.fusion_hidden_sizes)
            config['normalize_pooling'] = getattr(self.network, 'normalize_pooling', True)
            action_history_dim = getattr(self.network, 'action_history_dim', 0)
            if action_history_dim > 0:
                config['action_history_dim'] = action_history_dim
                config['action_history_k'] = action_history_dim // 3
        else:
            config['hidden_layer_sizes'] = list(self.network.hidden_layer_sizes)
        return config

    def _save_training_summary(self, total_steps: int):
        """Save complete training summary to JSON."""
        summary = {
            'dataset_path': self.dataset_path,
            'training_config': {
                'learning_rate': self.learning_rate,
                'batch_size': self.batch_size,
                'validation_split': self.validation_split,
                'seed': self.seed,
                'lr_schedule': self.lr_schedule_type,
                'warmup_steps': self.warmup_steps,
                'min_lr_ratio': self.min_lr_ratio,
                'plateau_factor': self.plateau_factor,
                'plateau_patience': self.plateau_patience,
                'patience': self.patience,
                'min_improvement': self.min_improvement,
                'early_stopping_enabled': self.early_stopping,
                'obs_mask': self.obs_mask,
                'obs_mask_str': mask_to_string(self.obs_mask) if self.obs_mask else None,
                'obs_dim': self.train_data['observations'].shape[1],
            },
            'network_config': self._build_network_config_summary(),
            'training_results': {
                'best_step': self.best_step,
                'best_val_loss': float(self.best_val_loss),
                'final_train_loss': float(self.training_history['train_loss'][-1]),
                'final_val_loss': float(self.training_history['val_loss'][-1]),
                'total_steps_planned': total_steps,
                'actual_steps_trained': self.stopped_at_step if self.stopped_early else total_steps,
                'stopped_early': self.stopped_early,
            },
            'training_history': self.training_history,
        }

        # Add plateau scheduler info if used
        if self.plateau_scheduler is not None:
            summary['plateau_scheduler'] = {
                'num_reductions': self.plateau_scheduler.num_reductions,
                'final_lr': self.plateau_scheduler.get_lr(),
                'reduction_history': self.plateau_scheduler.reduction_history,
            }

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
