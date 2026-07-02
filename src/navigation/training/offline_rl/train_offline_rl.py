"""
Offline RL Training CLI for Forest Navigation.

Implements IQL (Implicit Q-Learning) - Pure offline RL, NO behavioral cloning.

Supports two data modes:
1. Velocity mode: HDF5 with 'actions' (3D velocities)
2. Trajectory mode: HDF5 with 'trajectories' (20D waypoints)
   - Velocities are derived from trajectory waypoints
   - Supports path-following reward

Usage:
    # Train IQL on trajectory data
    python train_offline_rl.py data/demos_trajectory.hdf5 --reward-type path_following

    # Train with config file
    python train_offline_rl.py data/demos.hdf5 --config configs/iql_config.yaml

    # Long training with recommended early stopping
    python train_offline_rl.py data/demos.hdf5 --patience 75 --eval-freq 10000 --num-steps 5000000
"""

import sys
import os
from pathlib import Path
from typing import Optional

import typer
import yaml
import h5py

# Add src directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))

from navigation.training.offline_rl.trainers.iql_trainer import IQLTrainer

app = typer.Typer(help="Train IQL (Implicit Q-Learning) policy for forest navigation")


def load_config_from_yaml(config_path: str) -> dict:
    """Load training configuration from a YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def detect_trajectory_mode(dataset_path: str) -> bool:
    """Check if HDF5 file contains trajectory data."""
    with h5py.File(dataset_path, 'r') as f:
        return 'trajectories' in f


@app.command()
def iql(
    dataset_path: str = typer.Argument(
        ...,
        help="Path to HDF5 dataset with expert demonstrations"
    ),
    # Config file
    config: Optional[str] = typer.Option(
        None,
        "--config", "-c",
        help="Path to YAML config file. CLI options override config values."
    ),
    # IQL hyperparameters
    expectile: Optional[float] = typer.Option(
        None,
        "--expectile",
        help="Expectile τ for value learning. Higher = more aggressive (default: 0.7)"
    ),
    temperature: Optional[float] = typer.Option(
        None,
        "--temperature",
        help="Inverse temperature β for policy extraction (default: 3.0)"
    ),
    # Trajectory mode options
    waypoint_index: Optional[int] = typer.Option(
        None,
        "--waypoint-index",
        help="Which waypoint to use for velocity derivation (trajectory mode, default: 0)"
    ),
    velocity_dt: Optional[float] = typer.Option(
        None,
        "--velocity-dt",
        help="Time step for velocity derivation (trajectory mode, default: 0.5)"
    ),
    proximity_scale: Optional[float] = typer.Option(
        None,
        "--proximity-scale",
        help="Weight for path proximity reward (path_following mode, default: 5.0)"
    ),
    # Common training options
    num_steps: Optional[int] = typer.Option(
        None,
        "--num-steps", "-n",
        help="Number of training steps (default: 100000)"
    ),
    batch_size: Optional[int] = typer.Option(
        None,
        "--batch-size", "-b",
        help="Batch size (default: 256)"
    ),
    learning_rate: Optional[float] = typer.Option(
        None,
        "--learning-rate", "-lr",
        help="Learning rate (default: 3e-4)"
    ),
    discount: Optional[float] = typer.Option(
        None,
        "--discount", "-g",
        help="Discount factor gamma (default: 0.99)"
    ),
    # LR scheduling
    lr_schedule: Optional[str] = typer.Option(
        None,
        "--lr-schedule",
        help="LR schedule: constant, cosine, linear (default: constant)"
    ),
    warmup_steps: Optional[int] = typer.Option(
        None,
        "--warmup-steps",
        help="Warmup steps for LR schedule (default: 0)"
    ),
    min_lr_ratio: Optional[float] = typer.Option(
        None,
        "--min-lr-ratio",
        help="Minimum LR as ratio of peak LR for cosine/linear decay (default: 0.01)"
    ),
    # Early stopping
    patience: Optional[int] = typer.Option(
        None,
        "--patience",
        help="Early stopping patience (default: 20)"
    ),
    no_early_stopping: bool = typer.Option(
        False,
        "--no-early-stopping",
        help="Disable early stopping"
    ),
    # Reward
    reward_type: Optional[str] = typer.Option(
        None,
        "--reward-type",
        help="Reward type: sparse, dense, combined, path_following (default: auto-detect)"
    ),
    # Output
    save_dir: Optional[str] = typer.Option(
        None,
        "--save-dir", "-s",
        help="Directory to save checkpoints"
    ),
    # Other
    seed: Optional[int] = typer.Option(
        None,
        "--seed",
        help="Random seed (default: 42)"
    ),
    eval_frequency: Optional[int] = typer.Option(
        None,
        "--eval-freq",
        help="Evaluation frequency in steps (default: 500)"
    ),
    # New: Normalization and regularization options
    normalize_rewards: bool = typer.Option(
        False,
        "--normalize-rewards",
        help="Normalize rewards to zero mean and unit variance"
    ),
    critic_weight_decay: Optional[float] = typer.Option(
        None,
        "--critic-weight-decay",
        help="Weight decay for critic optimizer (default: 0.0, try 1e-4)"
    ),
    normalize_actions: bool = typer.Option(
        False,
        "--normalize-actions",
        help="Normalize actions to [-1, 1] range"
    ),
    # Performance optimization
    steps_per_update: Optional[int] = typer.Option(
        None,
        "--steps-per-update",
        help="Batch prefetch size: run K steps before Python loop overhead (default: 100)"
    ),
    # Architecture parameters
    actor_hidden_sizes: Optional[str] = typer.Option(
        None,
        "--actor-hidden-sizes",
        help="Actor hidden layer sizes as comma-separated string (default: '256,256')"
    ),
    critic_hidden_sizes: Optional[str] = typer.Option(
        None,
        "--critic-hidden-sizes",
        help="Critic hidden layer sizes as comma-separated string (default: '256,256,256')"
    ),
    value_hidden_sizes: Optional[str] = typer.Option(
        None,
        "--value-hidden-sizes",
        help="Value network hidden layer sizes as comma-separated string (default: '256,256,256')"
    ),
    # LayerNorm for training stability
    use_layer_norm: bool = typer.Option(
        False,
        "--use-layer-norm",
        help="Add LayerNorm before activations in Q/V/Actor networks for stability (per NeurIPS 2023 paper)"
    ),
    # Plotting options
    plot_log_scale: bool = typer.Option(
        False,
        "--plot-log-scale",
        help="Use log scale for y-axis in loss plots (validation loss, Q-loss, actor loss)"
    ),
    # LIDAR attention architecture
    attention: bool = typer.Option(
        False,
        "--attention",
        "-a",
        help="Use LIDAR attention architecture for actor, critic, and value networks"
    ),
    lidar_hidden_size: Optional[int] = typer.Option(
        None,
        "--lidar-hidden-size",
        help="Hidden size for LIDAR attention branch (default: 64)"
    ),
    num_attention_heads: Optional[int] = typer.Option(
        None,
        "--num-attention-heads",
        help="Number of attention heads for LIDAR self-attention (default: 4)"
    ),
    action_history_dim: Optional[int] = typer.Option(
        None,
        "--action-history-dim",
        help="Override auto-inferred action_history_dim for LIDAR-attention. "
             "Set 0 to force the OLD 192-dim attention (ignores action history); "
             "None = auto-infer (post-abf92e3 default consumes it -> 224)."
    ),
):
    """
    Train IQL (Implicit Q-Learning) - Pure offline RL, NO behavioral cloning.

    IQL avoids querying out-of-distribution actions via expectile regression.
    This is the recommended algorithm for comparing pure RL vs BC.
    """
    print("=" * 70)
    print("IQL (Implicit Q-Learning) - Pure Offline RL")
    print("=" * 70)
    print("NOTE: IQL has NO behavioral cloning component - it's pure RL!")

    # Check if dataset exists
    if not Path(dataset_path).exists():
        print(f"\n Error: Dataset not found at {dataset_path}")
        raise typer.Exit(code=1)

    # Detect trajectory mode
    is_trajectory_mode = detect_trajectory_mode(dataset_path)
    print(f"\nData mode: {'TRAJECTORY' if is_trajectory_mode else 'VELOCITY'}")

    # Load config from file if provided
    if config is not None:
        config_path = Path(config)
        if not config_path.exists():
            print(f"\n Error: Config file not found at {config_path}")
            raise typer.Exit(code=1)
        print(f"Loading config from: {config_path}")
        cfg = load_config_from_yaml(str(config_path))
    else:
        cfg = {}

    # Validate lr_schedule
    valid_schedules = ['constant', 'cosine', 'linear', 'reduce_on_plateau']
    lr_sched = lr_schedule if lr_schedule is not None else cfg.get('lr_schedule', 'constant')
    if lr_sched not in valid_schedules:
        print(f"\n Error: Invalid lr_schedule '{lr_sched}'.")
        print(f"   Valid options: {', '.join(valid_schedules)}")
        raise typer.Exit(code=1)

    # Determine reward type
    if reward_type is not None:
        final_reward_type = reward_type
    elif cfg.get('reward_type') is not None:
        final_reward_type = cfg.get('reward_type')
    else:
        # Auto-detect: use path_following reward for trajectory mode
        final_reward_type = 'path_following' if is_trajectory_mode else 'combined'

    # Parse architecture parameters
    def parse_hidden_sizes(sizes_str, default):
        """Parse comma-separated sizes string to tuple of ints."""
        if sizes_str is not None:
            return tuple(int(x.strip()) for x in sizes_str.split(','))
        return default

    def get_hidden_sizes_from_config(cfg_value, default):
        """Get hidden sizes from config (can be list or string)."""
        if cfg_value is None:
            return default
        if isinstance(cfg_value, list):
            return tuple(cfg_value)
        if isinstance(cfg_value, str):
            return tuple(int(x.strip()) for x in cfg_value.split(','))
        return default

    # Get architecture from CLI or config
    final_actor_hidden = parse_hidden_sizes(
        actor_hidden_sizes,
        get_hidden_sizes_from_config(cfg.get('actor_hidden_sizes'), (256, 256))
    )
    final_critic_hidden = parse_hidden_sizes(
        critic_hidden_sizes,
        get_hidden_sizes_from_config(cfg.get('critic_hidden_sizes'), (256, 256, 256))
    )
    final_value_hidden = parse_hidden_sizes(
        value_hidden_sizes,
        get_hidden_sizes_from_config(cfg.get('value_hidden_sizes'), (256, 256, 256))
    )

    # Build trainer kwargs
    trainer_kwargs = {
        'dataset_path': dataset_path,
        # Architecture
        'actor_hidden_sizes': final_actor_hidden,
        'critic_hidden_sizes': final_critic_hidden,
        'value_hidden_sizes': final_value_hidden,
        # IQL specific
        'expectile': expectile if expectile is not None else cfg.get('expectile', 0.7),
        'temperature': temperature if temperature is not None else cfg.get('temperature', 3.0),
        # Trajectory mode
        'waypoint_index': waypoint_index if waypoint_index is not None else cfg.get('waypoint_index', 0),
        'velocity_dt': velocity_dt if velocity_dt is not None else cfg.get('velocity_dt', 0.5),
        'proximity_scale': proximity_scale if proximity_scale is not None else cfg.get('proximity_scale', 5.0),
        # Common training
        'num_steps': num_steps if num_steps is not None else cfg.get('num_steps', 100000),
        'batch_size': batch_size if batch_size is not None else cfg.get('batch_size', 256),
        'learning_rate': learning_rate if learning_rate is not None else cfg.get('learning_rate', 3e-4),
        'discount': discount if discount is not None else cfg.get('discount', 0.99),
        'target_update_rate': cfg.get('target_update_rate', 0.005),
        # LR scheduling
        'lr_schedule': lr_sched,
        'warmup_steps': warmup_steps if warmup_steps is not None else cfg.get('warmup_steps', 0),
        'min_lr_ratio': min_lr_ratio if min_lr_ratio is not None else cfg.get('min_lr_ratio', 0.01),
        # Early stopping
        'patience': patience if patience is not None else cfg.get('patience', 20),
        'early_stopping': not no_early_stopping and cfg.get('early_stopping', True),
        'min_improvement': cfg.get('min_improvement', 0.001),
        # Other
        'seed': seed if seed is not None else cfg.get('seed', 42),
        'reward_type': final_reward_type,
        'checkpoint_frequency': cfg.get('checkpoint_frequency', 5000),
        # Normalization and regularization
        'normalize_rewards': normalize_rewards or cfg.get('normalize_rewards', False),
        'normalize_actions': normalize_actions or cfg.get('normalize_actions', False),
        'critic_weight_decay': critic_weight_decay if critic_weight_decay is not None else cfg.get('critic_weight_decay', 0.0),
        # Performance optimization
        'steps_per_update': steps_per_update if steps_per_update is not None else cfg.get('steps_per_update', 100),
        # LayerNorm for stability
        'use_layer_norm': use_layer_norm or cfg.get('use_layer_norm', False),
        # Plotting options
        'plot_log_scale': plot_log_scale or cfg.get('plot_log_scale', False),
        # LIDAR attention
        'use_attention': attention or cfg.get('attention', False),
        'lidar_hidden_size': lidar_hidden_size if lidar_hidden_size is not None else cfg.get('lidar_hidden_size', 64),
        'num_attention_heads': num_attention_heads if num_attention_heads is not None else cfg.get('num_attention_heads', 4),
        'force_action_history_dim': action_history_dim if action_history_dim is not None else cfg.get('force_action_history_dim', None),
    }

    # Save directory
    default_save_dir = "data/navigation/offline_rl/training/iql"
    trainer_kwargs['save_dir'] = save_dir if save_dir is not None else cfg.get('save_dir', default_save_dir)

    # Eval frequency
    final_eval_freq = eval_frequency if eval_frequency is not None else cfg.get('eval_frequency', 500)

    # Create trainer
    trainer = IQLTrainer(**trainer_kwargs)

    # Print configuration
    print(f"\nConfiguration:")
    print(f"  Dataset: {dataset_path}")
    print(f"  Mode: {'Trajectory' if is_trajectory_mode else 'Velocity'}")
    print(f"  Training steps: {trainer_kwargs['num_steps']:,}")
    print(f"  Batch size: {trainer_kwargs['batch_size']}")
    print(f"  Learning rate: {trainer_kwargs['learning_rate']}")
    print(f"  Actor hidden sizes: {trainer_kwargs['actor_hidden_sizes']}")
    print(f"  Critic hidden sizes: {trainer_kwargs['critic_hidden_sizes']}")
    print(f"  Value hidden sizes: {trainer_kwargs['value_hidden_sizes']}")
    print(f"  Expectile (τ): {trainer_kwargs['expectile']}")
    print(f"  Temperature (β): {trainer_kwargs['temperature']}")
    print(f"  Discount: {trainer_kwargs['discount']}")
    print(f"  Reward type: {trainer_kwargs['reward_type']}")
    print(f"  Normalize rewards: {trainer_kwargs['normalize_rewards']}")
    print(f"  Normalize actions: {trainer_kwargs['normalize_actions']}")
    print(f"  Critic weight decay: {trainer_kwargs['critic_weight_decay']}")
    print(f"  Use LayerNorm: {trainer_kwargs['use_layer_norm']}")
    print(f"  Steps per update (batch prefetch): {trainer_kwargs['steps_per_update']}")
    print(f"  Plot log scale: {trainer_kwargs['plot_log_scale']}")
    print(f"  Save directory: {trainer_kwargs['save_dir']}")

    # Train
    print("\n" + "=" * 70)
    print("Starting IQL training...")
    print("=" * 70)

    history = trainer.train(
        num_steps=trainer_kwargs['num_steps'],
        eval_frequency=final_eval_freq,
    )

    # Summary
    print("\n" + "=" * 70)
    print("Training Complete!")
    print("=" * 70)
    print(f"Best val loss: {trainer.best_val_loss:.6f}")
    print(f"Best step: {trainer.best_step:,}")
    print(f"Checkpoints saved to: {trainer.checkpoints_dir}")
    print(f"Best checkpoint: {trainer.checkpoints_dir / 'best'}")
    print("=" * 70)


if __name__ == "__main__":
    app()
