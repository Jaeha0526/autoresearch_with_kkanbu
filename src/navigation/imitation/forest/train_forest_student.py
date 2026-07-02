"""
Forest Navigation: Student Policy Training

Trains a student policy via behavioral cloning from expert demonstrations.
Student learns to map 70D observations (6D base + 64D LIDAR) to 3D velocity commands.

Usage:
    # Use all defaults
    python train_forest_student.py data/navigation/demonstrations/forest/expert_10k_2ksteps_vmap.hdf5

    # Custom training parameters
    python train_forest_student.py data/navigation/demonstrations/forest/expert_10k_2ksteps_vmap_success_only.hdf5 \
        --num-steps 50000 --batch-size 512 --learning-rate 1e-3

    # Use a config file
    python train_forest_student.py data/navigation/demonstrations/forest/expert_10k.hdf5 \
        --config src/navigation/imitation/forest/configs/velocity_training_config.yaml
"""

import jax
import sys
import os
import typer
import yaml
from pathlib import Path
from typing import Optional

# Go up 4 levels: forest/ -> imitation/ -> navigation/ -> src/
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))

from navigation.imitation.bc_trainer.bc_trainer import BehavioralCloningTrainer
from navigation.imitation.bc_trainer.observation_utils import parse_obs_mask, get_mask_description
from navigation.networks.student_policy_network import StudentPolicyNetwork, LIDARAttentionControlNetwork
from navigation.configs.pil_forest_config import TRAINING_CONFIG

app = typer.Typer(help="Train student policy for forest navigation via behavioral cloning")


def load_config_from_yaml(config_path: str) -> dict:
    """Load training configuration from a YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


@app.command()
def main(
    dataset_path: str = typer.Argument(
        ...,
        help="Path to HDF5 dataset from expert demonstrations"
    ),
    config: Optional[str] = typer.Option(
        None,
        "--config",
        "-cfg",
        help="Path to YAML config file. CLI options override config file values."
    ),
    num_steps: Optional[int] = typer.Option(
        None,
        "--num-steps",
        "-n",
        help="Number of training steps (gradient updates)"
    ),
    batch_size: Optional[int] = typer.Option(
        None,
        "--batch-size",
        "-b",
        help="Batch size for training"
    ),
    learning_rate: Optional[float] = typer.Option(
        None,
        "--learning-rate",
        "-lr",
        help="Adam optimizer learning rate"
    ),
    hidden_sizes: Optional[str] = typer.Option(
        None,
        "--hidden-sizes",
        "-hs",
        help="Comma-separated hidden layer sizes (e.g., '512,256,128')"
    ),
    save_dir: Optional[str] = typer.Option(
        None,
        "--save-dir",
        "-s",
        help="Directory to save checkpoints and logs"
    ),
    validation_split: Optional[float] = typer.Option(
        None,
        "--val-split",
        "-v",
        help="Fraction of data for validation"
    ),
    eval_frequency: Optional[int] = typer.Option(
        None,
        "--eval-freq",
        "-e",
        help="Evaluate on validation set every N steps"
    ),
    checkpoint_frequency: Optional[int] = typer.Option(
        None,
        "--checkpoint-freq",
        "-c",
        help="Save checkpoint every N steps"
    ),
    seed: Optional[int] = typer.Option(
        None,
        "--seed",
        help="Random seed for reproducibility"
    ),
    resume_from: Optional[str] = typer.Option(
        None,
        "--resume-from",
        "-r",
        help="Path to checkpoint directory to resume training from"
    ),
    # LR scheduler options
    lr_schedule: Optional[str] = typer.Option(
        None,
        "--lr-schedule",
        help="Learning rate schedule: 'constant', 'cosine', 'linear', or 'reduce_on_plateau'"
    ),
    warmup_steps: Optional[int] = typer.Option(
        None,
        "--warmup-steps",
        help="Number of warmup steps (0 to disable)"
    ),
    min_lr_ratio: Optional[float] = typer.Option(
        None,
        "--min-lr-ratio",
        help="Minimum LR as fraction of peak LR (for cosine/linear/reduce_on_plateau)"
    ),
    plateau_factor: Optional[float] = typer.Option(
        None,
        "--plateau-factor",
        help="Factor to multiply LR by when reducing (for reduce_on_plateau, default: 0.5)"
    ),
    plateau_patience: Optional[int] = typer.Option(
        None,
        "--plateau-patience",
        help="Evaluations without improvement before reducing LR (for reduce_on_plateau, default: 5)"
    ),
    # Early stopping options
    patience: Optional[int] = typer.Option(
        None,
        "--patience",
        help="Number of evaluations without improvement before early stopping (default: 20)"
    ),
    min_improvement: Optional[float] = typer.Option(
        None,
        "--min-improvement",
        help="Minimum relative improvement threshold (e.g., 0.001 = 0.1%, default: 0.001)"
    ),
    no_early_stopping: bool = typer.Option(
        False,
        "--no-early-stopping",
        help="Disable early stopping"
    ),
    # Observation masking for ablation studies
    obs_mask: Optional[str] = typer.Option(
        None,
        "--obs-mask",
        help="Observation mask: '67d' (no distance/position), '66d' (goal_dir+lidar only), or explicit indices '0,1,5,6:70'"
    ),
    # Architecture options
    attention: bool = typer.Option(
        False,
        "--attention",
        "-a",
        help="Use LIDAR attention architecture (separate LIDAR processing with self-attention)"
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
    pointnet: bool = typer.Option(
        False,
        "--pointnet",
        help="Use PointNet LIDAR architecture for velocity prediction (density-invariant)"
    ),
    pointnet_feature_dim: int = typer.Option(128, "--pointnet-feature-dim",
        help="PointNet max-pool output dimension for control (default: 128)"),
    action_history_k: Optional[int] = typer.Option(
        None,
        "--action-history-k",
        help="Number of previous commands in observation (0=disabled, 3=recommended). Dataset must be augmented."
    ),
):
    """
    Train student policy via behavioral cloning from expert demonstrations.

    The student learns to map observations (goal direction, distance, robot pose, LIDAR)
    to velocity commands (vx, vy, vyaw) by minimizing MSE with expert actions.

    Examples:
        # Use high-quality unfiltered dataset
        python train_forest_student.py data/navigation/demonstrations/forest/expert_10k_2ksteps_vmap.hdf5

        # Use success-only filtered dataset with custom parameters
        python train_forest_student.py data/navigation/demonstrations/forest/expert_10k_2ksteps_vmap_success_only.hdf5 \\
            --num-steps 50000 --batch-size 512 --learning-rate 1e-3

        # Use a config file
        python train_forest_student.py data/navigation/demonstrations/forest/expert_10k.hdf5 \\
            --config src/navigation/imitation/forest/configs/velocity_training_config.yaml

        # Config file with CLI overrides (CLI takes precedence)
        python train_forest_student.py data/navigation/demonstrations/forest/expert_10k.hdf5 \\
            --config src/navigation/imitation/forest/configs/velocity_training_config.yaml \\
            --num-steps 200000

        # Resume training from checkpoint
        python train_forest_student.py data/navigation/demonstrations/forest/expert_10k.hdf5 \\
            --resume-from data/navigation/imitation/training/forest/bc_training_TIMESTAMP/checkpoints/step_50000
    """
    print("="*70)
    print("Forest Navigation: Student Policy Training")
    print("="*70)

    # Load config from file if provided, otherwise use defaults
    if config is not None:
        config_path = Path(config)
        if not config_path.exists():
            print(f"\n❌ Error: Config file not found at {config_path}")
            return
        print(f"\n✓ Loading config from: {config_path}")
        cfg = load_config_from_yaml(str(config_path))
    else:
        cfg = {}

    # Resolve final values: CLI > config file > default
    final_num_steps = num_steps if num_steps is not None else cfg.get('num_steps', TRAINING_CONFIG.num_steps)
    final_batch_size = batch_size if batch_size is not None else cfg.get('batch_size', TRAINING_CONFIG.batch_size)
    final_learning_rate = learning_rate if learning_rate is not None else cfg.get('learning_rate', TRAINING_CONFIG.learning_rate)
    final_hidden_sizes = hidden_sizes if hidden_sizes is not None else cfg.get('hidden_sizes', ",".join(map(str, TRAINING_CONFIG.hidden_layer_sizes)))
    final_save_dir = save_dir if save_dir is not None else cfg.get('save_dir', TRAINING_CONFIG.save_dir)
    final_validation_split = validation_split if validation_split is not None else cfg.get('validation_split', TRAINING_CONFIG.validation_split)
    final_eval_frequency = eval_frequency if eval_frequency is not None else cfg.get('eval_frequency', TRAINING_CONFIG.eval_frequency)
    final_checkpoint_frequency = checkpoint_frequency if checkpoint_frequency is not None else cfg.get('checkpoint_frequency', TRAINING_CONFIG.checkpoint_frequency)
    final_seed = seed if seed is not None else cfg.get('seed', TRAINING_CONFIG.seed)
    final_resume_from = resume_from if resume_from is not None else cfg.get('resume_from', None)

    # LR scheduler options
    final_lr_schedule = lr_schedule if lr_schedule is not None else cfg.get('lr_schedule', 'constant')
    final_warmup_steps = warmup_steps if warmup_steps is not None else cfg.get('warmup_steps', 0)
    final_min_lr_ratio = min_lr_ratio if min_lr_ratio is not None else cfg.get('min_lr_ratio', 0.01)
    final_plateau_factor = plateau_factor if plateau_factor is not None else cfg.get('plateau_factor', 0.5)
    final_plateau_patience = plateau_patience if plateau_patience is not None else cfg.get('plateau_patience', 5)

    # Early stopping options
    final_patience = patience if patience is not None else cfg.get('patience', 20)
    final_min_improvement = min_improvement if min_improvement is not None else cfg.get('min_improvement', 0.001)
    final_early_stopping = not no_early_stopping and cfg.get('early_stopping', True)

    # Observation mask
    final_obs_mask_str = obs_mask if obs_mask is not None else cfg.get('obs_mask', None)
    final_obs_mask = parse_obs_mask(final_obs_mask_str) if final_obs_mask_str else None

    # Parse hidden layer sizes
    hidden_layer_sizes = tuple(map(int, final_hidden_sizes.split(",")))

    # Resolve attention parameters (must be before the print block that references them)
    final_attention = attention or cfg.get('attention', False)
    final_lidar_hidden_size = lidar_hidden_size if lidar_hidden_size is not None else cfg.get('lidar_hidden_size', 64)
    final_num_attention_heads = num_attention_heads if num_attention_heads is not None else cfg.get('num_attention_heads', 4)
    final_action_history_k = action_history_k if action_history_k is not None else cfg.get('action_history_k', 0)

    print(f"\nConfiguration:")
    print(f"  Dataset: {dataset_path}")
    print(f"  Training steps: {final_num_steps:,}")
    print(f"  Batch size: {final_batch_size}")
    print(f"  Learning rate: {final_learning_rate}")
    print(f"  LR schedule: {final_lr_schedule}")
    if final_warmup_steps > 0:
        print(f"  Warmup steps: {final_warmup_steps}")
    if final_lr_schedule == "reduce_on_plateau":
        print(f"  Plateau factor: {final_plateau_factor}")
        print(f"  Plateau patience: {final_plateau_patience}")
        print(f"  Min LR: {final_learning_rate * final_min_lr_ratio:.2e}")
    elif final_lr_schedule != "constant":
        print(f"  Min LR ratio: {final_min_lr_ratio} (min_lr={final_learning_rate * final_min_lr_ratio:.2e})")
    if final_attention:
        print(f"  Architecture: LIDAR Attention")
        print(f"  LIDAR hidden size: {final_lidar_hidden_size}")
        print(f"  Attention heads: {final_num_attention_heads}")
        print(f"  Fusion network: {hidden_layer_sizes}")
    else:
        print(f"  Architecture: Standard MLP")
        print(f"  Network: {hidden_layer_sizes}")
    if final_action_history_k > 0:
        print(f"  Action history: K={final_action_history_k} ({final_action_history_k * 3}D appended to obs)")
    print(f"  Save directory: {final_save_dir}")
    print(f"  Validation split: {final_validation_split:.1%}")
    print(f"  Eval frequency: every {final_eval_frequency} steps")
    print(f"  Checkpoint frequency: every {final_checkpoint_frequency} steps")
    print(f"  Random seed: {final_seed}")
    if final_early_stopping:
        print(f"  Early stopping: patience={final_patience}, min_improvement={final_min_improvement:.2%}")
    else:
        print(f"  Early stopping: disabled")
    if final_obs_mask is not None:
        print(f"  Observation mask: {get_mask_description(final_obs_mask)}")
    if final_resume_from is not None:
        print(f"  Resume from: {final_resume_from}")
    if config is not None:
        print(f"  Config file: {config}")
    print()

    # Check dataset exists
    dataset_path_obj = Path(dataset_path)
    if not dataset_path_obj.exists():
        print(f"\n❌ Error: Dataset not found at {dataset_path_obj}")
        print(f"   Please generate data using the 2-step workflow:")
        print()
        print(f"   Step 1: Generate scenarios with A* planning")
        print(f"   python src/navigation/imitation/forest/generate_scenarios_parallel.py \\")
        print(f"     --num-scenarios 10000 --output data/navigation/scenarios/forest_10k.pkl")
        print()
        print(f"   Step 2: Collect demonstrations from scenarios")
        print(f"   python src/navigation/imitation/forest/collect_demos_vmap.py \\")
        print(f"     data/navigation/scenarios/forest_10k.pkl --output {dataset_path}")
        return

    print(f"✓ Dataset found: {dataset_path_obj}")
    print(f"  Size: {dataset_path_obj.stat().st_size / 1024 / 1024:.2f} MB")
    print()

    # Auto-detect goal_dim from dataset
    import h5py
    with h5py.File(str(dataset_path_obj), 'r') as f:
        obs_dim = f['observations'].shape[-1]
        env_version_attr = str(f.attrs.get('env_version', '')).lower()
    # Subtract action history dims before format detection
    action_history_dim = final_action_history_k * 3 if final_action_history_k else 0
    base_obs_dim = obs_dim - action_history_dim
    # V5 native = 2D goal + 64D LIDAR + 9D action history (75D total, base=66 after
    # subtracting 9D history). V3 + offline-augmented action history also produces
    # base=66, so base_obs_dim alone is ambiguous between V3 and V5; prefer the
    # dataset's env_version HDF5 attr when present, else fall back to the heuristic.
    if base_obs_dim == 69:
        goal_dim = 5  # V2: [goal_dir(2), dist_near(1), dist_far(1), heading(1)]
        env_version = "V2"
    elif base_obs_dim == 66:
        goal_dim = 2  # V3 / V5: [goal_distance(1), heading_to_goal(1)] then 64D LIDAR
        env_version = "V5" if env_version_attr == "v5" else "V3"
    elif base_obs_dim == 70:
        goal_dim = 6  # V1: [goal_dir(2), dist(1), robot_pos(2), heading(1)]
        env_version = "V1"
    else:
        goal_dim = base_obs_dim - 64  # Assume LIDAR is 64D and goal is the rest
        env_version = env_version_attr.upper() or "unknown"
    if action_history_dim > 0:
        print(f"  Detected {env_version} obs_dim={obs_dim} ({base_obs_dim}D base + {action_history_dim}D action history), goal_dim={goal_dim}")
    else:
        print(f"  Detected {env_version} obs_dim={obs_dim}, goal_dim={goal_dim}")

    # Create student network
    print("Creating student policy network...")
    architecture_type = "mlp"
    if pointnet:
        from navigation.networks.student_policy_network import PointNetControlNetwork
        network = PointNetControlNetwork(goal_dim=goal_dim, action_size=3, pointnet_feature_dim=pointnet_feature_dim)
        architecture_type = "pointnet"
        print(f"✓ PointNet Control network created: goal→64D, LIDAR→PointNet→{pointnet_feature_dim}D, fusion→3D velocity")
    elif final_attention:
        network = LIDARAttentionControlNetwork(
            goal_dim=goal_dim,
            num_lidar_beams=64,
            goal_hidden_sizes=(64, 64),
            lidar_hidden_size=final_lidar_hidden_size,
            num_attention_heads=final_num_attention_heads,
            fusion_hidden_sizes=hidden_layer_sizes,
            action_size=3,
            scale_outputs=True,
            action_history_dim=action_history_dim,
        )
        architecture_type = "lidar_attention"
        print(f"✓ LIDAR Attention Control network created: goal({goal_dim})→64, lidar→attn({final_num_attention_heads}h)→{final_lidar_hidden_size}, fusion{hidden_layer_sizes} → 3D")
        if action_history_dim > 0:
            print(f"  Action history: K={final_action_history_k} ({action_history_dim}D input → 32D branch)")
    else:
        network = StudentPolicyNetwork(
            hidden_layer_sizes=hidden_layer_sizes,
            action_size=3,  # [vx, vy, vyaw]
            scale_outputs=True,
        )
        architecture_type = "mlp"
        print(f"✓ Student network created: {hidden_layer_sizes} → 3D")

    # Create trainer
    print("\nInitializing behavioral cloning trainer...")
    trainer = BehavioralCloningTrainer(
        network=network,
        dataset_path=str(dataset_path_obj),
        learning_rate=final_learning_rate,
        batch_size=final_batch_size,
        validation_split=final_validation_split,
        save_dir=final_save_dir,
        checkpoint_frequency=final_checkpoint_frequency,
        seed=final_seed,
        # LR scheduler parameters
        num_steps=final_num_steps,
        lr_schedule=final_lr_schedule,
        warmup_steps=final_warmup_steps,
        min_lr_ratio=final_min_lr_ratio,
        # ReduceLROnPlateau parameters
        plateau_factor=final_plateau_factor,
        plateau_patience=final_plateau_patience,
        # Early stopping parameters
        patience=final_patience,
        min_improvement=final_min_improvement,
        early_stopping=final_early_stopping,
        # Observation masking
        obs_mask=final_obs_mask,
        # Architecture metadata
        architecture_type=architecture_type,
    )
    trainer.architecture_type = architecture_type
    print(f"✓ Trainer initialized (architecture: {architecture_type})")

    # Load checkpoint if resuming
    if final_resume_from is not None:
        resume_path = Path(final_resume_from)
        if not resume_path.exists():
            print(f"\n❌ Error: Checkpoint not found at {resume_path}")
            return
        print(f"\nResuming from checkpoint: {resume_path}")
        trainer.load_checkpoint(str(resume_path))

    # Estimate training time
    estimated_time_minutes = final_num_steps * final_batch_size / 5810663 * 120  # Rough estimate
    print(f"\nEstimated training time: ~{estimated_time_minutes:.0f} minutes")

    # Train
    print("\n" + "="*70)
    print("Starting training...")
    print("="*70)
    print()

    final_state = trainer.train(num_steps=final_num_steps, eval_frequency=final_eval_frequency)

    # Training summary
    print("\n" + "="*70)
    print("Training Summary")
    print("="*70)
    print(f"Final train loss: {trainer.training_history['train_loss'][-1]:.6f}")
    print(f"Final val loss: {trainer.training_history['val_loss'][-1]:.6f}")
    print(f"Best val loss: {trainer.best_val_loss:.6f} (step {trainer.best_step:,})")
    print(f"\nCheckpoints saved to: {trainer.checkpoints_dir}")
    print(f"Best checkpoint: {trainer.checkpoints_dir / 'best'}")
    print()
    print("Next steps:")
    print("  1. Evaluate student policy:")
    print(f"     python src/navigation/main.py eval-student evaluate \\")
    print(f"       {trainer.checkpoints_dir / 'best'} --env Go1NavigationForestEnv --num-episodes 100")
    print()
    print("  2. Run interactive demo:")
    print(f"     python src/navigation/main.py demo-forest")
    print("="*70)


if __name__ == "__main__":
    app()
