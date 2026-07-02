"""
Forest Navigation: Trajectory Prediction Training

Trains a student policy via behavioral cloning to predict future trajectories
instead of velocity commands. The student learns to map 70D observations
(6D base + 64D LIDAR) to H future waypoints in robot-relative frame.

Usage:
    # Use all defaults
    python train_trajectory_student.py data/navigation/demonstrations/forest/expert_10k_trajectories.hdf5

    # Custom training parameters
    python train_trajectory_student.py data/navigation/demonstrations/forest/expert_10k_trajectories.hdf5 \
        --num-steps 50000 --batch-size 512 --learning-rate 1e-3 --horizon 10

    # Use a config file
    python train_trajectory_student.py data/navigation/demonstrations/forest/expert_10k_trajectories.hdf5 \
        --config src/navigation/imitation/forest/configs/trajectory_training_config.yaml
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

from navigation.imitation.bc_trainer.bc_trainer_trajectory import BehavioralCloningTrajectoryTrainer
from navigation.networks.student_policy_network import (
    TrajectoryPolicyNetwork,
    LIDARAttentionTrajectoryNetwork,
)
from navigation.configs.pil_forest_trajectory_config import TRAINING_CONFIG
from navigation.imitation.bc_trainer.observation_utils import parse_obs_mask, get_mask_description

app = typer.Typer(help="Train trajectory prediction policy for forest navigation via behavioral cloning")


def load_config_from_yaml(config_path: str) -> dict:
    """Load training configuration from a YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


@app.command()
def main(
    dataset_path: str = typer.Argument(
        ...,
        help="Path to HDF5 dataset with trajectory targets"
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
    horizon: Optional[int] = typer.Option(
        None,
        "--horizon",
        "-H",
        help="Trajectory horizon (number of waypoints to predict)"
    ),
    trajectory_scale: Optional[float] = typer.Option(
        None,
        "--trajectory-scale",
        help="Max waypoint distance for output scaling (meters)"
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
    action_history_k: Optional[int] = typer.Option(
        None,
        "--action-history-k",
        help="Number of previous commands in observation (0=disabled, 3=recommended). Dataset must be augmented."
    ),
    density_pointnet: bool = typer.Option(
        False,
        "--density-pointnet",
        help="Use Density-Aware PointNet (PointNet + explicit density estimation feature)"
    ),
    pointnet: bool = typer.Option(
        False,
        "--pointnet",
        help="Use PointNet LIDAR architecture (per-beam MLP + max-pool, density-invariant)"
    ),
    circular_cnn: bool = typer.Option(
        False,
        "--circular-cnn",
        help="Use 1D Circular CNN LIDAR architecture (Conv1D with circular padding)"
    ),
    lidar_augment: bool = typer.Option(
        False,
        "--lidar-augment",
        help="Enable LIDAR augmentation during training"
    ),
    lidar_augment_prob: float = typer.Option(0.3, "--lidar-augment-prob"),
    lidar_augment_min_beams: int = typer.Option(3, "--lidar-augment-min-beams"),
    lidar_augment_max_beams: int = typer.Option(15, "--lidar-augment-max-beams"),
    pointnet_feature_dim: int = typer.Option(128, "--pointnet-feature-dim",
        help="PointNet max-pool output dimension (default: 128)"),
    pointnet_hidden_dim: int = typer.Option(64, "--pointnet-hidden-dim",
        help="Per-beam MLP hidden dimension (default: 64, try 128 for wider)"),
    pointnet_attention: bool = typer.Option(
        False, "--pointnet-attention",
        help="Use PointNet+Attention hybrid (max-pool + attention LIDAR processing)"),
    aux_proximity: bool = typer.Option(
        False, "--aux-proximity",
        help="Add auxiliary proximity prediction task (predict min LIDAR from trajectory)"),
    fourier: bool = typer.Option(
        False, "--fourier",
        help="Use Fourier Features LIDAR Network (random Fourier projection)"),
    histogram: bool = typer.Option(
        False, "--histogram",
        help="Use LIDAR Histogram Network (novel: soft histogram of LIDAR distances)"),
    multi_resolution: bool = typer.Option(
        False, "--multi-resolution",
        help="Use Multi-Resolution PointNet (hierarchical max-pool at global/quadrant/sector scales)"),
    goal_conditioned: bool = typer.Option(
        False, "--goal-conditioned",
        help="Use Goal-Conditioned PointNet (inject goal into per-beam MLP input)"),
    aux_weight: float = typer.Option(0.1, "--aux-weight",
        help="Weight of auxiliary proximity loss (default: 0.1)"),
    mixup: bool = typer.Option(False, "--mixup",
        help="Enable Mixup augmentation (interpolate obs-action pairs)"),
    gradient_penalty: float = typer.Option(0.0, "--gradient-penalty",
        help="Input gradient penalty: penalize ||dOutput/dInput||. Smooths policy response to density changes. 0=off, 0.01=moderate"),
    collision_weight: float = typer.Option(0.0, "--collision-weight",
        help="Upweight samples near obstacles: weight = 1 + α*(1-min_lidar). 0=off, 5=moderate"),
    variance_penalty: float = typer.Option(0.0, "--variance-penalty",
        help="IRM-inspired: penalize variance of per-sample BC loss (0=off, 0.1=moderate)"),
    beam_dropout: bool = typer.Option(False, "--beam-dropout",
        help="Enable beam dropout: set random LIDAR beams to max range during training"),
    beam_dropout_prob: float = typer.Option(0.3, "--beam-dropout-prob"),
    beam_dropout_min_beams: int = typer.Option(5, "--beam-dropout-min-beams"),
    beam_dropout_max_beams: int = typer.Option(25, "--beam-dropout-max-beams"),
    lidar_noise: bool = typer.Option(False, "--lidar-noise",
        help="Add Gaussian noise to LIDAR readings during training"),
    lidar_noise_std: float = typer.Option(0.02, "--lidar-noise-std",
        help="Standard deviation of Gaussian noise (in normalized LIDAR space)"),
    lidar_noise_prob: float = typer.Option(0.5, "--lidar-noise-prob",
        help="Probability of adding noise to each sample"),
    mixup_alpha: float = typer.Option(0.2, "--mixup-alpha",
        help="Mixup Beta distribution parameter (default: 0.2)"),
):
    """
    Train trajectory prediction policy via behavioral cloning.

    The student learns to map observations (goal direction, distance, robot pose, LIDAR)
    to H future waypoints in robot-relative frame by minimizing MSE with expert trajectories.

    At inference time, pure pursuit controller converts predicted trajectories to velocities.

    Examples:
        # Train with default parameters (horizon=10, 5s planning)
        python train_trajectory_student.py data/navigation/demonstrations/forest/expert_10k_trajectories.hdf5

        # Train with longer horizon (horizon=20, 10s planning)
        python train_trajectory_student.py data/navigation/demonstrations/forest/expert_10k_trajectories_h20.hdf5 \\
            --horizon 20 --num-steps 200000

        # Use a config file
        python train_trajectory_student.py data/navigation/demonstrations/forest/expert_10k_trajectories.hdf5 \\
            --config src/navigation/imitation/forest/configs/trajectory_training_config.yaml

        # Config file with CLI overrides (CLI takes precedence)
        python train_trajectory_student.py data/navigation/demonstrations/forest/expert_10k_trajectories.hdf5 \\
            --config src/navigation/imitation/forest/configs/trajectory_training_config.yaml \\
            --num-steps 200000

        # Resume training from checkpoint
        python train_trajectory_student.py data/navigation/demonstrations/forest/expert_10k_trajectories.hdf5 \\
            --resume-from data/navigation/imitation/training/forest_trajectory/bc_trajectory_training_TIMESTAMP/checkpoints/step_50000
    """
    print("="*70)
    print("Forest Navigation: Trajectory Prediction Training")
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
    final_horizon = horizon if horizon is not None else cfg.get('horizon', TRAINING_CONFIG.trajectory_horizon)
    final_trajectory_scale = trajectory_scale if trajectory_scale is not None else cfg.get('trajectory_scale', TRAINING_CONFIG.trajectory_scale)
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

    # Architecture options
    final_attention = attention or cfg.get('attention', False)
    final_lidar_hidden_size = lidar_hidden_size if lidar_hidden_size is not None else cfg.get('lidar_hidden_size', 64)
    final_num_attention_heads = num_attention_heads if num_attention_heads is not None else cfg.get('num_attention_heads', 4)
    final_action_history_k = action_history_k if action_history_k is not None else cfg.get('action_history_k', 0)

    # Parse hidden layer sizes
    hidden_layer_sizes = tuple(map(int, final_hidden_sizes.split(",")))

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
    print(f"  Trajectory horizon: {final_horizon} waypoints")
    print(f"  Trajectory scale: ±{final_trajectory_scale}m")
    print(f"  Output dimension: {2 * final_horizon} (x,y coords for {final_horizon} waypoints)")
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
        print(f"   Please run convert_to_trajectory_dataset.py first to generate data.")
        print()
        print(f"   Example:")
        print(f"   python src/navigation/imitation/forest/convert_to_trajectory_dataset.py \\")
        print(f"     data/navigation/demonstrations/forest/expert_10k_2ksteps_vmap.hdf5 \\")
        print(f"     {dataset_path} \\")
        print(f"     --horizon {final_horizon}")
        return

    print(f"✓ Dataset found: {dataset_path_obj}")
    print(f"  Size: {dataset_path_obj.stat().st_size / 1024 / 1024:.2f} MB")
    print()

    # Verify dataset has trajectory targets (not velocity actions)
    import h5py
    with h5py.File(dataset_path_obj, 'r') as f:
        if 'trajectories' not in f:
            print(f"❌ Error: Dataset does not contain 'trajectories' field")
            print(f"   This appears to be a velocity-based dataset.")
            print(f"   Please use convert_to_trajectory_dataset.py to convert it first.")
            return

        dataset_horizon = f['trajectories'].shape[1] // 2
        if dataset_horizon != final_horizon:
            print(f"⚠️  Warning: Dataset horizon ({dataset_horizon}) doesn't match --horizon ({final_horizon})")
            print(f"   Using dataset horizon: {dataset_horizon}")
            final_horizon = dataset_horizon

        # Detect observation format from dataset
        obs_dim = f['observations'].shape[1]
        env_version_attr = str(f.attrs.get('env_version', '')).lower()
        # Subtract action history dims before format detection
        action_history_dim_tmp = final_action_history_k * 3 if final_action_history_k else 0
        base_obs_dim = obs_dim - action_history_dim_tmp
        # V5 native = 2D goal + 64D LIDAR + 9D action history (75D total, base=66
        # after subtracting 9D history). V3 + offline-augmented action history is
        # the same shape, so base_obs_dim alone is ambiguous; prefer the dataset's
        # env_version HDF5 attr when present, else fall back to the heuristic.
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
            # Default: assume LIDAR is 64D and goal is the rest
            goal_dim = base_obs_dim - 64
            env_version = env_version_attr.upper() or "unknown"
        if action_history_dim_tmp > 0:
            print(f"  Detected {env_version} observations ({obs_dim}D = {base_obs_dim}D base + {action_history_dim_tmp}D action history): goal_dim={goal_dim}, lidar_dim=64")
        else:
            print(f"  Detected {env_version} observations ({obs_dim}D): goal_dim={goal_dim}, lidar_dim=64")

    # Create trajectory prediction network
    print("Creating trajectory prediction network...")
    action_history_dim = final_action_history_k * 3 if final_action_history_k else 0

    if final_attention:
        network = LIDARAttentionTrajectoryNetwork(
            goal_dim=goal_dim,  # Configurable based on environment version
            num_lidar_beams=64,
            goal_hidden_sizes=(64, 64),  # Fixed for goal branch
            lidar_hidden_size=final_lidar_hidden_size,
            num_attention_heads=final_num_attention_heads,
            fusion_hidden_sizes=hidden_layer_sizes,
            trajectory_horizon=final_horizon,
            trajectory_scale=final_trajectory_scale,
            action_history_dim=action_history_dim,
        )
        architecture_type = "lidar_attention"
        print(f"✓ LIDAR Attention network created")
        print(f"  Goal branch: (64, 64)")
        print(f"  LIDAR branch: {final_lidar_hidden_size}D with {final_num_attention_heads}-head attention")
        print(f"  Fusion: {hidden_layer_sizes} → {2*final_horizon}D")
        if action_history_dim > 0:
            print(f"  Action history: K={final_action_history_k} ({action_history_dim}D input → 32D branch)")
    elif pointnet_attention:
        from navigation.networks.student_policy_network import PointNetAttentionTrajectoryNetwork
        network = PointNetAttentionTrajectoryNetwork(
            trajectory_horizon=final_horizon, trajectory_scale=final_trajectory_scale,
            scale_outputs=True, goal_dim=goal_dim,
        )
        architecture_type = "pointnet_attention"
        print(f"✓ PointNet+Attention hybrid created (max-pool + attention → 320D fusion)")
    elif goal_conditioned:
        from navigation.networks.student_policy_network import GoalConditionedPointNetTrajectoryNetwork
        network = GoalConditionedPointNetTrajectoryNetwork(
            trajectory_horizon=final_horizon, trajectory_scale=final_trajectory_scale,
            scale_outputs=True, goal_dim=goal_dim,
            pointnet_feature_dim=pointnet_feature_dim,
        )
        architecture_type = "goal_conditioned_pointnet"
        print(f"✓ Goal-Conditioned PointNet created (goal injected into per-beam MLP → {pointnet_feature_dim}D)")
    elif multi_resolution:
        from navigation.networks.student_policy_network import MultiResolutionPointNetTrajectoryNetwork
        network = MultiResolutionPointNetTrajectoryNetwork(
            trajectory_horizon=final_horizon, trajectory_scale=final_trajectory_scale,
            scale_outputs=True, goal_dim=goal_dim,
            pointnet_feature_dim=pointnet_feature_dim,
        )
        architecture_type = "multi_resolution"
        print(f"✓ Multi-Resolution PointNet created (global + quadrant + sector max-pool → {pointnet_feature_dim}D per scale)")
    elif pointnet:
        from navigation.networks.student_policy_network import PointNetTrajectoryNetwork
        pn_hidden = (pointnet_hidden_dim, pointnet_hidden_dim)
        network = PointNetTrajectoryNetwork(
            trajectory_horizon=final_horizon, trajectory_scale=final_trajectory_scale,
            scale_outputs=True, goal_dim=goal_dim,
            pointnet_feature_dim=pointnet_feature_dim,
            pointnet_hidden_sizes=pn_hidden,
        )
        architecture_type = "pointnet"
        print(f"✓ PointNet trajectory network created (per-beam MLP + max-pool → {pointnet_feature_dim}D)")
    elif density_pointnet:
        from navigation.networks.student_policy_network import DensityAwarePointNetTrajectoryNetwork
        network = DensityAwarePointNetTrajectoryNetwork(
            trajectory_horizon=final_horizon, trajectory_scale=final_trajectory_scale,
            scale_outputs=True, goal_dim=goal_dim,
        )
        architecture_type = "density_pointnet"
        print(f"✓ Density-Aware PointNet created (PointNet + density branch)")
    elif fourier:
        from navigation.networks.student_policy_network import FourierLIDARTrajectoryNetwork
        network = FourierLIDARTrajectoryNetwork(
            trajectory_horizon=final_horizon, trajectory_scale=final_trajectory_scale,
            scale_outputs=True, goal_dim=goal_dim,
        )
        architecture_type = "fourier"
        print(f"✓ Fourier LIDAR Network created (128 random Fourier features)")
    elif histogram:
        from navigation.networks.student_policy_network import HistogramTrajectoryNetwork
        network = HistogramTrajectoryNetwork(
            trajectory_horizon=final_horizon, trajectory_scale=final_trajectory_scale,
            scale_outputs=True, goal_dim=goal_dim,
        )
        architecture_type = "histogram"
        print(f"✓ LIDAR Histogram Network created (10-bin soft histogram + stats → MLP)")
    elif circular_cnn:
        from navigation.networks.student_policy_network import CircularCNNTrajectoryNetwork
        network = CircularCNNTrajectoryNetwork(
            trajectory_horizon=final_horizon, trajectory_scale=final_trajectory_scale,
            scale_outputs=True, goal_dim=goal_dim,
        )
        architecture_type = "circular_cnn"
        print(f"✓ Circular CNN created (Conv1D with circular padding)")
    else:
        network = TrajectoryPolicyNetwork(
            hidden_layer_sizes=hidden_layer_sizes,
            trajectory_horizon=final_horizon,
            scale_outputs=True,
            trajectory_scale=final_trajectory_scale,
        )
        architecture_type = "mlp"
        print(f"✓ Trajectory network created: {hidden_layer_sizes} → {2*final_horizon}D")

    # Create trainer
    print("\nInitializing behavioral cloning trainer...")
    trainer = BehavioralCloningTrajectoryTrainer(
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
        # Auxiliary proximity task
        auxiliary_proximity=aux_proximity,
        auxiliary_weight=aux_weight,
        # Mixup
        gradient_penalty=gradient_penalty,
        collision_weight=collision_weight,
        variance_penalty=variance_penalty,
        mixup=mixup,
        mixup_alpha=mixup_alpha,
        # LIDAR augmentation
        lidar_augment=lidar_augment,
        lidar_augment_prob=lidar_augment_prob,
        lidar_augment_min_beams=lidar_augment_min_beams,
        lidar_augment_max_beams=lidar_augment_max_beams,
        goal_dim=goal_dim,
        # Beam dropout
        beam_dropout=beam_dropout,
        beam_dropout_prob=beam_dropout_prob,
        beam_dropout_min_beams=beam_dropout_min_beams,
        beam_dropout_max_beams=beam_dropout_max_beams,
        # Gaussian noise
        lidar_noise=lidar_noise,
        lidar_noise_std=lidar_noise_std,
        lidar_noise_prob=lidar_noise_prob,
    )
    print("✓ Trainer initialized")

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
    print("  1. Evaluate trajectory prediction policy:")
    print(f"     python src/navigation/imitation/forest/eval_forest_student.py \\")
    print(f"       {trainer.checkpoints_dir / 'best'} \\")
    print(f"       --trajectory-mode --horizon {final_horizon} --num-episodes 100")
    print()
    print("  2. Compare with velocity prediction baseline:")
    print(f"     python src/navigation/imitation/forest/eval_forest_student.py \\")
    print(f"       data/navigation/imitation/training/forest/bc_training_TIMESTAMP/checkpoints/best \\")
    print(f"       --num-episodes 100")
    print("="*70)


if __name__ == "__main__":
    app()
