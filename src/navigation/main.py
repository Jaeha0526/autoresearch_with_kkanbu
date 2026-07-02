#!/usr/bin/env python3
"""Unified CLI interface for navigation training, evaluation, and video generation.

Training Commands:
    python main.py train ppo [config_path]           # Online RL (PPO)
    python main.py train pil-control [dataset_path]  # PIL velocity prediction
    python main.py train pil-trajectory [dataset_path]  # PIL trajectory prediction
    python main.py train iql [dataset_path]          # Offline RL (IQL)

Evaluation Commands:
    python main.py evaluate [config_path]            # Evaluate navigation policy
    python main.py list-envs                         # List available environments
"""

import os
import sys
import json
import typer
from pathlib import Path
from datetime import datetime
import importlib
from typing import Tuple, Optional

import jax.numpy as jp
from rich.console import Console
from rich.table import Table
from rich.progress import Progress, SpinnerColumn, TextColumn

from ml_collections import config_dict
from mujoco_playground import registry

import envs

from training.trainer import Trainer
from evaluation.evaluator import Evaluator

app = typer.Typer(help="Navigation CLI - Train and evaluate navigation policies")
train_app = typer.Typer(help="Train navigation policies using various algorithms")
app.add_typer(train_app, name="train")
console = Console()

@app.command()
def list_envs() -> None:
    """
    List all available navigation environments. Run this function via
    `python src/locomotion/main.py list-envs`.
    """
    environments = envs.ALL_ENVS
    table = Table(title="Available Navigation Environments")
    table.add_column("Environment Name", style="cyan")
    
    for env_name in environments:
        table.add_row(env_name)
    
    console.print(table)

def _get_config(
    config_path: str
) -> Tuple[config_dict.ConfigDict, config_dict.ConfigDict]:
    config_path = config_path.replace("/", ".").replace(".py", "")
    config = importlib.import_module(config_path)
    return config
    
@train_app.command("ppo")
def train_ppo(
    config_path: str = typer.Argument(
        "configs/Go1NavigationForestEnvV3/room_30_30/pure_rl/training_config.py",
        help="Path to config file relative to main.py"
    ),
) -> None:
    """Train a navigation policy using PPO (online reinforcement learning).

    This is the standard online RL training approach where the agent learns
    by interacting with the environment in real-time.

    Example:
        python main.py train ppo configs/Go1NavigationForestEnvV3/room_30_30/pure_rl/training_config.py
    """
    config = _get_config(config_path)
    env_name = config.ENV_NAME
    env_config = config.ENV_CONFIG if config.ENV_CONFIG is not None else envs.get_default_config(env_name)
    rl_config = config.RL_CONFIG
    locomotion_checkpoint = config.LOCOMOTION_CHECKPOINT
    log_path = config.LOG_PATH
    strategy = env_config.strategy
    
    # Extract hyperparameter config path if it exists
    hparam_config_path = getattr(config, 'HPARAM_CONFIG_PATH')
    
    current_dir = os.getcwd() # Get current working directory
    # os.path.join (not an f-string) so an already-ABSOLUTE path passes through
    # unchanged, while a relative path still resolves against cwd. R5 worktrees fork
    # from the stripped lite_round5 tree (no example_data/ or data/), so SLURM scripts
    # inject absolute main-tree / OUTPUTS paths — f"{cwd}/{abs}" would corrupt them.
    locomotion_checkpoint = os.path.join(current_dir, locomotion_checkpoint)

    console.print(f"[cyan]Using num_timesteps from config: {rl_config.num_timesteps:,}[/cyan]")
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S") # Generate timestamp once for consistent naming

    # Provide absolute path to restore checkpoint if specified
    if config.RESTORE_CHECKPOINT_PATH is not None:
        rl_config.restore_checkpoint_path = os.path.join(current_dir, config.RESTORE_CHECKPOINT_PATH)
        print(f"Restoring training from checkpoint: {rl_config.restore_checkpoint_path}")

    # Provide absolute path to where all checkpoints will be saved
    if env_name == "Go1NavigationForestEnvV5":
        observation_size = 75
    elif env_name == "Go1NavigationEnvV5":
        observation_size = 11
    elif env_name == "Go1NavigationForestEnvV3":
        observation_size = 66
    else:
        observation_size = 75  # Default to V5
    rl_config.save_checkpoint_path = os.path.join(current_dir, log_path, strategy, f"{observation_size}D", f"{env_name}_{timestamp}", "training", "checkpoints")
    env_config.plot_path = os.path.join(current_dir, log_path, f"{env_name}_{timestamp}", "training", "plots")
    console.print(f"[green]Checkpoints will be saved to: {rl_config.save_checkpoint_path}[/green]")
    console.print(f"[green]Plots will be saved to: {env_config.plot_path}")
    
    # Initialize trainer
    trainer = Trainer(
        env_name=env_name,
        env_config=env_config,
        rl_config=rl_config,
        locomotion_checkpoint=locomotion_checkpoint,
        hparam_config_path=hparam_config_path,
    )

    # Run training
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        progress.add_task(description="Training policy...", total=None)
        
        make_inference_fn, params, metrics = trainer.train()
    
    console.print("[bold green]Training completed successfully![/bold green]")
    console.print(f"Final reward: {metrics.get('eval/episode_reward', 'N/A')}")

    if trainer.checkpoints_path:
        latest_checkpoint = trainer.get_latest_checkpoint()
        console.print(f"Latest checkpoint: {latest_checkpoint}")
        best_checkpoint = trainer.get_best_checkpoint()
        if best_checkpoint:
            console.print(f"[bold cyan]Best checkpoint: {best_checkpoint} (reward: {trainer.best_reward:.3f})[/bold cyan]")
            console.print(f"  → You can use '{best_checkpoint}' for evaluation")
    else:
        console.print("[bold yellow]Checkpointing was disabled[/bold yellow]")


@train_app.command("pil-control")
def train_pil_control(
    dataset_path: str = typer.Argument(
        ...,
        help="Path to HDF5 dataset from expert demonstrations"
    ),
    config: Optional[str] = typer.Option(
        None, "--config", "-cfg",
        help="Path to YAML config file. CLI options override config file values."
    ),
    num_steps: Optional[int] = typer.Option(
        None, "--num-steps", "-n",
        help="Number of training steps (gradient updates)"
    ),
    batch_size: Optional[int] = typer.Option(
        None, "--batch-size", "-b",
        help="Batch size for training"
    ),
    learning_rate: Optional[float] = typer.Option(
        None, "--learning-rate", "-lr",
        help="Adam optimizer learning rate"
    ),
    hidden_sizes: Optional[str] = typer.Option(
        None, "--hidden-sizes", "-hs",
        help="Comma-separated hidden layer sizes (e.g., '512,256,128')"
    ),
    save_dir: Optional[str] = typer.Option(
        None, "--save-dir", "-s",
        help="Directory to save checkpoints and logs"
    ),
    lr_schedule: Optional[str] = typer.Option(
        None, "--lr-schedule",
        help="Learning rate schedule: 'constant', 'cosine', 'linear', 'reduce_on_plateau'"
    ),
    resume_from: Optional[str] = typer.Option(
        None, "--resume-from", "-r",
        help="Path to checkpoint directory to resume training from"
    ),
    seed: Optional[int] = typer.Option(
        None, "--seed",
        help="Random seed for reproducibility"
    ),
    no_early_stopping: bool = typer.Option(
        False, "--no-early-stopping",
        help="Disable early stopping"
    ),
    warmup_steps: Optional[int] = typer.Option(
        None, "--warmup-steps",
        help="Number of linear warmup steps (0 to disable)"
    ),
    min_lr_ratio: Optional[float] = typer.Option(
        None, "--min-lr-ratio",
        help="Minimum LR as fraction of peak LR (for cosine/linear/reduce_on_plateau)"
    ),
    patience: Optional[int] = typer.Option(
        None, "--patience",
        help="Number of evaluations without improvement before early stopping (default: 20)"
    ),
    min_improvement: Optional[float] = typer.Option(
        None, "--min-improvement",
        help="Minimum relative improvement threshold (e.g., 0.001 = 0.1%)"
    ),
    val_split: Optional[float] = typer.Option(
        None, "--val-split", "-v",
        help="Fraction of data for validation"
    ),
    eval_freq: Optional[int] = typer.Option(
        None, "--eval-freq", "-e",
        help="Evaluate on validation set every N steps"
    ),
    checkpoint_freq: Optional[int] = typer.Option(
        None, "--checkpoint-freq", "-c",
        help="Save checkpoint every N steps"
    ),
    plateau_factor: Optional[float] = typer.Option(
        None, "--plateau-factor",
        help="Factor to multiply LR by when reducing (for reduce_on_plateau, default: 0.5)"
    ),
    plateau_patience: Optional[int] = typer.Option(
        None, "--plateau-patience",
        help="Evaluations without improvement before reducing LR (for reduce_on_plateau, default: 5)"
    ),
) -> None:
    """Train PIL velocity prediction (behavioral cloning).

    The student learns to map observations (goal direction, distance, robot pose, LIDAR)
    to velocity commands (vx, vy, vyaw) by minimizing MSE with expert actions.

    Example:
        python main.py train pil-control data/demos.hdf5 --num-steps 150000
    """
    # Import and call the training function from the existing script
    from imitation.forest.train_forest_student import main as train_bc_main, load_config_from_yaml
    from imitation.bc_trainer.bc_trainer import BehavioralCloningTrainer
    from networks.student_policy_network import StudentPolicyNetwork
    from configs.pil_forest_config import TRAINING_CONFIG
    import yaml

    console.print("[bold blue]PIL Control Training (Behavioral Cloning)[/bold blue]")

    # Load config from file if provided
    if config is not None:
        config_path = Path(config)
        if not config_path.exists():
            console.print(f"[red]Error: Config file not found at {config_path}[/red]")
            return
        console.print(f"Loading config from: {config_path}")
        cfg = load_config_from_yaml(str(config_path))
    else:
        cfg = {}

    # Resolve final values: CLI > config file > default
    final_num_steps = num_steps if num_steps is not None else cfg.get('num_steps', TRAINING_CONFIG.num_steps)
    final_batch_size = batch_size if batch_size is not None else cfg.get('batch_size', TRAINING_CONFIG.batch_size)
    final_learning_rate = learning_rate if learning_rate is not None else cfg.get('learning_rate', TRAINING_CONFIG.learning_rate)
    final_hidden_sizes = hidden_sizes if hidden_sizes is not None else cfg.get('hidden_sizes', ",".join(map(str, TRAINING_CONFIG.hidden_layer_sizes)))
    final_save_dir = save_dir if save_dir is not None else cfg.get('save_dir', TRAINING_CONFIG.save_dir)
    final_seed = seed if seed is not None else cfg.get('seed', TRAINING_CONFIG.seed)
    final_lr_schedule = lr_schedule if lr_schedule is not None else cfg.get('lr_schedule', 'constant')
    final_resume_from = resume_from if resume_from is not None else cfg.get('resume_from', None)
    final_early_stopping = not no_early_stopping and cfg.get('early_stopping', True)
    final_warmup_steps = warmup_steps if warmup_steps is not None else cfg.get('warmup_steps', 0)
    final_min_lr_ratio = min_lr_ratio if min_lr_ratio is not None else cfg.get('min_lr_ratio', 0.01)
    final_patience = patience if patience is not None else cfg.get('patience', 20)
    final_min_improvement = min_improvement if min_improvement is not None else cfg.get('min_improvement', 0.001)
    final_val_split = val_split if val_split is not None else cfg.get('validation_split', TRAINING_CONFIG.validation_split)
    final_eval_freq = eval_freq if eval_freq is not None else cfg.get('eval_frequency', TRAINING_CONFIG.eval_frequency)
    final_checkpoint_freq = checkpoint_freq if checkpoint_freq is not None else cfg.get('checkpoint_frequency', TRAINING_CONFIG.checkpoint_frequency)
    final_plateau_factor = plateau_factor if plateau_factor is not None else cfg.get('plateau_factor', 0.5)
    final_plateau_patience = plateau_patience if plateau_patience is not None else cfg.get('plateau_patience', 5)

    # Parse hidden layer sizes
    hidden_layer_sizes = tuple(map(int, final_hidden_sizes.split(",")))

    console.print(f"Dataset: {dataset_path}")
    console.print(f"Training steps: {final_num_steps:,}")
    console.print(f"Batch size: {final_batch_size}")
    console.print(f"Learning rate: {final_learning_rate}")
    console.print(f"LR schedule: {final_lr_schedule}")
    console.print(f"Network: {hidden_layer_sizes}")

    # Check dataset exists
    dataset_path_obj = Path(dataset_path)
    if not dataset_path_obj.exists():
        console.print(f"[red]Error: Dataset not found at {dataset_path_obj}[/red]")
        return

    # Create student network
    network = StudentPolicyNetwork(
        hidden_layer_sizes=hidden_layer_sizes,
        action_size=3,
        scale_outputs=True,
    )

    # Create trainer
    trainer = BehavioralCloningTrainer(
        network=network,
        dataset_path=str(dataset_path_obj),
        learning_rate=final_learning_rate,
        batch_size=final_batch_size,
        validation_split=final_val_split,
        save_dir=final_save_dir,
        checkpoint_frequency=final_checkpoint_freq,
        seed=final_seed,
        num_steps=final_num_steps,
        lr_schedule=final_lr_schedule,
        warmup_steps=final_warmup_steps,
        min_lr_ratio=final_min_lr_ratio,
        plateau_factor=final_plateau_factor,
        plateau_patience=final_plateau_patience,
        patience=final_patience,
        min_improvement=final_min_improvement,
        early_stopping=final_early_stopping,
    )

    # Resume if specified
    if final_resume_from is not None:
        resume_path = Path(final_resume_from)
        if resume_path.exists():
            console.print(f"Resuming from: {resume_path}")
            trainer.load_checkpoint(str(resume_path))
        else:
            console.print(f"[red]Warning: Checkpoint not found at {resume_path}[/red]")

    # Train
    with Progress(SpinnerColumn(), TextColumn("[progress.description]{task.description}"), console=console) as progress:
        progress.add_task(description="Training PIL control policy...", total=None)
        trainer.train(num_steps=final_num_steps, eval_frequency=final_eval_freq)

    console.print("[bold green]PIL Control training completed![/bold green]")
    console.print(f"Best checkpoint: {trainer.checkpoints_dir / 'best'}")


@train_app.command("pil-trajectory")
def train_pil_trajectory(
    dataset_path: str = typer.Argument(
        ...,
        help="Path to HDF5 dataset with trajectory targets"
    ),
    config: Optional[str] = typer.Option(
        None, "--config", "-cfg",
        help="Path to YAML config file. CLI options override config file values."
    ),
    num_steps: Optional[int] = typer.Option(
        None, "--num-steps", "-n",
        help="Number of training steps (gradient updates)"
    ),
    batch_size: Optional[int] = typer.Option(
        None, "--batch-size", "-b",
        help="Batch size for training"
    ),
    learning_rate: Optional[float] = typer.Option(
        None, "--learning-rate", "-lr",
        help="Adam optimizer learning rate"
    ),
    hidden_sizes: Optional[str] = typer.Option(
        None, "--hidden-sizes", "-hs",
        help="Comma-separated hidden layer sizes (e.g., '512,256,128')"
    ),
    horizon: Optional[int] = typer.Option(
        None, "--horizon", "-H",
        help="Trajectory horizon (number of waypoints to predict)"
    ),
    trajectory_scale: Optional[float] = typer.Option(
        None, "--trajectory-scale",
        help="Max waypoint distance for output scaling (meters)"
    ),
    save_dir: Optional[str] = typer.Option(
        None, "--save-dir", "-s",
        help="Directory to save checkpoints and logs"
    ),
    lr_schedule: Optional[str] = typer.Option(
        None, "--lr-schedule",
        help="Learning rate schedule: 'constant', 'cosine', 'linear', 'reduce_on_plateau'"
    ),
    resume_from: Optional[str] = typer.Option(
        None, "--resume-from", "-r",
        help="Path to checkpoint directory to resume training from"
    ),
    seed: Optional[int] = typer.Option(
        None, "--seed",
        help="Random seed for reproducibility"
    ),
    no_early_stopping: bool = typer.Option(
        False, "--no-early-stopping",
        help="Disable early stopping"
    ),
) -> None:
    """Train PIL trajectory prediction (behavioral cloning).

    The student learns to predict H future waypoints in robot-relative frame.
    At inference time, a pure pursuit controller converts predicted trajectories to velocities.

    Example:
        python main.py train pil-trajectory data/demos_traj.hdf5 --horizon 10
    """
    from imitation.bc_trainer.bc_trainer_trajectory import BehavioralCloningTrajectoryTrainer
    from networks.student_policy_network import TrajectoryPolicyNetwork
    from configs.pil_forest_trajectory_config import TRAINING_CONFIG
    import h5py
    import yaml

    console.print("[bold blue]PIL Trajectory Training (Behavioral Cloning)[/bold blue]")

    # Load config from file if provided
    cfg = {}
    if config is not None:
        config_path = Path(config)
        if not config_path.exists():
            console.print(f"[red]Error: Config file not found at {config_path}[/red]")
            return
        with open(config_path, 'r') as f:
            cfg = yaml.safe_load(f)

    # Resolve final values
    final_num_steps = num_steps if num_steps is not None else cfg.get('num_steps', TRAINING_CONFIG.num_steps)
    final_batch_size = batch_size if batch_size is not None else cfg.get('batch_size', TRAINING_CONFIG.batch_size)
    final_learning_rate = learning_rate if learning_rate is not None else cfg.get('learning_rate', TRAINING_CONFIG.learning_rate)
    final_hidden_sizes = hidden_sizes if hidden_sizes is not None else cfg.get('hidden_sizes', ",".join(map(str, TRAINING_CONFIG.hidden_layer_sizes)))
    final_horizon = horizon if horizon is not None else cfg.get('horizon', TRAINING_CONFIG.trajectory_horizon)
    final_trajectory_scale = trajectory_scale if trajectory_scale is not None else cfg.get('trajectory_scale', TRAINING_CONFIG.trajectory_scale)
    final_save_dir = save_dir if save_dir is not None else cfg.get('save_dir', TRAINING_CONFIG.save_dir)
    final_seed = seed if seed is not None else cfg.get('seed', TRAINING_CONFIG.seed)
    final_lr_schedule = lr_schedule if lr_schedule is not None else cfg.get('lr_schedule', 'constant')
    final_resume_from = resume_from if resume_from is not None else cfg.get('resume_from', None)
    final_early_stopping = not no_early_stopping and cfg.get('early_stopping', True)

    hidden_layer_sizes = tuple(map(int, final_hidden_sizes.split(",")))

    console.print(f"Dataset: {dataset_path}")
    console.print(f"Training steps: {final_num_steps:,}")
    console.print(f"Horizon: {final_horizon} waypoints")

    # Check dataset exists
    dataset_path_obj = Path(dataset_path)
    if not dataset_path_obj.exists():
        console.print(f"[red]Error: Dataset not found at {dataset_path_obj}[/red]")
        return

    # Verify trajectory dataset
    with h5py.File(dataset_path_obj, 'r') as f:
        if 'trajectories' not in f:
            console.print("[red]Error: Dataset does not contain 'trajectories' field[/red]")
            return
        dataset_horizon = f['trajectories'].shape[1] // 2
        if dataset_horizon != final_horizon:
            console.print(f"[yellow]Warning: Dataset horizon ({dataset_horizon}) != --horizon ({final_horizon})[/yellow]")
            final_horizon = dataset_horizon

    # Create network
    network = TrajectoryPolicyNetwork(
        hidden_layer_sizes=hidden_layer_sizes,
        trajectory_horizon=final_horizon,
        scale_outputs=True,
        trajectory_scale=final_trajectory_scale,
    )

    # Create trainer
    trainer = BehavioralCloningTrajectoryTrainer(
        network=network,
        dataset_path=str(dataset_path_obj),
        learning_rate=final_learning_rate,
        batch_size=final_batch_size,
        validation_split=cfg.get('validation_split', TRAINING_CONFIG.validation_split),
        save_dir=final_save_dir,
        checkpoint_frequency=cfg.get('checkpoint_frequency', TRAINING_CONFIG.checkpoint_frequency),
        seed=final_seed,
        num_steps=final_num_steps,
        lr_schedule=final_lr_schedule,
        warmup_steps=cfg.get('warmup_steps', 0),
        min_lr_ratio=cfg.get('min_lr_ratio', 0.01),
        patience=cfg.get('patience', 20),
        min_improvement=cfg.get('min_improvement', 0.001),
        early_stopping=final_early_stopping,
    )

    # Resume if specified
    if final_resume_from is not None:
        resume_path = Path(final_resume_from)
        if resume_path.exists():
            trainer.load_checkpoint(str(resume_path))

    # Train
    with Progress(SpinnerColumn(), TextColumn("[progress.description]{task.description}"), console=console) as progress:
        progress.add_task(description="Training PIL trajectory policy...", total=None)
        trainer.train(num_steps=final_num_steps, eval_frequency=cfg.get('eval_frequency', TRAINING_CONFIG.eval_frequency))

    console.print("[bold green]PIL Trajectory training completed![/bold green]")
    console.print(f"Best checkpoint: {trainer.checkpoints_dir / 'best'}")


@train_app.command("iql")
def train_iql(
    dataset_path: str = typer.Argument(
        ...,
        help="Path to HDF5 dataset with expert demonstrations"
    ),
    config: Optional[str] = typer.Option(
        None, "--config", "-c",
        help="Path to YAML config file. CLI options override config values."
    ),
    expectile: Optional[float] = typer.Option(
        None, "--expectile",
        help="Expectile tau for value learning. Higher = more aggressive (default: 0.7)"
    ),
    temperature: Optional[float] = typer.Option(
        None, "--temperature",
        help="Inverse temperature beta for policy extraction (default: 3.0)"
    ),
    num_steps: Optional[int] = typer.Option(
        None, "--num-steps", "-n",
        help="Number of training steps (default: 100000)"
    ),
    batch_size: Optional[int] = typer.Option(
        None, "--batch-size", "-b",
        help="Batch size (default: 256)"
    ),
    learning_rate: Optional[float] = typer.Option(
        None, "--learning-rate", "-lr",
        help="Learning rate (default: 3e-4)"
    ),
    discount: Optional[float] = typer.Option(
        None, "--discount", "-g",
        help="Discount factor gamma (default: 0.99)"
    ),
    lr_schedule: Optional[str] = typer.Option(
        None, "--lr-schedule",
        help="LR schedule: constant, cosine, linear (default: constant)"
    ),
    save_dir: Optional[str] = typer.Option(
        None, "--save-dir", "-s",
        help="Directory to save checkpoints"
    ),
    seed: Optional[int] = typer.Option(
        None, "--seed",
        help="Random seed (default: 42)"
    ),
    eval_frequency: Optional[int] = typer.Option(
        None, "--eval-freq",
        help="Evaluation frequency in steps (default: 500)"
    ),
    patience: Optional[int] = typer.Option(
        None, "--patience",
        help="Early stopping patience (default: 20)"
    ),
    no_early_stopping: bool = typer.Option(
        False, "--no-early-stopping",
        help="Disable early stopping"
    ),
) -> None:
    """Train IQL (Implicit Q-Learning) - pure offline RL.

    IQL avoids querying out-of-distribution actions via expectile regression.
    This is a pure offline RL algorithm with NO behavioral cloning component.

    Example:
        python main.py train iql data/demos.hdf5 --expectile 0.7 --temperature 3.0
    """
    from training.offline_rl.trainers.iql_trainer import IQLTrainer
    import yaml
    import h5py

    console.print("[bold blue]IQL Training (Implicit Q-Learning)[/bold blue]")
    console.print("[yellow]NOTE: IQL has NO behavioral cloning component - pure RL![/yellow]")

    # Check dataset exists
    if not Path(dataset_path).exists():
        console.print(f"[red]Error: Dataset not found at {dataset_path}[/red]")
        return

    # Detect trajectory mode
    with h5py.File(dataset_path, 'r') as f:
        is_trajectory_mode = 'trajectories' in f
    console.print(f"Data mode: {'TRAJECTORY' if is_trajectory_mode else 'VELOCITY'}")

    # Load config from file if provided
    cfg = {}
    if config is not None:
        config_path = Path(config)
        if not config_path.exists():
            console.print(f"[red]Error: Config file not found at {config_path}[/red]")
            return
        with open(config_path, 'r') as f:
            cfg = yaml.safe_load(f)

    # Determine reward type
    final_reward_type = cfg.get('reward_type', 'path_following' if is_trajectory_mode else 'combined')

    # Build trainer kwargs
    trainer_kwargs = {
        'dataset_path': dataset_path,
        'expectile': expectile if expectile is not None else cfg.get('expectile', 0.7),
        'temperature': temperature if temperature is not None else cfg.get('temperature', 3.0),
        'num_steps': num_steps if num_steps is not None else cfg.get('num_steps', 100000),
        'batch_size': batch_size if batch_size is not None else cfg.get('batch_size', 256),
        'learning_rate': learning_rate if learning_rate is not None else cfg.get('learning_rate', 3e-4),
        'discount': discount if discount is not None else cfg.get('discount', 0.99),
        'lr_schedule': lr_schedule if lr_schedule is not None else cfg.get('lr_schedule', 'constant'),
        'save_dir': save_dir if save_dir is not None else cfg.get('save_dir', 'data/navigation/offline_rl/training/iql'),
        'seed': seed if seed is not None else cfg.get('seed', 42),
        'patience': patience if patience is not None else cfg.get('patience', 20),
        'early_stopping': not no_early_stopping and cfg.get('early_stopping', True),
        'reward_type': final_reward_type,
        'target_update_rate': cfg.get('target_update_rate', 0.005),
        'warmup_steps': cfg.get('warmup_steps', 0),
        'min_lr_ratio': cfg.get('min_lr_ratio', 0.01),
        'min_improvement': cfg.get('min_improvement', 0.001),
        'checkpoint_frequency': cfg.get('checkpoint_frequency', 5000),
        # Architecture forwarding (was missing → actor defaulted to (256,256),
        # violating the round5 immutable core policy MLP (512,256,128); see
        # autoresearch_round5 program.md §5). The actor now defaults to the
        # immutable so a bare `train iql` is compliant; critic/value are auxiliary
        # value nets (free). Override any of these via the --config YAML.
        'actor_hidden_sizes': tuple(cfg.get('actor_hidden_sizes', [512, 256, 128])),
        'critic_hidden_sizes': tuple(cfg.get('critic_hidden_sizes', [256, 256, 256])),
        'value_hidden_sizes': tuple(cfg.get('value_hidden_sizes', [256, 256, 256])),
        'use_attention': cfg.get('use_attention', False),
        # Reward-shaping params (e.g. collision_penalty_value) forwarded to the reward fn.
        'reward_kwargs': cfg.get('reward_kwargs', {}),
    }

    final_eval_freq = eval_frequency if eval_frequency is not None else cfg.get('eval_frequency', 500)

    console.print(f"Dataset: {dataset_path}")
    console.print(f"Training steps: {trainer_kwargs['num_steps']:,}")
    console.print(f"Expectile (tau): {trainer_kwargs['expectile']}")
    console.print(f"Temperature (beta): {trainer_kwargs['temperature']}")

    # Create trainer
    trainer = IQLTrainer(**trainer_kwargs)

    # Train
    with Progress(SpinnerColumn(), TextColumn("[progress.description]{task.description}"), console=console) as progress:
        progress.add_task(description="Training IQL policy...", total=None)
        trainer.train(num_steps=trainer_kwargs['num_steps'], eval_frequency=final_eval_freq)

    console.print("[bold green]IQL training completed![/bold green]")
    console.print(f"Best checkpoint: {trainer.checkpoints_dir / 'best'}")


@app.command()
def evaluate(
    config_path: str = typer.Argument(
        "configs/Go1NavigationForestEnvV3/room_30_30/pure_rl/evaluation_config.py",
        help="Path to config file relative to main.py"
    ),
    skip_completed: bool = typer.Option(
        False, "--skip-completed",
        help="Skip tests that already have a metrics.json in their results directory"
    ),
    checkpoint: str = typer.Option(
        None, "--checkpoint",
        help="Override EVAL_CONFIG.navigation_checkpoint — the trained nav policy to evaluate "
             "(absolute or repo-relative). This makes `main.py evaluate <config> --checkpoint "
             "<ckpt>` the SINGLE eval path for every paradigm (pure_rl / privileged_rl / "
             "offline_rl / pil_control / pil_trajectory), so no standalone harness is needed."
    ),
    output_dir: str = typer.Option(
        None, "--output-dir",
        help="Override EVAL_CONFIG.results_dir — directory for eval outputs."
    ),
    density_only: bool = typer.Option(
        False, "--density-only",
        help="Run ONLY the 6-density sweep (the composite / anchor comparison) and skip the "
             "circle_radius / room_size / shape generalization sweeps. The loop's per-batch eval "
             "wants this; the full suite is for standalone generalization analysis."
    ),
) -> None:
    """Evaluate a navigation policy."""
    # Load evaluation config to get display information and defaults
    config_path_module = config_path.replace("/", ".").replace(".py", "")
    config = importlib.import_module(config_path_module)

    # CLI overrides — the unified eval path: point evaluator.py at any checkpoint / output
    # without editing the config's <TIMESTAMP> placeholder.
    if checkpoint is not None:
        config.EVAL_CONFIG.navigation_checkpoint = checkpoint
    if output_dir is not None:
        config.EVAL_CONFIG.results_dir = output_dir

    locomotion_checkpoint = config.EVAL_CONFIG.locomotion_checkpoint
    navigation_checkpoint = config.EVAL_CONFIG.navigation_checkpoint

    # Provide absolute paths to checkpoints (leave already-absolute paths, e.g. a --checkpoint override, untouched)
    current_dir = os.getcwd() # Get current working directory
    config.EVAL_CONFIG.locomotion_checkpoint = (
        locomotion_checkpoint if os.path.isabs(locomotion_checkpoint)
        else f"{current_dir}/{locomotion_checkpoint}")
    config.EVAL_CONFIG.navigation_checkpoint = (
        navigation_checkpoint if os.path.isabs(navigation_checkpoint)
        else f"{current_dir}/{navigation_checkpoint}")

    # Get iterable configs (with defaults for backward compatibility)
    intensities = getattr(config.EVAL_CONFIG, 'intensities', [])
    circle_radii = getattr(config.EVAL_CONFIG, 'circle_radii', [])
    room_sizes = getattr(config.EVAL_CONFIG, 'room_sizes', [])
    shape_configs = getattr(config.EVAL_CONFIG, 'shape_configs', [])

    # --density-only: keep just the obstacle-density sweep (composite/anchor comparison),
    # drop the radius/room/shape generalization sweeps.
    if density_only:
        circle_radii, room_sizes, shape_configs = [], [], []

    # Store default intensity and circle radius for reset between tests
    # (contributed by Eloise - prevents cross-contamination between intensity/circle_radius tests)
    default_intensity = config.ENV_CONFIG.obstacle_config.intensity
    if hasattr(config.ENV_CONFIG.obstacle_config, 'shape_config'):
        default_circle_radius = config.ENV_CONFIG.obstacle_config.shape_config.circle_radius
    else:
        default_circle_radius = getattr(config.ENV_CONFIG.obstacle_config, 'radius', 0.3)
    
    # Store default room size for reset between tests
    default_room_xdim = config.EVAL_CONFIG.room_xdim
    default_room_ydim = config.EVAL_CONFIG.room_ydim

    # Store original results_dir for building test-specific paths
    base_results_dir = config.EVAL_CONFIG.results_dir

    def run_single_evaluation(test_name: str = None, use_underscore: bool = False):
        """Run a single evaluation with current config settings.

        Args:
            test_name: Name for this test, used in results directory path
            use_underscore: If True, use underscore separator (dir_name), else use slash (dir/name)
        """
        # Update results_dir based on test_name
        if test_name:
            separator = "_" if use_underscore else "/"
            config.EVAL_CONFIG.results_dir = f"{base_results_dir}{separator}{test_name}"
        else:
            config.EVAL_CONFIG.results_dir = base_results_dir

        # Skip if already completed and --skip-completed is set
        if skip_completed:
            metrics_path = os.path.join(config.EVAL_CONFIG.results_dir, "metrics.json")
            if os.path.exists(metrics_path):
                console.print(f"[yellow]Skipping {test_name or 'default'} - already completed (metrics.json exists)[/yellow]")
                return True

        evaluator = Evaluator(config=config)
        success = evaluator.evaluate()
        console.print(f"Evaluation {test_name or 'default'}: {'Success' if success else 'Failed'}")
        return success

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        progress.add_task(description="Running evaluation...", total=None)

        # Check if any iterables are specified
        has_iterables = any([intensities, circle_radii, room_sizes, shape_configs])
        if not has_iterables:
            # No iterables - run single evaluation with default settings
            # Use underscore separator to match legacy naming: results_dir_default_obstacles
            run_single_evaluation("default_obstacles", use_underscore=True)
        else:
            # Run evaluations for each iterable parameter
            # ORDER: 1. Intensities first, 2. Obstacle size, 3. Room size
            
            for intensity in intensities:
                # Reset circle radius to default when varying intensity
                config.EVAL_CONFIG.circle_radius = float(default_circle_radius)
                config.EVAL_CONFIG.intensity = intensity
                test_name = f"density/intensity_{str(intensity).replace('.', '_')}"
                run_single_evaluation(test_name)

            for circle_radius in circle_radii:
                # Reset intensity to default when varying circle radius
                config.EVAL_CONFIG.intensity = float(default_intensity)
                config.EVAL_CONFIG.circle_radius = float(circle_radius)
                test_name = f"obstacle_size/circle_radius_{str(circle_radius).replace('.', '_')}"
                run_single_evaluation(test_name)

            for room_size in room_sizes:
                # room_size can be a dict like {"name": "room_10x10", "room_xdim": 10, "room_ydim": 10}
                # or a tuple/list like (10, 10)
                if isinstance(room_size, dict):
                    test_name = room_size.get('name', f"room_{room_size['room_xdim']}x{room_size['room_ydim']}")
                    config.EVAL_CONFIG.room_xdim = room_size['room_xdim']
                    config.EVAL_CONFIG.room_ydim = room_size['room_ydim']
                    room_xdim, room_ydim = room_size['room_xdim'], room_size['room_ydim']
                else:
                    # Assume tuple/list (xdim, ydim)
                    config.EVAL_CONFIG.room_xdim = room_size[0]
                    config.EVAL_CONFIG.room_ydim = room_size[1]
                    test_name = f"room_{room_size[0]}x{room_size[1]}"
                    room_xdim, room_ydim = room_size[0], room_size[1]
                
                # Update distance bins based on current room size
                diagonal_distance = (room_xdim**2 + room_ydim**2) ** 0.5
                config.EVAL_CONFIG.distance_bins = [5 * i for i in range(0, round(diagonal_distance // 5) + 1)]
                
                run_single_evaluation(test_name)

            for shape_config in shape_configs:
                # Reset room size to default before shape evaluation
                config.EVAL_CONFIG.room_xdim = default_room_xdim
                config.EVAL_CONFIG.room_ydim = default_room_ydim
                # Update distance bins based on default room size
                diagonal_distance = (default_room_xdim**2 + default_room_ydim**2) ** 0.5
                config.EVAL_CONFIG.distance_bins = [5 * i for i in range(0, round(diagonal_distance // 5) + 1)]
                
                # shape_config is a dict like {"name": "shape_circle", "circle_prob": 1.0, ...}
                test_name = shape_config.get('name', 'shape_custom')
                # Update shape_config in EVAL_CONFIG
                if hasattr(config.EVAL_CONFIG, 'shape_config'):
                    for key, value in shape_config.items():
                        if key != 'name' and hasattr(config.EVAL_CONFIG.shape_config, key):
                            setattr(config.EVAL_CONFIG.shape_config, key, value)
                run_single_evaluation(test_name)

    # # Display summary
    # metrics = results['metrics']
    # console.print("\n[bold green]Evaluation completed successfully![/bold green]")

    # # Report where outputs were saved
    # eval_config = config.EVAL_CONFIG
    # console.print(f"[bold green]Results saved to {eval_config.results_dir}[/bold green]")

    # if eval_config.save_plots:
    #     plots_dir = eval_config.plot_dir
    #     console.print(f"[bold green]Plots saved to {eval_config.plot_dir}/*.png[/bold green]")

    # print_metrics(metrics)

def print_metrics(metrics: dict) -> None:
    metrics_table = Table(title="Navigation Evaluation Metrics")
    metrics_table.add_column("Metric", style="cyan")
    metrics_table.add_column("Value", style="green")

    metrics_table.add_row("Success Rate", f"{metrics['overall_success_rate']:.1f}%")
    metrics_table.add_row("Avg Time to Goal", f"{metrics['time_to_goal']['mean']:.1f} steps")
    metrics_table.add_row("Path Efficiency", f"{metrics['path_efficiency']['mean']:.3f}")
    metrics_table.add_row("Distance Improvement", f"{metrics['distance_improvement']['mean']:.2f}m")

    console.print(metrics_table)

    # Success by distance
    distance_table = Table(title="Success by Distance")
    distance_table.add_column("Distance Range", style="cyan")
    distance_table.add_column("Success Rate", style="green")
    distance_table.add_column("Episodes", style="yellow")

    for dist_range, stats in metrics['success_by_distance'].items():
        distance_table.add_row(
            dist_range,
            f"{stats['success_rate']:.1f}%",
            f"{stats['successful']}/{stats['total']}"
        )

    console.print(distance_table)

@app.command
def generate_video(args) -> None:
    """Generate navigation video."""
    console.print(f"[bold blue]Generating video[/bold blue]")
    console.print(f"[bold blue]Generating video[/bold blue]")
    
    video_type = args.type
    
    # Generate output path if not provided
    output_path = args.output
    if not output_path:
        # Extract model names from checkpoint paths
        nav_model_name = ""
        loc_model_name = ""
        
        # Extract navigation model name
        if args.checkpoint:
            nav_path = args.checkpoint
            if "checkpoints/" in nav_path:
                # Get the directory name after "checkpoints/"
                parts = nav_path.split("checkpoints/")[-1].split("/")
                if parts:
                    nav_model_name = parts[0]
            elif "/" in nav_path:
                # Use parent directory name
                nav_model_name = Path(nav_path).parent.name
        else:
            # Use default navigation checkpoint name
            nav_model_name = "navigation_binary_20250902_081528"
        
        # For locomotion, we use the default since it's not passed as argument
        # You could extract this from the navigation training config if needed
        loc_model_name = "Go1JoystickFlatTerrain_20250630_224046"
        
        # Build output filename with model names and video type
        video_name_parts = []
        if loc_model_name:
            video_name_parts.append(loc_model_name)
        if nav_model_name:
            video_name_parts.append(nav_model_name)
        video_name_parts.append(video_type)
        
        video_filename = "_".join(video_name_parts) + ".mp4"
        output_path = f"data/locomotion/evaluation/videos/{video_filename}"
        output_path = f"data/locomotion/evaluation/videos/{video_filename}"
        
        print(f"Auto-generated output path: {output_path}")
    
    # Import the appropriate video generation module and call its main function
    if video_type == "basic":
        print("Generating basic navigation video...")
        from src.navigation_training.video_generation import generate_navigation_video_osmesa
        if hasattr(generate_navigation_video_osmesa, 'main'):
            generate_navigation_video_osmesa.main(
                nav_checkpoint=args.checkpoint,
                output_path=output_path
            )
        else:
            # Fallback to exec for scripts without main() function
            exec(open('src/navigation_training/video_generation/generate_navigation_video_osmesa.py').read())
    elif video_type == "info":
        print("Generating video with information overlay...")
        from src.navigation_training.video_generation import generate_navigation_video_with_info
        if hasattr(generate_navigation_video_with_info, 'main'):
            generate_navigation_video_with_info.main(
                nav_checkpoint=args.checkpoint,
                output_path=output_path
            )
        else:
            # Fallback to exec for scripts without main() function
            exec(open('src/navigation_training/video_generation/generate_navigation_video_with_info.py').read())
    elif video_type == "walls":
        print("Generating video with wall visualization...")
        from src.navigation_training.video_generation import generate_navigation_video_with_walls
        if hasattr(generate_navigation_video_with_walls, 'main'):
            success = generate_navigation_video_with_walls.main(
                nav_checkpoint=args.checkpoint,
                output_path=output_path
            )
            if not success:
                print("Video generation failed!")
                sys.exit(1)
        else:
            # Fallback to exec for scripts without main() function
            exec(open('src/navigation_training/video_generation/generate_navigation_video_with_walls.py').read())
    else:
        print(f"Unknown video type: {video_type}")
        return

# def find_latest_checkpoint(env_name: str) -> Optional[str]:
#     """Find the most recent checkpoint for resuming training."""
#     # Use absolute path from current working directory
#     current_dir = Path.cwd()
#     training_dir = current_dir / LOG_CONFIG.training_path

#     if not training_dir.exists():
#         return None

#     # Find directories matching pattern: {env_name}_YYYYMMDD_HHMMSS
#     pattern = f"{env_name}_*"
#     matching_dirs = sorted([d for d in training_dir.glob(pattern) if d.is_dir()],
#                           key=lambda x: x.name, reverse=True)

#     if not matching_dirs:
#         return None

#     latest_dir = matching_dirs[0]  # Most recent by timestamp
#     checkpoints_dir = latest_dir / "checkpoints"

#     if not checkpoints_dir.exists():
#         return None

#     # Look for 'best' checkpoint first, then latest numbered checkpoint
#     if (checkpoints_dir / "best").exists():
#         return str(checkpoints_dir / "best")

#     # Find numbered checkpoints and return the latest
#     numbered_checkpoints = sorted([d for d in checkpoints_dir.glob("*")
#                                  if d.is_dir() and d.name.isdigit()],
#                                 key=lambda x: int(x.name), reverse=True)
#     if numbered_checkpoints:
#         return str(numbered_checkpoints[0])

#     return None
# def find_latest_checkpoint(env_name: str) -> Optional[str]:
#     """Find the most recent checkpoint for resuming training."""
#     # Use absolute path from current working directory
#     current_dir = Path.cwd()
#     training_dir = current_dir / LOG_CONFIG.training_path

#     if not training_dir.exists():
#         return None

#     # Find directories matching pattern: {env_name}_YYYYMMDD_HHMMSS
#     pattern = f"{env_name}_*"
#     matching_dirs = sorted([d for d in training_dir.glob(pattern) if d.is_dir()],
#                           key=lambda x: x.name, reverse=True)

#     if not matching_dirs:
#         return None

#     latest_dir = matching_dirs[0]  # Most recent by timestamp
#     checkpoints_dir = latest_dir / "checkpoints"

#     if not checkpoints_dir.exists():
#         return None

#     # Look for 'best' checkpoint first, then latest numbered checkpoint
#     if (checkpoints_dir / "best").exists():
#         return str(checkpoints_dir / "best")

#     # Find numbered checkpoints and return the latest
#     numbered_checkpoints = sorted([d for d in checkpoints_dir.glob("*")
#                                  if d.is_dir() and d.name.isdigit()],
#                                 key=lambda x: int(x.name), reverse=True)
#     if numbered_checkpoints:
#         return str(numbered_checkpoints[0])

#     return None

if __name__ == "__main__":
    app()