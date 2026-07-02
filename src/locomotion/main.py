#!/usr/bin/env python3
"""Main CLI script for locomotion training and evaluation."""

import os
import typer
from typing import Optional, Tuple
from pathlib import Path
import json
from datetime import datetime
import importlib

import jax.numpy as jp
from rich.console import Console
from rich.table import Table
from rich.progress import Progress, SpinnerColumn, TextColumn

from training.trainer import LocomotionTrainer
from evaluation.evaluator import LocomotionEvaluator

from mujoco_playground import registry
from mujoco_playground._src import locomotion
from mujoco_playground.config import locomotion_params

from ml_collections import config_dict
from configs.training_config import LOG_CONFIG

from configs.unused_config import (
    TrainingConfig, 
    EvalConfig, 
    # HandstandConfig,
    get_default_training_config,
    get_default_eval_config
)

app = typer.Typer(help="Locomotion CLI - Train and evaluate locomotion policies")
console = Console()

@app.command()
def list_envs() -> None:
    """
    List all available locomotion environments. Run this function via
    `python src/locomotion/main.py list-envs`.
    """
    envs = registry.locomotion.ALL_ENVS
    
    table = Table(title="Available Locomotion Environments")
    table.add_column("Environment Name", style="cyan")
    table.add_column("Type", style="green")
    
    for env_name in envs:
        env_type = "Quadruped" if any(x in env_name for x in ["Go1", "Spot", "Barkour"]) else "Biped"
        table.add_row(env_name, env_type)
    
    console.print(table)


def _get_configs(
    env_name: str,
    config_path: Optional[str]
) -> Tuple[config_dict.ConfigDict, config_dict.ConfigDict]:
    """Get environment and RL configs."""
    if config_path is None:
        # Use default PPO params
        try:
            env_config = locomotion.get_default_config(env_name)
            rl_config = locomotion_params.brax_ppo_config(env_name)
        except ValueError:
            raise ValueError("Mujoco Playground doesn't recognize the environment name")
    else:
        # Use custom PPO params
        config_path = config_path.replace("/", ".").replace(".py", "")
        config = importlib.import_module(config_path)
        try:
            env_config = config.ENV_CONFIG
            rl_config = config.RL_CONFIG
        except ValueError:
            raise ValueError("Cannot find the environment and RL configs.")
    return env_config, rl_config

def _get_eval_config(config_path: str) -> config_dict.ConfigDict:
    """Load evaluation config from the specified path."""
    # Convert path to module format: src/locomotion/configs/evaluation_config.py -> src.locomotion.configs.evaluation_config
    if config_path.endswith('.py'):
        config_path = config_path[:-3]  # Remove .py extension
    config_path = config_path.replace("/", ".")

    config = importlib.import_module(config_path)
    try:
        return config.EVAL_CONFIG
    except AttributeError:
        raise ValueError(f"Cannot find EVAL_CONFIG in {config_path}")
        
@app.command()
def train(
    env_name: str = typer.Argument(..., help="Environment name to train"),
    config_path: Optional[str] = typer.Option(
        None, 
        "--config", 
        help="Path to config file relative to main.py. If none is specified, the Mujoco Playground default will be used."
    ),
    num_timesteps: int = typer.Option(100_000_000, "--num_timesteps", "-t", help="Number of timesteps"),
    restore_from: Optional[str] = typer.Option(None, "--restore-from", "-r", help="Checkpoint path to restore from, relative to playground_test."),
    seed: int = typer.Option(1, "--seed", help="Random seed"),
) -> None:
    """Train a locomotion policy."""
    console.print(f"[bold blue]Initializing training with approximately {num_timesteps:,} timesteps.[/bold blue]")

    env_config, rl_config = _get_configs(env_name, config_path)

    # Override config with CLI arguments
    rl_config.num_timesteps = num_timesteps
    
    # Create directory to save checkpoints
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S") # Generate timestamp once for consistent naming
    current_dir = os.getcwd() # Get current working directory
    # Provide absolute path to where all checkpoints will be saved
    rl_config.save_checkpoint_path = f"{current_dir}/{LOG_CONFIG.training_path}/{env_name}_{timestamp}/training/checkpoints"
    
    rl_config.restore_checkpoint_path = restore_from
    rl_config.seed = seed

    # Initialize trainer
    trainer = LocomotionTrainer(env_name, env_config, rl_config)
    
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
            console.print(f"Best checkpoint: {best_checkpoint} (reward: {trainer.best_reward:.3f})")
    else:
        console.print("[bold yellow]Checkpointing was disabled[/bold yellow]")

@app.command()
def evaluate(
    checkpoint_path: str = typer.Argument(..., help="Path to checkpoint to evaluate"),
    config_path: str = typer.Option(
        "configs.evaluation_config",
        "--config",
        help="Path to evaluation config file (module format, e.g., configs.evaluation_config)"
    ),
) -> None:
    """Evaluate a locomotion policy."""
    # Load evaluation config to get visualization flags for main.py
    eval_cfg = _get_eval_config(config_path)

    # Create evaluator with checkpoint and config path
    # The evaluator will load what it needs from the config
    evaluator = LocomotionEvaluator(checkpoint_path, config_path)

    # Get the command and episodes from the evaluator's loaded config
    command = jp.array([eval_cfg.x_vel, eval_cfg.y_vel, eval_cfg.yaw_vel])

    console.print(f"[bold blue]Evaluating {checkpoint_path}[/bold blue]")
    console.print(f"Config: {config_path}")
    console.print(f"Command: x={eval_cfg.x_vel}, y={eval_cfg.y_vel}, yaw={eval_cfg.yaw_vel}")
    console.print(f"Episodes: {eval_cfg.episodes}")

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        progress.add_task(description="Running evaluation...", total=None)

        # Run evaluation with the command
        evaluation_data = evaluator.evaluate(command=command)

    # Show results
    if eval_cfg.show_plots:
        # Create plots directory and save plot
        plots_dir = "data/locomotion/evaluation/plots"
        os.makedirs(plots_dir, exist_ok=True)
        # Get both the training run name and checkpoint step
        checkpoint_parent = Path(checkpoint_path).parent.parent.name  # e.g., Go1JoystickFlatTerrain_20250922_034245
        checkpoint_step = Path(checkpoint_path).stem  # e.g., 000100270080
        plot_filename = f"{checkpoint_parent}_{checkpoint_step}_evaluation.png"
        plot_path = f"{plots_dir}/{plot_filename}"
        evaluator.visualize_results(evaluation_data, save_path=plot_path)

    # Create and optionally save/show video
    if eval_cfg.save_video or eval_cfg.show_video:
        if eval_cfg.save_video:
            # Create evaluation videos directory if it doesn't exist
            video_dir = "data/locomotion/evaluation/videos"
            os.makedirs(video_dir, exist_ok=True)
            # Use same naming convention as plots
            checkpoint_parent = Path(checkpoint_path).parent.parent.name
            checkpoint_step = Path(checkpoint_path).stem
            video_filename = f"{checkpoint_parent}_{checkpoint_step}_evaluation.mp4"
            video_path = f"{video_dir}/{video_filename}"
        else:
            video_path = None
        frames = evaluator.create_video(evaluation_data, save_path=video_path)

        if eval_cfg.save_video:
            console.print(f"[bold green]Video saved to {video_path}[/bold green]")

        if eval_cfg.show_video:
            console.print("[bold yellow]Displaying video...[/bold yellow]")
            try:
                import mediapy as media
                # Calculate FPS based on environment dt and render_every
                render_every = 2  # Default from VIDEO_CONFIG
                fps = 1.0 / evaluator.eval_env.dt / render_every
                media.show_video(frames, fps=fps, loop=False)
                console.print("[bold green]Video displayed successfully![/bold green]")
            except ImportError:
                console.print("[bold red]mediapy not available for video display[/bold red]")
            except Exception as e:
                console.print(f"[bold red]Failed to display video: {e}[/bold red]")

    console.print("[bold green]Evaluation completed successfully![/bold green]")

    # Print metrics summary
    metrics_table = Table(title="Evaluation Metrics")
    metrics_table.add_column("Metric", style="cyan")
    metrics_table.add_column("Value", style="green")

    for key, value in evaluation_data['metrics'].items():
        metrics_table.add_row(key, f"{value:.4f}")

    console.print(metrics_table)


# @app.command()
# def train_handstand(
#     checkpoint_off: bool = typer.Option(False, "--checkpoint-off", help="Disable checkpoint saving"),
#     finetune: bool = typer.Option(False, "--finetune", help="Finetune with energy penalties"),
#     restore_from: Optional[str] = typer.Option(None, "--restore-from", "-r", help="Checkpoint to restore from"),
# ):
#     """Train Go1 handstand policy with optional finetuning."""
#     env_name = "Go1Handstand"
#     console.print(f"[bold blue]Training {env_name}[/bold blue]")
    
#     # Generate timestamp once for consistent naming
#     from datetime import datetime
#     timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
#     # Setup config
#     config = get_default_training_config(env_name)
#     config.timestamp = timestamp
    
#     # Enable checkpointing by default unless disabled
#     if not checkpoint_off:
#         config.checkpoint_logdir = f"data/locomotion/training/checkpoints/{env_name}_{timestamp}"
    
#     trainer = LocomotionTrainer(config)
    
#     if finetune:
#         if not restore_from:
#             # Find latest checkpoint
#             restore_from = trainer.get_latest_checkpoint()
#             if not restore_from:
#                 console.print("[bold red]No checkpoint found for finetuning. Train base policy first.[/bold red]")
#                 raise typer.Exit(1)
        
#         console.print("[bold yellow]Finetuning with energy penalties...[/bold yellow]")
        
#         # Setup finetuning config
#         handstand_config = HandstandConfig()
#         custom_env_config = {
#             'energy_termination_threshold': handstand_config.energy_termination_threshold,
#             'reward_config.energy': handstand_config.energy_reward_weight,
#             'reward_config.dof_acc': handstand_config.dof_acc_reward_weight,
#         }
        
#         make_inference_fn, params, metrics = trainer.finetune(
#             checkpoint_path=restore_from,
#             custom_env_config=custom_env_config,
#             num_timesteps=50_000_000  # Shorter finetuning
#         )
#     else:
#         console.print("[bold yellow]Training base handstand policy...[/bold yellow]")
#         make_inference_fn, params, metrics = trainer.train(restore_checkpoint_path=restore_from)
    
#     console.print("[bold green]Handstand training completed![/bold green]")


@app.command()
def command_sequence(
    env_name: str = typer.Argument(..., help="Environment name"),
    checkpoint_path: str = typer.Argument(..., help="Path to checkpoint"),
    commands: str = typer.Option(
        "0,0,0;1,0,0;1,0,1;0,1,0;-1,0,0", 
        "--commands", 
        help="Semicolon-separated commands (x,y,yaw)"
    ),
    steps_per_command: int = typer.Option(200, "--steps", help="Steps per command"),
    save_video: bool = typer.Option(True, "--save-video/--no-video", help="Save video"),
    show_video: bool = typer.Option(False, "--show-video", help="Display video interactively"),
    video_path: str = typer.Option("videos", "--video-path", help="Directory to save videos"),
    camera: str = typer.Option("track", "--camera", help="Camera view: track, side, front"),
    width: int = typer.Option(640, "--width", help="Video width"),
    height: int = typer.Option(480, "--height", help="Video height"),
):
    """Evaluate policy with a sequence of commands."""
    console.print(f"[bold blue]Running command sequence evaluation for {env_name}[/bold blue]")
    
    # Parse commands
    command_list = []
    for cmd_str in commands.split(';'):
        cmd = [float(x.strip()) for x in cmd_str.split(',')]
        command_list.append(cmd)
    
    console.print(f"Commands: {command_list}")
    
    # Load checkpoint and setup inference
    import jax
    import functools
    from orbax import checkpoint as ocp
    from brax.training.agents.ppo import networks as ppo_networks, train as ppo
    from mujoco_playground.config import locomotion_params
    from mujoco_playground import wrapper
    
    try:
        # Load checkpoint using same pattern as notebook (via ppo.train with restore)
        env = registry.load(env_name)
        ppo_params = locomotion_params.brax_ppo_config(env_name)
        
        # Setup network factory exactly as in training
        network_factory = ppo_networks.make_ppo_networks
        if "network_factory" in ppo_params:
            network_factory = functools.partial(
                ppo_networks.make_ppo_networks,
                **ppo_params.network_factory
            )
        
        # Use ppo.train with num_timesteps=0 to load checkpoint (matching test_evaluate.py)
        train_params = dict(ppo_params)
        train_params.update({
            'num_timesteps': 0,  # Skip training, just load
            'num_evals': 1,
            'network_factory': network_factory,
        })
        
        make_inference_fn, params, _ = ppo.train(
            environment=env,
            eval_env=env,
            wrap_env_fn=wrapper.wrap_for_brax_training,
            restore_checkpoint_path=checkpoint_path,
            **train_params
        )
        
        # Setup evaluation config
        config = get_default_eval_config(env_name)
        config.save_video = save_video
        config.video_path = video_path
        config.camera = camera
        config.width = width
        config.height = height
        
        # Run command sequence evaluation
        evaluator = LocomotionEvaluator(config)
        
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
        ) as progress:
            progress.add_task(description="Running command sequence evaluation...", total=None)
            
            evaluation_data = evaluator.run_command_sequence_evaluation(
                make_inference_fn, params, command_list, steps_per_command
            )
        
        # Create video
        if save_video or show_video:
            console.print("[bold yellow]Creating command sequence video...[/bold yellow]")
            from datetime import datetime
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            video_file = f"{video_path}/{env_name}_command_sequence_{timestamp}.mp4"
            
            # Use video renderer to create video
            frames = evaluator.video_renderer.render(
                evaluator.eval_env,
                evaluation_data['rollout'],
                evaluation_data['modify_scene_fns'],
                video_file if save_video else None
            )
            
            if save_video:
                console.print(f"[bold green]Command sequence video saved to {video_file}[/bold green]")
            
            if show_video:
                console.print("[bold yellow]Displaying command sequence video...[/bold yellow]")
                try:
                    import mediapy as media
                    fps = 1.0 / evaluator.eval_env.dt / config.render_every
                    media.show_video(frames, fps=fps, loop=False)
                    console.print("[bold green]Video displayed successfully![/bold green]")
                except ImportError:
                    console.print("[bold red]mediapy not available for video display[/bold red]")
                except Exception as e:
                    console.print(f"[bold red]Failed to display video: {e}[/bold red]")
        
        # Print summary
        console.print("[bold green]Command sequence evaluation completed![/bold green]")
        console.print(f"Evaluated {len(command_list)} commands with {steps_per_command} steps each")
        
    except Exception as e:
        console.print(f"[bold red]Command sequence evaluation failed: {e}[/bold red]")
        raise typer.Exit(1)

if __name__ == "__main__":
    app()