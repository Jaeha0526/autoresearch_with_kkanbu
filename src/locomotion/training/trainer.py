# @title Import packages for plotting and creating graphics
import json
import itertools
import time
from typing import Callable, List, NamedTuple, Optional, Union
import numpy as np
from pathlib import Path

# @title Import MuJoCo, MJX, and Brax
from datetime import datetime
import functools
import os
from typing import Any, Dict, Sequence, Tuple, Union
from brax import base
from brax import envs
from brax import math
from brax.base import Base, Motion, Transform
from brax.base import State as PipelineState
from brax.envs.base import Env, PipelineEnv, State
from brax.io import html, mjcf, model
from brax.mjx.base import State as MjxState
from brax.training.agents.ppo import networks as ppo_networks
from brax.training.agents.ppo import train as ppo
from brax.training.agents.sac import networks as sac_networks
from brax.training.agents.sac import train as sac
from etils import epath
from flax import struct
from flax.training import orbax_utils
from IPython.display import HTML, clear_output
import jax
from jax import numpy as jp
from matplotlib import pyplot as plt
import mediapy as media
from ml_collections import config_dict
import mujoco
from mujoco import mjx
import numpy as np
from orbax import checkpoint as ocp

#@title Import The Playground
from mujoco_playground import wrapper
from mujoco_playground import registry

from utils.plotting import plot_training_progress

class LocomotionTrainer:
    """Trainer for locomotion policies using PPO."""

    def __init__(
        self,
        env_name: str,
        env_config: config_dict.ConfigDict,
        rl_config: config_dict.ConfigDict,
    ) -> None:
        self.env_name = env_name
        self.env_config = env_config
        self.rl_config = rl_config

        # Initialize training data
        self.training_data = {"steps": [], "rewards": [], "reward_stds": []}
        self.times = [datetime.now()]
        self.best_reward = float('-inf')
        self.best_step = 0

        # Initialize paths for saving data
        self.data_path = self.rl_config.save_checkpoint_path.replace("checkpoints", "")
        self.checkpoints_path = self.rl_config.save_checkpoint_path

    @property
    def elapsed_total(self) -> float:
        """
        Returns the elapsed time (seconds) between the current time and
        the LocomotionTrainer's initialization time.
        """
        current_time = datetime.now()
        time_difference = current_time - self.times[0]
        return time_difference.total_seconds()
    
    @property
    def elapsed_train(self) -> float:
        """
        Returns the elapsed time (seconds) between the current time and
        the time at the start of training.
        """
        current_time = datetime.now()
        time_difference = (
            current_time - self.times[1] if len(self.times) > 1 else self.elapsed_total
        )
        return time_difference.total_seconds()

    @property
    def total_timesteps(self) -> int:
        """
        Returns the total number of timesteps for training.
        """
        # Number of environment steps per training step
        env_step_per_training_step = (
        self.rl_config.batch_size 
        * self.rl_config.unroll_length 
        * self.rl_config.num_minibatches 
        * self.rl_config.action_repeat
        )
        num_evals_after_init = max(self.rl_config.num_evals - 1, 1)
    
        if not hasattr(self.rl_config, "num_resets_per_eval"):
            self.rl_config.num_resets_per_eval = 1

        # The number of training_step calls per training_epoch/evaluation call.
        # equals to ceil(num_timesteps / (num_evals * env_step_per_training_step *
        #                                 num_resets_per_eval))
        num_training_steps_per_epoch = jp.ceil(
            self.rl_config.num_timesteps
            / (
                num_evals_after_init
                * env_step_per_training_step
                * max(self.rl_config.num_resets_per_eval, 1)
            )
        ).astype(int)

        num_timesteps = env_step_per_training_step * num_training_steps_per_epoch * num_evals_after_init
        return num_timesteps

    def _update_best(self, num_steps: int, metrics: Dict[str, Any]) -> bool:
        """
        Record the number of steps at which the best reward occured.
        Returns True if the best reward occured at the current step number.
        """
        # Check if this is the best reward so far
        current_reward = metrics["eval/episode_reward"]
        is_best = current_reward > self.best_reward
        if is_best:
            self.best_reward = current_reward
            self.best_step = num_steps
        return is_best

    def _progress_callback(self, num_steps: int, metrics: Dict[str, Any]) -> None:
        """Progress callback for storing training data."""
        # Save training data
        self.times.append(datetime.now())
        self.training_data["steps"].append(num_steps)
        self.training_data["rewards"].append(metrics["eval/episode_reward"])
        self.training_data["reward_stds"].append(metrics["eval/episode_reward_std"])

        # Save plot
        plot_training_progress(
            self.training_data['steps'],
            self.training_data['rewards'],
            self.training_data['reward_stds'],
            self.total_timesteps,
            title=f"Training {self.env_name}",
            save_dir=self.data_path
        )

        # Update best policy
        is_best = self._update_best(num_steps, metrics)

        # Print progress
        print(f"Step: {num_steps:,} | Reward: {metrics['eval/episode_reward']:.3f} ± "
              f"{metrics['eval/episode_reward_std']:.3f} | Elapsed: {self.elapsed_total}")

        if num_steps == 0:
            return

        # Save training data to JSON file
        self._save_training_data_json(num_steps, metrics)

        checkpoint_msg = ""
        if is_best:
            checkpoint_msg += " (NEW BEST!)"
        print(f"Checkpoint saved to: {self.checkpoints_path}/{num_steps:012d}{checkpoint_msg}")

    def _save_training_data_json(
        self, 
        num_steps: int, 
        metrics: Dict[str, Any]
    ) -> None:
        """Save training data to JSON file at every checkpoint."""
        # Prepare training progress data
        training_progress = {
            "env_name": self.env_name,
            "env_config": self.env_config.to_dict(),
            "rl_config": self.rl_config.to_dict(),
            "training_data": {
                "steps": self.training_data['steps'],
                "rewards": self.training_data['rewards'],
                "reward_stds": self.training_data['reward_stds'],
            },
            "timing": {
                "elapsed_total_seconds": self.elapsed_total,
                "elapsed_training_seconds": self.elapsed_train,
            },
            "current_metrics": {
                "step": num_steps,
                "reward_mean": metrics["eval/episode_reward"],
                "reward_std": metrics["eval/episode_reward_std"],
                "progress_percent": (num_steps / self.total_timesteps) * 100,
            },
            "best_metrics": {
                "step": self.best_step,
                "reward": self.best_reward,
            },
            "full_metrics": dict(metrics)  # Save all available metrics
        }
        
        # Save to JSON file
        json_path = f"{self.checkpoints_path}/{num_steps:012d}/training_progress.json"
        with open(json_path, 'w') as f:
            json.dump(training_progress, f, indent=2, default=str)
    
    def train(self) -> Tuple[Callable, Any, Dict]:
        """
        Trains the locomotion policy.
            
        Returns:
            Tuple of (make_inference_fn, params, metrics)
        """
        print(f"Given the PPO parameters in the RL config, the total number of timesteps will be {self.total_timesteps:,}.")
        num_evals_after_init = max(self.rl_config.num_evals - 1, 1)
        print(f"This is {int(self.total_timesteps / num_evals_after_init):,} per evaluation phase.")

        # Get domain randomizer
        randomizer = registry.get_domain_randomizer(self.env_name)

        # Set up network factory
        rl_config_as_dict = self.rl_config.to_dict()
        if "network_factory" in self.rl_config:
            del rl_config_as_dict["network_factory"]
            network_factory = functools.partial(
                # make_ppo_networks defaults to using the tanh_normal distribution to generate actions
                ppo_networks.make_ppo_networks,
                **self.rl_config.network_factory
            )
        else:
            network_factory = ppo_networks.make_ppo_networks

        # Set up training function
        train_kwargs = {
            **rl_config_as_dict,
            'network_factory': network_factory,
            'randomization_fn': randomizer,
            'progress_fn': self._progress_callback,
        }

        train_fn = functools.partial(ppo.train, **train_kwargs)
  
        # Train the policy
        make_inference_fn, params, metrics = train_fn(
            environment=registry.load(self.env_name, config=self.env_config),
            eval_env=registry.load(self.env_name, config=self.env_config),
            wrap_env_fn=wrapper.wrap_for_brax_training,
        )

        print(f"Time to initialize Locomotion Trainer and JIT-compile the train function: {self.times[1] - self.times[0]}")
        print(f"Time to train: {self.times[-1] - self.times[1]}")

        return make_inference_fn, params, metrics

    def get_latest_checkpoint(self) -> Optional[str]:
        """Get the latest checkpoint path."""
        checkpoints = [p for p in Path(self.checkpoints_path).glob("*") if p.is_dir() and p.name.isdigit()]
        if not checkpoints:
            return None
        
        # Sort by step number
        checkpoints.sort(key=lambda x: int(x.name))
        return str(checkpoints[-1])
    
    def get_best_checkpoint(self) -> Optional[str]:
        """Get the best checkpoint path."""
        best_path = Path(f"{self.checkpoints_path}/{self.best_step:012d}")
        if best_path.exists():
            return str(best_path)
        return None

        
        

    

    