
"""
Trainer for hierarchical navigation task.
"""
import os
import functools
from datetime import datetime
from pathlib import Path
from typing import Tuple, Callable, Any, Dict, Optional
import json

import jax
import jax.numpy as jp

import optax
from brax.training.agents.ppo import train as ppo
from brax.training.agents.ppo import networks as ppo_networks
from brax.envs.base import Env

from orbax import checkpoint as ocp
from ml_collections import config_dict
from mujoco_playground import wrapper, locomotion

import envs

from navigation.envs.hierarchical_navigation_wrapper import HierarchicalNavigationWrapper
from navigation.networks.locomotion_policy_network import LocomotionPolicyNetwork
from navigation.utils.plotting import plot_training_progress

EPSILON = 1e-6

class Trainer():
    def __init__(
        self, 
        env_name: str, 
        env_config: config_dict.ConfigDict,
        rl_config: config_dict.ConfigDict, 
        locomotion_checkpoint: str,
        hparam_config_path: Optional[str] = None
    ) -> None:
        self.env_name = env_name
        self.env_config = env_config
        self.rl_config = rl_config
        self.locomotion_checkpoint = locomotion_checkpoint
        self.hparam_config_path = hparam_config_path

        # Initialize training data
        self.training_data = {
            'steps': [],
            'rewards': [],
            'reward_stds': [],
            'reward_components': []  # Store detailed reward components
        }
        self.times = [datetime.now()]
        self.best_reward = float('-inf')
        self.best_step = 0

        # Initialize paths for saving data
        self.save_data = False
        if self.rl_config.save_checkpoint_path is not None:
            self.save_data = True 
            self.data_path = self.rl_config.save_checkpoint_path.replace("checkpoints", "")
            self.checkpoints_path = self.rl_config.save_checkpoint_path
    
    @property
    def elapsed_total(self) -> float:
        """
        Returns the elapsed time (seconds) between the current time and
        the NavigationTrainer's initialization time.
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
    
    def load_locomotion_policy(self) -> Any:
        """Load pretrained locomotion policy."""
        print(f"Loading locomotion policy from: {self.locomotion_checkpoint}")

        checkpointer = ocp.PyTreeCheckpointer()
        try:
            checkpoint_data = checkpointer.restore(self.locomotion_checkpoint)
        except ValueError as e:
            msg = f"Error loading checkpoint: {e}.\n"
            msg += "Please ensure you're loading the checkpoint with the same GPU on which it was trained."
            raise ValueError(msg)
        
        # Extract components
        normalizer_params = checkpoint_data[0] # contains statistics computed during training to normalize observations.
        policy_params = checkpoint_data[1]
        mean = normalizer_params['mean']['state']
        # Get the ordered list of dense layers from the params
        dense_layers = [k for k in policy_params['params'].keys() if k.startswith('hidden_') or k.startswith('Dense_')]
        dense_layers.sort(key=lambda x: int(x.split('_')[-1]))  # Sort by layer index

        # Get output size for each layer from kernel shape
        layer_sizes = []
        for layer_name in dense_layers:
            kernel = policy_params['params'][layer_name]['kernel']
            layer_sizes.append(kernel.shape[1])

        policy_network = LocomotionPolicyNetwork(layer_sizes=layer_sizes, dense_layers=dense_layers)
        
        # Extract output size from the last layer's kernel shape
        last_layer_name = dense_layers[-1]
        output_size = policy_params['params'][last_layer_name]['kernel'].shape[1]
        # The locomotion policy used ppo_networks.make_ppo_networks to make the 
        # policy network. It defaulted to using a network with a normal tanh distribution
        # so it outputs the mean and log standard deviation of each action.
        action_size = int(output_size / 2)

        def apply_fn(_, obs):
            """Apply locomotion policy."""
            # Normalize observations
            mean = normalizer_params['mean']['state']
            summed_var = normalizer_params['summed_variance']['state']
            count = normalizer_params['count']
            normalized_obs = (obs - mean) / jp.sqrt(summed_var / count + EPSILON)

            # Apply policy network
            actions = policy_network.apply({'params': policy_params['params']}, normalized_obs)
            
            # Take only first N outputs (joint actions) and apply tanh
            return jp.tanh(actions[..., :action_size])
        
        print(f"✓ Locomotion policy loaded successfully (layers: {layer_sizes})")
        return apply_fn, (normalizer_params, policy_params)
        
    def create_hierarchical_environment(self, locomotion_apply_fn, locomotion_params) -> Env:
        """Create hierarchical navigation environment."""
        # Load base navigation environment
        base_env = envs.load(self.env_name, self.env_config)
        print(f"✓ Navigation environment created")
        
        # Wrap with hierarchical policy wrapper
        hierarchical_env = HierarchicalNavigationWrapper(
            env=base_env,
            locomotion_apply_fn=locomotion_apply_fn,
            locomotion_params=locomotion_params,
        )
        
        print(f"✓ Hierarchical wrapper applied")
        print(f"  - Action size: {hierarchical_env.action_size} (velocity commands)")
        print(f"  - Observation size: {hierarchical_env.observation_size} (navigation)")
        
        return hierarchical_env

    def _progress_callback(self, num_steps: int, metrics: Dict[str, Any]) -> None:
        """Progress callback for storing training data."""
        self.times.append(datetime.now())
        self.training_data["steps"].append(num_steps)
        self.training_data["rewards"].append(metrics["eval/episode_reward"])
        self.training_data["reward_stds"].append(metrics["eval/episode_reward_std"])

        # Check if individual reward components are available
        # The parent env tracks them as 'reward/component_name'
        # PPO should expose them as 'eval/episode_reward/component_name'
        reward_components = {}
        for key in metrics:
            # Look for individual reward component metrics
            if key.startswith('eval/episode_reward/'):
                component_name = key.replace('eval/episode_reward/', '')
                reward_components[component_name] = float(metrics[key])
        
        # Store reward components in training data (even if empty)
        self.training_data['reward_components'].append(reward_components)

        # Save plot
        if self.save_data:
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

        checkpoint_msg = ""
        if is_best:
            checkpoint_msg += " (NEW BEST!)"

        if self.save_data:
            # Save training data to JSON file
            self._save_training_data_json(num_steps, metrics)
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
            "locomotion_checkpoint": self.locomotion_checkpoint,
            "hparam_config_path": self.hparam_config_path,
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
        """Train navigation with binary success tracking."""

        print("=== Hierarchical Navigation Training with Binary Success Tracking ===")
        print(f"Success = Binary (1 if goal reached at any point during episode, 0 otherwise)")
        print(f"Given the PPO parameters in the RL config, the total number of timesteps will be {self.total_timesteps:,}.")
        num_evals_after_init = max(self.rl_config.num_evals - 1, 1)
        print(f"This is {int(self.total_timesteps / num_evals_after_init):,} per evaluation phase.\n")

        # Load locomotion policy
        locomotion_apply_fn, locomotion_params = self.load_locomotion_policy()
        
        # Create hierarchical environment
        env = self.create_hierarchical_environment(locomotion_apply_fn, locomotion_params)
        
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
            'progress_fn': self._progress_callback,
        }

        train_fn = functools.partial(ppo.train, **train_kwargs)

        # Train with PPO
        make_inference_fn, params, metrics = train_fn(
            environment=env,
            eval_env=env,
            wrap_env_fn=wrapper.wrap_for_brax_training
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