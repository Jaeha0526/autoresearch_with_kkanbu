import functools
import importlib
import json
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional, Callable
import mediapy as media

import jax
import jax.numpy as jp
import numpy as np
from datetime import datetime
from brax.training.agents.ppo import networks as ppo_networks, train as ppo
from flax.training import orbax_utils
from orbax import checkpoint as ocp
from ml_collections import config_dict

import mujoco
from mujoco_playground import registry, wrapper
from mujoco_playground.config import locomotion_params
from mujoco_playground._src.gait import draw_joystick_command

class LocomotionEvaluator: 
    """Evaluator for trained locomotion policies."""
    
    def __init__(
        self,
        checkpoint_path: str,
        config_path: str = "configs.evaluation_config",
    ) -> None:
        """
        Initializes the Locomotion Evaluator.

        Args:
            checkpoint_path (str): Path to the RL policy checkpoint.
            config_path (str): Path to evaluation config module (e.g., "configs.evaluation_config")

        Returns:
            None
        """
        # Convert to absolute path if relative
        import os
        if not os.path.isabs(checkpoint_path):
            # Get the repository root (where playground_test is)
            # This file is at src/locomotion/evaluation/evaluator.py
            current_file_dir = os.path.dirname(os.path.abspath(__file__))
            repo_root = os.path.dirname(os.path.dirname(os.path.dirname(current_file_dir)))
            checkpoint_path = os.path.join(repo_root, checkpoint_path)

        # Load training configuration from checkpoint
        training_config_path = f"{checkpoint_path}/training_progress.json"
        with open(training_config_path, 'r') as f:
            config = json.load(f)
            config = config_dict.ConfigDict(config)
            self.rl_config = config.rl_config

        self.checkpoint_path = checkpoint_path

        # Get environment name and config that were used to train the policy
        self.env_name = config.env_name
        self.env_config = config.env_config

        # Load evaluation configuration
        self._load_eval_config(config_path)

    def _load_eval_config(self, config_path: str) -> None:
        """Load evaluation and video configurations from the config module."""
        # Convert path to module format: src/locomotion/configs/evaluation_config.py -> src.locomotion.configs.evaluation_config
        if config_path.endswith('.py'):
            config_path = config_path[:-3]  # Remove .py extension
        config_path = config_path.replace("/", ".")

        config_module = importlib.import_module(config_path)

        # Load EVAL_CONFIG
        try:
            self.eval_config = config_module.EVAL_CONFIG
        except AttributeError:
            raise ValueError(f"Cannot find EVAL_CONFIG in {config_path}")

        # Load VIDEO_CONFIG
        try:
            self.video_config = config_module.VIDEO_CONFIG
        except AttributeError:
            # Use defaults if VIDEO_CONFIG not found
            self.video_config = config_dict.create(
                render_every=2,
                camera="track",
                width=640,
                height=480,
            )


    def _load_checkpoint(self) -> Tuple[Callable, Any, Any]:
        # Use ppo.train with num_timesteps=0 to load checkpoint
        self.rl_config.num_timesteps = 0
        self.rl_config.num_evals = 1
        self.rl_config.restore_checkpoint_path = self.checkpoint_path # Edit checkpoint path so that it's not None

        # Set up network factory
        rl_config_as_dict = self.rl_config.to_dict()
        if "network_factory" in rl_config_as_dict:
            del rl_config_as_dict["network_factory"]
            network_factory = functools.partial(
                ppo_networks.make_ppo_networks,
                **self.rl_config.network_factory
            )
        else:
            network_factory = ppo_networks.make_ppo_networks

        # Set up training function
        train_kwargs = {
            **rl_config_as_dict,
            'network_factory': network_factory,
        }

        train_fn = functools.partial(ppo.train, **train_kwargs)
        env = registry.load(self.env_name, config=self.env_config)
        eval_env = registry.load(self.env_name, config=self.env_config)

        make_inference_fn, params, _ = train_fn(
            environment=env,
            eval_env=eval_env,
            wrap_env_fn=wrapper.wrap_for_brax_training,
            **rl_config_as_dict
        )

        print(f"Successfully loaded checkpoint from {self.checkpoint_path}")

        # Store environment for later use
        self.env = env
        self.eval_env = eval_env

        # JIT-compile functions
        jit_reset = jax.jit(eval_env.reset)
        jit_step = jax.jit(eval_env.step)
        jit_inference_fn = jax.jit(make_inference_fn(params, deterministic=True))

        return jit_inference_fn, jit_reset, jit_step
    def evaluate(self, command: jp.ndarray = None) -> Dict[str, Any]:
        """
        Run evaluation of the locomotion policy.

        Args:
            command: Command array [x_vel, y_vel, yaw_vel]. If None, uses config values.

        Returns:
            Dictionary containing:
                - 'rollout': List of states from the episode
                - 'metrics': Dictionary of evaluation metrics
                - 'modify_scene_fns': List of scene modification functions for visualization
                - 'rewards': List of reward dictionaries per timestep
                - 'linvel': Linear velocities
                - 'angvel': Angular velocities
                - 'tracking': Tracking performance
                - 'foot_vel': Foot velocities
                - 'contact': Contact information
        """
        # Load checkpoint if not already loaded
        if not hasattr(self, 'jit_inference_fn'):
            self.jit_inference_fn, self.jit_reset, self.jit_step = self._load_checkpoint()

        # Use command from config if not provided
        if command is None:
            command = jp.array([
                self.eval_config.x_vel,
                self.eval_config.y_vel,
                self.eval_config.yaw_vel
            ])

        # Initialize evaluation
        rng = jax.random.PRNGKey(0)
        rollout = []
        modify_scene_fns = []
        rewards = []
        linvel = []
        angvel = []
        tracking = []
        foot_vel = []
        contact = []

        # Run evaluation episodes
        total_rewards = []
        num_episodes = self.eval_config.episodes
        for episode in range(num_episodes):
            episode_reward = 0
            state = self.jit_reset(rng)
            state.info["command"] = command

            for i in range(self.env_config.episode_length):
                # Check for perturbation (if enabled)
                if hasattr(self.env_config, 'velocity_kick_range'):
                    if state.info.get("steps_since_last_pert", 0) < state.info.get("steps_until_next_pert", float('inf')):
                        rng, state = self.sample_perturbation(rng, state)

                # Get action from policy
                act_rng, rng = jax.random.split(rng)
                ctrl, _ = self.jit_inference_fn(state.obs, act_rng)

                # Step environment
                state = self.jit_step(state, ctrl)
                state.info["command"] = command

                # Collect data (only for first episode for visualization)
                if episode == 0:
                    rollout.append(state)
                    rewards.append({k[7:]: v for k, v in state.metrics.items() if k.startswith("reward/")})
                    linvel.append(self.env.get_global_linvel(state.data))
                    angvel.append(self.env.get_gyro(state.data))
                    tracking.append(
                        self.env._reward_tracking_lin_vel(
                            state.info["command"], self.env.get_local_linvel(state.data)
                        )
                    )

                    # Foot velocity
                    feet_vel = state.data.sensordata[self.env._foot_linvel_sensor_adr]
                    vel_xy = feet_vel[..., :2]
                    vel_norm = jp.sqrt(jp.linalg.norm(vel_xy, axis=-1))
                    foot_vel.append(vel_norm)

                    # Contact info
                    contact.append(state.info.get("last_contact", None))

                    # Scene modification for command visualization
                    xyz = np.array(state.data.xpos[self.env._torso_body_id])
                    xyz += np.array([0, 0, 0.2])
                    x_axis = state.data.xmat[self.env._torso_body_id, 0]
                    yaw = -np.arctan2(x_axis[1], x_axis[0])
                    modify_scene_fns.append(
                        functools.partial(
                            draw_joystick_command,
                            cmd=state.info["command"],
                            xyz=xyz,
                            theta=yaw,
                            scl=abs(state.info["command"][0]) / self.env_config.command_config.a[0],
                        )
                    )

                # Accumulate episode reward
                episode_reward += state.reward

            total_rewards.append(episode_reward)

        # Compute metrics
        metrics = {
            'mean_reward': np.mean(total_rewards),
            'std_reward': np.std(total_rewards),
            'min_reward': np.min(total_rewards),
            'max_reward': np.max(total_rewards),
            'mean_tracking': np.mean(tracking) if tracking else 0.0,
            'mean_linvel': np.mean([np.linalg.norm(v) for v in linvel]) if linvel else 0.0,
        }

        return {
            'rollout': rollout,
            'metrics': metrics,
            'modify_scene_fns': modify_scene_fns,
            'rewards': rewards,
            'linvel': linvel,
            'angvel': angvel,
            'tracking': tracking,
            'foot_vel': foot_vel,
            'contact': contact,
            'command': command,
        }

    def visualize_results(self, evaluation_data: Dict[str, Any], save_path: Optional[str] = None) -> None:
        """
        Visualize evaluation results with plots.

        Args:
            evaluation_data: Dictionary from evaluate() containing metrics and rollout data
            save_path: Optional path to save the plot image
        """
        import matplotlib.pyplot as plt
        import os

        # Create figure with subplots
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        fig.suptitle(f'Evaluation Results for {self.env_name}', fontsize=16)

        # Plot rewards over time
        if 'rewards' in evaluation_data and evaluation_data['rewards']:
            timesteps = range(len(evaluation_data['rewards']))
            total_rewards = [sum(r.values()) for r in evaluation_data['rewards']]
            axes[0, 0].plot(timesteps, total_rewards)
            axes[0, 0].set_title('Total Reward per Timestep')
            axes[0, 0].set_xlabel('Timestep')
            axes[0, 0].set_ylabel('Reward')
            axes[0, 0].grid(True)

        # Plot linear velocity
        if 'linvel' in evaluation_data and evaluation_data['linvel']:
            timesteps = range(len(evaluation_data['linvel']))
            linvel_norm = [np.linalg.norm(v) for v in evaluation_data['linvel']]
            axes[0, 1].plot(timesteps, linvel_norm)
            axes[0, 1].set_title('Linear Velocity Magnitude')
            axes[0, 1].set_xlabel('Timestep')
            axes[0, 1].set_ylabel('Velocity (m/s)')
            axes[0, 1].grid(True)

        # Plot tracking performance
        if 'tracking' in evaluation_data and evaluation_data['tracking']:
            timesteps = range(len(evaluation_data['tracking']))
            axes[0, 2].plot(timesteps, evaluation_data['tracking'])
            axes[0, 2].set_title('Velocity Tracking Performance')
            axes[0, 2].set_xlabel('Timestep')
            axes[0, 2].set_ylabel('Tracking Reward')
            axes[0, 2].grid(True)

        # Plot foot velocities
        if 'foot_vel' in evaluation_data and evaluation_data['foot_vel']:
            timesteps = range(len(evaluation_data['foot_vel']))
            foot_vel_data = np.array(evaluation_data['foot_vel'])
            for i in range(min(4, foot_vel_data.shape[1])):  # Plot up to 4 feet
                axes[1, 0].plot(timesteps, foot_vel_data[:, i], label=f'Foot {i+1}')
            axes[1, 0].set_title('Foot Velocities')
            axes[1, 0].set_xlabel('Timestep')
            axes[1, 0].set_ylabel('Velocity (m/s)')
            axes[1, 0].legend()
            axes[1, 0].grid(True)

        # Plot angular velocity
        if 'angvel' in evaluation_data and evaluation_data['angvel']:
            timesteps = range(len(evaluation_data['angvel']))
            angvel_data = np.array(evaluation_data['angvel'])
            axes[1, 1].plot(timesteps, angvel_data[:, 0], label='Roll rate')
            axes[1, 1].plot(timesteps, angvel_data[:, 1], label='Pitch rate')
            axes[1, 1].plot(timesteps, angvel_data[:, 2], label='Yaw rate')
            axes[1, 1].set_title('Angular Velocities')
            axes[1, 1].set_xlabel('Timestep')
            axes[1, 1].set_ylabel('Angular Velocity (rad/s)')
            axes[1, 1].legend()
            axes[1, 1].grid(True)

        # Display metrics table
        metrics_text = "Evaluation Metrics:\n"
        for key, value in evaluation_data['metrics'].items():
            metrics_text += f"{key}: {value:.4f}\n"
        axes[1, 2].text(0.1, 0.5, metrics_text, fontsize=12, verticalalignment='center')
        axes[1, 2].set_title('Summary Metrics')
        axes[1, 2].axis('off')

        plt.tight_layout()

        # Save the plot if path provided
        if save_path:
            # Create directory if it doesn't exist
            save_dir = os.path.dirname(save_path)
            if save_dir:
                os.makedirs(save_dir, exist_ok=True)
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Plot saved to {save_path}")

        plt.show()

    def create_video(self, evaluation_data: Dict[str, Any], save_path: Optional[str] = None) -> np.ndarray:
        """
        Create video from evaluation rollout.

        Args:
            evaluation_data: Dictionary from evaluate() containing rollout and scene functions
            save_path: Optional path to save the video file

        Returns:
            Array of video frames
        """
        if 'rollout' not in evaluation_data or not evaluation_data['rollout']:
            raise ValueError("No rollout data available for video creation")

        # Video rendering parameters from loaded config
        render_every = self.video_config.render_every

        # Subsample rollout and scene functions
        traj = evaluation_data['rollout'][::render_every]
        mod_fns = evaluation_data['modify_scene_fns'][::render_every] if 'modify_scene_fns' in evaluation_data else None

        # Set up scene options
        scene_option = mujoco.MjvOption()
        scene_option.geomgroup[2] = True
        scene_option.geomgroup[3] = False
        scene_option.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = True
        scene_option.flags[mujoco.mjtVisFlag.mjVIS_TRANSPARENT] = False
        scene_option.flags[mujoco.mjtVisFlag.mjVIS_PERTFORCE] = True

        # Render frames
        frames = self.eval_env.render(
            traj,
            camera=self.video_config.camera,
            scene_option=scene_option,
            width=self.video_config.width,
            height=self.video_config.height,
            modify_scene_fns=mod_fns,
        )

        # Save video if path provided
        if save_path:
            fps = 1.0 / self.eval_env.dt / render_every
            media.write_video(save_path, frames, fps=fps)
            print(f"Video saved to {save_path}")

        return frames

    def sample_perturbation(self, rng: jax.random.PRNGKey, state: Any) -> Tuple[jax.random.PRNGKey, Any]:
        """
        Sample perturbation parameters for robustness testing.

        Args:
            rng: Random number generator key
            state: Current environment state

        Returns:
            Updated RNG and state with perturbation info
        """
        rng, key1, key2 = jax.random.split(rng, 3)
        pert_mag = jax.random.uniform(
            key1,
            minval=self.env_config.velocity_kick_range[0],
            maxval=self.env_config.velocity_kick_range[1]
        )
        duration_seconds = jax.random.uniform(
            key2,
            minval=self.env_config.kick_duration_range[0],
            maxval=self.env_config.kick_duration_range[1]
        )
        duration_steps = jp.round(duration_seconds / self.eval_env.dt).astype(jp.int32)
        state.info["pert_mag"] = pert_mag
        state.info["pert_duration"] = duration_steps
        state.info["pert_duration_seconds"] = duration_seconds
        return rng, state