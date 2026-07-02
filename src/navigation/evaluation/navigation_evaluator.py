"""
Comprehensive navigation policy evaluator with parallel environment support.
Used by run_evaluation.py which is used by main.py which uses train_hierarchical_binary_success.py.
"""

import os
import json
import time
import importlib
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from datetime import datetime

import jax
import jax.numpy as jp
import numpy as np
from flax import linen as nn
from orbax import checkpoint as ocp
import matplotlib.pyplot as plt
import seaborn as sns
from ml_collections import config_dict

from navigation.evaluation.navigation_metrics import NavigationMetrics
from navigation.evaluation.navigation_visualizer import NavigationVisualizer
from navigation.envs.hierarchical_navigation_wrapper import HierarchicalNavigationWrapper

import envs

class NavigationEvaluator:
    """Main evaluator class for navigation policies."""
    def __init__(
        self,
        config: config_dict.ConfigDict,
    ):
        self.env_name = config.ENV_NAME
        self.env_config = (
            config.ENV_CONFIG if config.ENV_CONFIG is not None 
            else envs.get_default_config(self.env_name)
        )
        self.eval_config = config.EVAL_CONFIG
        
        # Store checkpoint paths
        self.navigation_checkpoint = self.eval_config.navigation_checkpoint
        self.locomotion_checkpoint = self.eval_config.locomotion_checkpoint

        self.metrics_calculator = NavigationMetrics()
        self.visualizer = NavigationVisualizer()

        # Set random seed
        self.rng = jax.random.PRNGKey(self.eval_config.seed)

        # Initialize components
        self._setup_networks()
        self._load_checkpoints()
        self._setup_environment()

    def _setup_networks(self):
        """Define network architectures."""
        # Import architecture reader
        from navigation.utils.checkpoint_utils import get_architecture_from_config_or_metadata
        
        # Read navigation architecture from checkpoint
        nav_policy_layers, nav_value_layers = get_architecture_from_config_or_metadata(
            self.navigation_checkpoint
        )
        print(f"Navigation architecture detected - Policy: {nav_policy_layers}, Value: {nav_value_layers}")
        
        # Locomotion network (fixed architecture)
        class LocomotionPolicyNetwork(nn.Module):
            @nn.compact
            def __call__(self, x):
                x = nn.Dense(512, name='hidden_0')(x)
                x = nn.swish(x)
                x = nn.Dense(256, name='hidden_1')(x)
                x = nn.swish(x)
                x = nn.Dense(128, name='hidden_2')(x)
                x = nn.swish(x)
                x = nn.Dense(24, name='hidden_3')(x)
                return x
        
        # Navigation network with dynamic architecture
        # Store layers in closure to avoid mutable default issue
        nav_layers = nav_policy_layers
        
        class NavigationPolicyNetwork(nn.Module):
            @nn.compact
            def __call__(self, x):
                # Dynamic hidden layers based on checkpoint
                for i, layer_size in enumerate(nav_layers):
                    x = nn.Dense(layer_size, name=f'hidden_{i}')(x)
                    x = nn.swish(x)
                # Output layer
                x = nn.Dense(6, name=f'hidden_{len(nav_layers)}')(x)
                return x
        
        self.locomotion_network = LocomotionPolicyNetwork()
        self.navigation_network = NavigationPolicyNetwork()
    
    def _load_checkpoints(self):
        """Load navigation and locomotion checkpoints."""
        print("\n[DEBUG] === Loading Checkpoints ===")
        if self.eval_config.verbose:
            print("Loading checkpoints...")

        checkpointer = ocp.PyTreeCheckpointer()

        # Load locomotion checkpoint
        loc_checkpoint_path = Path(self.locomotion_checkpoint).absolute()
        print(f"[DEBUG] Locomotion checkpoint: {loc_checkpoint_path}")
        print(f"[DEBUG] Locomotion exists: {loc_checkpoint_path.exists()}")
        if not loc_checkpoint_path.exists():
            raise FileNotFoundError(f"Locomotion checkpoint not found: {loc_checkpoint_path}")
        
        print(f"[DEBUG] Loading locomotion data...")
        loc_data = checkpointer.restore(str(loc_checkpoint_path))
        print(f"[DEBUG] Locomotion data type: {type(loc_data)}, length: {len(loc_data) if hasattr(loc_data, '__len__') else 'N/A'}")
        self.locomotion_normalizer = loc_data[0]
        self.locomotion_params = loc_data[1]
        print(f"[DEBUG] Locomotion normalizer keys: {list(self.locomotion_normalizer.keys()) if hasattr(self.locomotion_normalizer, 'keys') else 'Not a dict'}")
        
        # Load navigation checkpoint
        nav_checkpoint_path = Path(self.navigation_checkpoint).absolute()
        print(f"\n[DEBUG] Navigation checkpoint: {nav_checkpoint_path}")
        print(f"[DEBUG] Navigation exists: {nav_checkpoint_path.exists()}")
        if not nav_checkpoint_path.exists():
            raise FileNotFoundError(f"Navigation checkpoint not found: {nav_checkpoint_path}")
        
        print(f"[DEBUG] Loading navigation data...")
        nav_data = checkpointer.restore(str(nav_checkpoint_path))
        print(f"[DEBUG] Navigation data type: {type(nav_data)}")
        if isinstance(nav_data, dict):
            print(f"[DEBUG] Navigation data keys: {list(nav_data.keys())}")
        
        # Handle different checkpoint formats
        print(f"[DEBUG] Parsing navigation checkpoint format...")
        if isinstance(nav_data, dict):
            if 'params' in nav_data:
                print(f"[DEBUG] Using 'params' key format")
                nav_params = nav_data['params']
                self.navigation_normalizer = nav_params[0]
                self.navigation_params = nav_params[1]
            else:
                print(f"[DEBUG] Using old format with direct keys")
                self.navigation_normalizer = nav_data.get('normalizer_params', nav_data.get('0'))
                self.navigation_params = nav_data.get('policy_params', nav_data.get('1'))
        else:
            print(f"[DEBUG] Using tuple/list format")
            self.navigation_normalizer = nav_data[0]
            self.navigation_params = nav_data[1]
        
        print(f"[DEBUG] Nav normalizer type: {type(self.navigation_normalizer)}")
        print(f"[DEBUG] Nav normalizer keys: {list(self.navigation_normalizer.keys()) if hasattr(self.navigation_normalizer, 'keys') else 'Not a dict'}")
        print(f"[DEBUG] Nav params type: {type(self.navigation_params)}")
        if hasattr(self.navigation_params, 'keys'):
            print(f"[DEBUG] Nav params keys: {list(self.navigation_params.keys())}")
        
        print(f"[DEBUG] === Checkpoints Loaded Successfully ===")
        if self.eval_config.verbose:
            print("✓ Checkpoints loaded successfully")
    
    def _setup_environment(self):
        """Setup navigation environment with hierarchical wrapper."""
        self.base_env = envs.load(self.env_name, self.env_config)
        print(f"✓ Navigation environment created")
        
        # Create locomotion inference function
        def locomotion_apply_fn(full_params, obs):
            mean = self.locomotion_normalizer['mean']['state']
            summed_var = self.locomotion_normalizer['summed_variance']['state']
            count = self.locomotion_normalizer['count']
            
            normalized_obs = (obs - mean) / jp.sqrt(summed_var / count + 1e-5)
            actions = self.locomotion_network.apply(
                {'params': self.locomotion_params['params']}, 
                normalized_obs
            )
            return jp.tanh(actions[..., :12])
        
        # Create wrapped environment
        print("[DEBUG] Creating HierarchicalNavigationWrapper...")
        self.env = HierarchicalNavigationWrapper(
            env=self.base_env,
            locomotion_apply_fn=locomotion_apply_fn,
            locomotion_params=(self.locomotion_normalizer, self.locomotion_params),
            locomotion_obs_size=48
        )
        print(f"[DEBUG] Wrapped env observation size: {self.env.observation_size}")
        print(f"[DEBUG] Wrapped env action size: {self.env.action_size}")
        
        # Create navigation inference function
        @jax.jit
        def navigation_inference_fn(obs, key):
            # Handle dict observations - extract the 'state' key
            if isinstance(obs, dict):
                obs = obs['state']

            # Handle dict normalizer - extract the 'state' key
            if isinstance(self.navigation_normalizer['mean'], dict):
                mean = self.navigation_normalizer['mean']['state']
                std = self.navigation_normalizer['std']['state']
            else:
                mean = self.navigation_normalizer['mean']
                std = self.navigation_normalizer['std']

            print(f"Observation shape: {obs.shape}")
            print(f"Mean shape: {mean.shape}")
            normalized_obs = (obs - mean) / (std + 1e-8)
            
            dist_params = self.navigation_network.apply(
                {'params': self.navigation_params['params']}, 
                normalized_obs
            )
            mean_action = dist_params[..., :3]
            
            # Deterministic evaluation
            action = jp.tanh(mean_action)
            
            # Scale actions
            action_scale = jp.array([3.0, 3.0, 2.0])
            scaled_action = action * action_scale
            
            # Clip to safe ranges
            max_limits = jp.array([1.2, 0.6, 0.8])
            final_action = jp.clip(scaled_action, -max_limits, max_limits)
            
            return final_action
        
        self.navigation_inference_fn = navigation_inference_fn
        
        # JIT environment functions
        self.reset_fn = jax.jit(self.env.reset)
        self.step_fn = jax.jit(self.env.step)
        
        # Setup for parallel evaluation
        self.reset_fn_batched = jax.vmap(self.reset_fn)
        self.step_fn_batched = jax.vmap(self.step_fn)
        self.inference_fn_batched = jax.vmap(self.navigation_inference_fn)
        
        if self.eval_config.verbose:
            print(f"✓ Environment setup complete")
    
    def evaluate(self) -> Dict[str, Any]:
        """Run parallel evaluation across multiple environments."""
        # Generate timestamp at the beginning for consistent naming
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        if self.eval_config.verbose:
            print(f"\nStarting parallel evaluation...")
            print(f"  - Parallel environments: {self.eval_config.num_envs}")
            print(f"  - Episodes per environment: {self.eval_config.num_episodes_per_env}")
            print(f"  - Total episodes: {self.eval_config.num_envs * self.eval_config.num_episodes_per_env}")
        
        start_time = time.time()
        
        # Storage for all episodes
        all_trajectories = []
        all_goal_positions = []
        all_initial_distances = []
        all_successes = []
        all_steps_to_goal = []
        all_commands = []
        all_final_distances = []
        
        # Run evaluation episodes
        for episode_idx in range(self.eval_config.num_episodes_per_env):
            if self.eval_config.verbose:
                print(f"\n  Episode batch {episode_idx + 1}/{self.eval_config.num_episodes_per_env}")
            
            # Reset all environments
            self.rng, *reset_rngs = jax.random.split(self.rng, self.eval_config.num_envs + 1)
            reset_rngs = jp.stack(reset_rngs)
            states = self.reset_fn_batched(reset_rngs)
            
            # Extract initial information
            # Handle different state structures
            if hasattr(states, 'info') and 'goal_position' in states.info:
                goal_positions = states.info['goal_position']  # [num_envs, 2]
            else:
                # Use a default goal position if not found
                goal_positions = jp.zeros((self.eval_config.num_envs, 2))
                print("[WARNING] Goal positions not found in state.info, using zeros")

            # Get initial positions - try different attribute paths
            try:
                if hasattr(states, 'pipeline_state'):
                    # Brax v2 structure
                    initial_positions = states.pipeline_state.qpos[:, :2]  # First 2 are x,y
                elif hasattr(states, 'data'):
                    # Try to get torso position
                    if hasattr(states.data, 'xpos') and hasattr(self.base_env, '_torso_body_id'):
                        initial_positions = states.data.xpos[:, self.base_env._torso_body_id, :2]
                    else:
                        initial_positions = states.data.qpos[:, :2]  # Fallback to qpos
                else:
                    initial_positions = jp.zeros((self.eval_config.num_envs, 2))
                    print("[WARNING] Could not extract robot positions")
            except:
                initial_positions = jp.zeros((self.eval_config.num_envs, 2))
                print("[WARNING] Error extracting robot positions, using zeros")

            initial_distances = jp.linalg.norm(goal_positions - initial_positions, axis=1)
            
            # Storage for this episode batch
            episode_trajectories = [initial_positions]
            episode_commands = []
            episode_successes = jp.zeros(self.eval_config.num_envs)
            episode_steps_to_goal = jp.ones(self.eval_config.num_envs) * self.eval_config.episode_length
            
            # Run episode
            for step in range(self.eval_config.episode_length):
                # Get actions from navigation policy
                self.rng, *act_rngs = jax.random.split(self.rng, self.eval_config.num_envs + 1)
                act_rngs = jp.stack(act_rngs)
                actions = self.inference_fn_batched(states.obs, act_rngs)
                
                # Debug first step
                if step == 0 and episode_idx == 0:
                    print(f"\n[DEBUG] First step of first episode:")
                    # Handle dict observations
                    if isinstance(states.obs, dict):
                        obs_data = states.obs['state']
                        print(f"  - Observation shape: {obs_data.shape}")
                        print(f"  - First obs sample: {obs_data[0][:5]}...")  # First 5 values
                    else:
                        print(f"  - Observation shape: {states.obs.shape}")
                        print(f"  - First obs sample: {states.obs[0][:5]}...")  # First 5 values
                    print(f"  - Action shape: {actions.shape}")
                    print(f"  - First action: vx={float(actions[0,0]):.3f}, vy={float(actions[0,1]):.3f}, vyaw={float(actions[0,2]):.3f}")
                    if hasattr(states.info, 'goal_position'):
                        print(f"  - Goal positions shape: {states.info['goal_position'].shape}")
                        print(f"  - First goal: {states.info['goal_position'][0]}")
                    else:
                        print(f"  - Goal positions: Not found in state.info")
                
                # Step all environments
                states = self.step_fn_batched(states, actions)
                
                # Track data - extract robot positions
                try:
                    if hasattr(states, 'pipeline_state'):
                        robot_positions = states.pipeline_state.qpos[:, :2]
                    elif hasattr(states, 'data'):
                        if hasattr(states.data, 'xpos') and hasattr(self.base_env, '_torso_body_id'):
                            robot_positions = states.data.xpos[:, self.base_env._torso_body_id, :2]
                        else:
                            robot_positions = states.data.qpos[:, :2]
                    else:
                        robot_positions = jp.zeros((self.eval_config.num_envs, 2))
                except:
                    robot_positions = jp.zeros((self.eval_config.num_envs, 2))

                episode_trajectories.append(robot_positions)
                episode_commands.append(actions)

                # Check for goal reaching
                if 'goal_position' in states.info:
                    goal_pos = states.info['goal_position']
                else:
                    goal_pos = goal_positions  # Use the initial goal positions

                distances = jp.linalg.norm(goal_pos - robot_positions, axis=1)

                # Update success tracking (only for environments that haven't succeeded yet)
                # Use a default goal radius if not available
                goal_radius = getattr(self.base_env, '_goal_radius', 0.5)
                newly_successful = (distances < goal_radius) & (episode_successes == 0)
                episode_successes = jp.where(newly_successful, 1.0, episode_successes)
                episode_steps_to_goal = jp.where(
                    newly_successful, 
                    step + 1, 
                    episode_steps_to_goal
                )
                
                # Show progress
                if self.eval_config.verbose and step % 100 == 0:
                    current_success_rate = jp.mean(episode_successes) * 100
                    print(f"    Step {step}: Success rate so far: {current_success_rate:.1f}%")
            
            # Convert trajectories to array
            episode_trajectories = jp.stack(episode_trajectories, axis=1)  # [num_envs, steps+1, 2]
            episode_commands = jp.stack(episode_commands, axis=1)  # [num_envs, steps, 3]
            
            # Calculate final distances
            final_positions = episode_trajectories[:, -1, :]
            final_distances = jp.linalg.norm(goal_positions - final_positions, axis=1)
            
            # Store results
            all_trajectories.append(episode_trajectories)
            all_goal_positions.append(goal_positions)
            all_initial_distances.append(initial_distances)
            all_successes.append(episode_successes)
            all_steps_to_goal.append(episode_steps_to_goal)
            all_commands.append(episode_commands)
            all_final_distances.append(final_distances)
            
            if self.eval_config.verbose:
                batch_success_rate = jp.mean(episode_successes) * 100
                print(f"    Batch success rate: {batch_success_rate:.1f}%")
        
        # Combine all episodes
        all_trajectories = jp.concatenate(all_trajectories, axis=0)
        all_goal_positions = jp.concatenate(all_goal_positions, axis=0)
        all_initial_distances = jp.concatenate(all_initial_distances, axis=0)
        all_successes = jp.concatenate(all_successes, axis=0)
        all_steps_to_goal = jp.concatenate(all_steps_to_goal, axis=0)
        all_commands = jp.concatenate(all_commands, axis=0)
        all_final_distances = jp.concatenate(all_final_distances, axis=0)
        
        # Calculate metrics
        metrics = self._calculate_all_metrics(
            all_trajectories,
            all_goal_positions,
            all_initial_distances,
            all_successes,
            all_steps_to_goal,
            all_commands,
            all_final_distances
        )
        
        # Create visualizations
        if self.eval_config.save_plots:
            self._create_visualizations(
                all_trajectories,
                all_goal_positions,
                all_initial_distances,
                all_successes,
                all_steps_to_goal,
                all_commands,
                metrics,
            )

        # Always save results
        results_path = self._save_results(metrics, all_successes, all_initial_distances)
        
        eval_time = time.time() - start_time
        
        # Print summary
        if self.eval_config.verbose:
            self._print_summary(metrics, eval_time)
        
        return {
            "metrics": metrics,
            "trajectories": all_trajectories,
            "goal_positions": all_goal_positions,
            "successes": all_successes,
            "steps_to_goal": all_steps_to_goal,
            "commands": all_commands,
            "evaluation_time": eval_time,
            "timestamp": timestamp,
            "results_path": str(results_path) if results_path else None
        }
    
    def _calculate_all_metrics(
        self,
        trajectories: jp.ndarray,
        goal_positions: jp.ndarray,
        initial_distances: jp.ndarray,
        successes: jp.ndarray,
        steps_to_goal: jp.ndarray,
        commands: jp.ndarray,
        final_distances: jp.ndarray
    ) -> Dict[str, Any]:
        """Calculate all evaluation metrics."""
        metrics = {}
        
        # Overall success rate
        metrics["overall_success_rate"] = self.metrics_calculator.calculate_success_rate(successes)
        
        # Time to goal statistics
        metrics["time_to_goal"] = self.metrics_calculator.calculate_time_to_goal(
            successes, steps_to_goal
        )
        
        # Path efficiency
        metrics["path_efficiency"] = self.metrics_calculator.calculate_path_efficiency(
            trajectories, goal_positions, successes
        )
        
        # Success by distance
        metrics["success_by_distance"] = self.metrics_calculator.calculate_success_by_distance(
            initial_distances, successes, self.eval_config.distance_bins
        )
        
        # Command smoothness
        metrics["command_smoothness"] = self.metrics_calculator.calculate_command_smoothness(commands)
        
        # Distance statistics
        metrics["initial_distance_stats"] = {
            "mean": float(jp.mean(initial_distances)),
            "std": float(jp.std(initial_distances)),
            "min": float(jp.min(initial_distances)),
            "max": float(jp.max(initial_distances))
        }
        
        metrics["final_distance_stats"] = {
            "mean": float(jp.mean(final_distances)),
            "std": float(jp.std(final_distances)),
            "min": float(jp.min(final_distances)),
            "max": float(jp.max(final_distances))
        }
        
        # Average distance improvement
        distance_improvements = initial_distances - final_distances
        metrics["distance_improvement"] = {
            "mean": float(jp.mean(distance_improvements)),
            "std": float(jp.std(distance_improvements)),
            "max": float(jp.max(distance_improvements))
        }
        
        return metrics
    
    def _create_visualizations(
        self,
        trajectories: jp.ndarray,
        goal_positions: jp.ndarray,
        initial_distances: jp.ndarray,
        successes: jp.ndarray,
        steps_to_goal: jp.ndarray,
        commands: jp.ndarray,
        metrics: Dict[str, Any],
    ):
        """Create and save visualization plots."""
        # Create plot directory
        plot_dir = Path(self.eval_config.plot_dir)
        plot_dir.mkdir(parents=True, exist_ok=True)
        
        if self.eval_config.verbose:
            print(f"\nCreating visualizations in {plot_dir}/...")
        
        # Convert to numpy for plotting
        trajectories_np = np.array(trajectories)
        goal_positions_np = np.array(goal_positions)
        successes_np = np.array(successes)
        steps_to_goal_np = np.array(steps_to_goal)
        commands_np = np.array(commands)
        
        self.visualizer.plot_trajectory_heatmap(
            trajectories_np, goal_positions_np, successes_np,
            save_path=plot_dir / "trajectory_heatmap.png"
        )

        self.visualizer.plot_success_by_distance(
            metrics["success_by_distance"],
            save_path=plot_dir / "success_by_distance.png"
        )

        self.visualizer.plot_time_distribution(
            steps_to_goal_np, successes_np, self.eval_config.episode_length,
            save_path=plot_dir / "time_distribution.png"
        )

        self.visualizer.plot_command_distributions(
            commands_np,
            save_path=plot_dir / "command_distributions.png"
        )
        
        if self.eval_config.verbose:
            print(f"✓ Visualizations saved to {plot_dir}/")
    
    def _save_results(
        self,
        metrics: Dict[str, Any],
        successes: jp.ndarray,
        initial_distances: jp.ndarray
    ):
        """Save evaluation results to JSON."""
        results = {
            "timestamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
            "eval_config": self.eval_config.to_dict(),
            "metrics": metrics,
            "total_episodes": int(len(successes)),
            "summary": {
                "success_rate": metrics["overall_success_rate"],
                "avg_time_to_goal": metrics["time_to_goal"]["mean"],
                "path_efficiency": metrics["path_efficiency"]["mean"],
                "distance_improvement": metrics["distance_improvement"]["mean"]
            }
        }
        
        # Save to JSON
        results_path = Path(self.eval_config.results_dir) / "results.json"
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2, default=float)
        
        if self.eval_config.verbose:
            print(f"✓ Results saved to {results_path}")
        
        return results_path
    
    def _print_summary(self, metrics: Dict[str, Any], eval_time: float):
        """Print evaluation summary."""
        nav_checkpoint_name = Path(self.navigation_checkpoint).parts[-2]
        
        print("\n" + "=" * 60)
        print("Navigation Evaluation Results")
        print("=" * 60)
        print(f"Model: {nav_checkpoint_name}")
        print(f"Total Episodes: {self.eval_config.num_envs * self.eval_config.num_episodes_per_env}")
        print(f"Evaluation Time: {eval_time:.1f}s")
        print()
        
        print("Performance Metrics:")
        print(f"- Overall Success Rate: {metrics['overall_success_rate']:.1f}%")
        print(f"- Average Time to Goal: {metrics['time_to_goal']['mean']:.1f} ± {metrics['time_to_goal']['std']:.1f} steps")
        print(f"- Path Efficiency: {metrics['path_efficiency']['mean']:.3f} ± {metrics['path_efficiency']['std']:.3f}")
        print(f"- Distance Improvement: {metrics['distance_improvement']['mean']:.2f} ± {metrics['distance_improvement']['std']:.2f}m")
        print()
        
        print("Success Rate by Distance:")
        for dist_range, stats in metrics["success_by_distance"].items():
            print(f"- {dist_range}: {stats['success_rate']:.1f}% ({stats['successful']}/{stats['total']})")
        print()
        
        print("Command Smoothness:")
        print(f"- Overall variation: {metrics['command_smoothness']['overall']:.4f}")
        print(f"- Vx variation: {metrics['command_smoothness']['vx_variation']:.4f}")
        print(f"- Vy variation: {metrics['command_smoothness']['vy_variation']:.4f}")
        print(f"- Vyaw variation: {metrics['command_smoothness']['vyaw_variation']:.4f}")