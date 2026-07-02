import importlib
import jax
import jax.numpy as jp
import sys
import os
import time
from pathlib import Path
import json
from datetime import datetime
from ml_collections import config_dict
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Circle, Polygon, Ellipse
import typer

import envs
from envs.hierarchical_navigation_wrapper import HierarchicalNavigationWrapper
from evaluation.utils.metrics import (
    calculate_time_to_goal,
    calculate_path_efficiency,
    calculate_success_by_distance,
    calculate_position_stats,
    calculate_command_smoothness,
    calculate_initial_distance_stats
)
from evaluation.utils.plotting import (
    plot_heatmap,
    plot_trajectories,
    plot_success_by_distance,
    plot_initial_distances,
    plot_time_distribution,
    plot_command_distributions,
    plot_commands_vs_episode_step,
    plot_failure_modes,
    plot_individual_episodes,
    plot_trajectory_comparison
)

from navigation.utils.load_checkpoint import load_checkpoint


def apply_command_smoothing(
    actions: jp.ndarray,
    prev_smoothed: jp.ndarray,
    alpha: float,
    smooth_vx: bool = False,
    smooth_vy: bool = False,
    smooth_vyaw: bool = True,
) -> jp.ndarray:
    """Apply exponential moving average (EMA) smoothing to velocity commands.

    Smoothed_t = alpha * raw_t + (1 - alpha) * smoothed_{t-1}

    Small alpha = heavy smoothing (more inertia, slower response).
    Large alpha = light smoothing (faster response, less oscillation damping).
    alpha = 1.0 = no smoothing (pass-through).

    Args:
        actions: Raw actions from policy, shape (num_envs, 3) = [vx, vy, vyaw].
        prev_smoothed: Previous smoothed actions, shape (num_envs, 3).
        alpha: Smoothing factor in (0, 1]. 0.15 is a reasonable default.
        smooth_vx: Whether to smooth forward velocity channel.
        smooth_vy: Whether to smooth lateral velocity channel.
        smooth_vyaw: Whether to smooth yaw rate channel.

    Returns:
        Smoothed actions, shape (num_envs, 3).
    """
    channel_alpha = jp.array([
        alpha if smooth_vx else 1.0,
        alpha if smooth_vy else 1.0,
        alpha if smooth_vyaw else 1.0,
    ])
    return channel_alpha * actions + (1.0 - channel_alpha) * prev_smoothed


class Evaluator:
    """A generic evaluator class for evaluating navigation policies."""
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
        # Strategy is optional (room-norm environments don't use it)
        if hasattr(self.eval_config, 'strategy') and 'strategy' in self.env_config:
            self.env_config.strategy = self.eval_config.strategy
        self.plot_waypoints = self.eval_config.plot_waypoints
        self.num_envs = self.eval_config.num_envs
        self.room_xdim = self.eval_config.room_xdim
        self.room_ydim = self.eval_config.room_ydim
        self.room_size = (self.room_xdim, self.room_ydim)
        print(f"Room size: {self.room_size} meters (xdim x ydim)")
        
        self.env_config.room_config.room_xdim = self.room_xdim
        self.env_config.room_config.room_ydim = self.room_ydim
        self.distance_bins = self.eval_config.distance_bins # For ensuring uniformly distributed initial distances

        # shape_config is optional (room-norm environments use simple obstacle format)
        if hasattr(self.eval_config, 'shape_config') and hasattr(self.env_config.obstacle_config, 'shape_config'):
            self.env_config.obstacle_config.shape_config = self.eval_config.shape_config

        # Apply obstacle config overrides from eval_config
        if self.eval_config.intensity:
            intensity = self.eval_config.intensity
            self.env_config.obstacle_config.intensity = intensity
        print(f"Obstacle Intensity: {self.env_config.obstacle_config.intensity}")

        if self.eval_config.circle_radius:
            circle_radius = self.eval_config.circle_radius
            if hasattr(self.env_config.obstacle_config, 'shape_config'):
                self.env_config.obstacle_config.shape_config.circle_radius = circle_radius
        if hasattr(self.env_config.obstacle_config, 'shape_config'):
            print(f"Shape config: {self.env_config.obstacle_config.shape_config}")
            print(f"Obstacle Radius: {self.env_config.obstacle_config.shape_config.circle_radius}")
        else:
            print(f"Obstacle Radius: {self.env_config.obstacle_config.radius}")

        # Apply reference_distance override from env_config (critical for V2 environment)
        # This ensures the evaluation uses the same reference_distance as training
        if hasattr(self.env_config, 'reference_distance'):
            ref_dist = self.env_config.reference_distance
            if hasattr(self.env_config, 'normalization_config'):
                self.env_config.normalization_config.reference_distance = ref_dist
            print(f"Reference distance: {ref_dist}")

        # Set path to saving results and plots
        # Note: main.py now handles test-specific path building via results_dir
        self.results_dir = self.eval_config.results_dir
        self.plot_dir = self.results_dir + "/plots"

        self.episode_length = self.eval_config.episode_length
        self.env_config.episode_length = self.episode_length
        print(f"Episode length: {self.episode_length}")

        # Store checkpoint paths
        self.navigation_checkpoint = self.eval_config.navigation_checkpoint
        self.locomotion_checkpoint = self.eval_config.locomotion_checkpoint

        # Load checkpoints
        policy_type = getattr(self.eval_config, 'policy_type', 'velocity')
        trajectory_config = getattr(self.eval_config, 'trajectory_config', None)
        pil_mode = getattr(self.eval_config, 'pil_mode', False)
        self.iql_mode = getattr(self.eval_config, 'iql_mode', False)

        nav_apply_fn, (nav_normalizer_params, nav_policy_params) = load_checkpoint(
            self.navigation_checkpoint,
            batched_fn=True,
            policy_type=policy_type,
            trajectory_config=trajectory_config,
            pil_mode=pil_mode
        )
        self.nav_apply_fn = nav_apply_fn
        locomotion_apply_fn, (locomotion_normalizer, locomotion_params) = load_checkpoint(
            self.locomotion_checkpoint
        )

        # Auto-derive the env's action_history_len from the checkpoint's obs width so the unified
        # `main.py evaluate --checkpoint <ckpt>` path self-configures for ANY k without hand-editing
        # the eval config (env obs = 2 base + 64 LIDAR + 3*k = 66 + 3k). Trained width = the
        # normalizer's 'state' vector (load_checkpoint sizes it to the checkpoint's obs for every
        # arch). If it can't be determined, the config value is kept and the obs-contract guard
        # below is the backstop. See state/k1_eval_obs_skew_correction.md.
        try:
            _trained_obs = int(jp.asarray(nav_normalizer_params['mean']['state']).shape[-1])
        except Exception:
            _trained_obs = None
        if _trained_obs is not None and 'action_history_len' in self.env_config:
            _delta = _trained_obs - 66
            if _delta >= 0 and _delta % 3 == 0:
                _k = _delta // 3
                if int(getattr(self.env_config, 'action_history_len', -1)) != _k:
                    print(f"  Auto-set env action_history_len "
                          f"{getattr(self.env_config, 'action_history_len', '?')} -> {_k} "
                          f"(derived from checkpoint obs_dim={_trained_obs})")
                    self.env_config.action_history_len = _k

        # Create navigation base environment
        self.base_env = envs.load(self.env_name, self.env_config)

        # Create wrapped environment.
        # raw_action_mode controls whether HierarchicalNavigationWrapper scales
        # the action by max_velocity before passing it to the locomotion policy
        # AND before storing it as state.info["hierarchical_velocity_commands"]
        # (which V5 reads verbatim into its action_history slot every step).
        #   - PPO/RL: policy outputs in [-1, 1]; wrapper MUST scale -> False.
        #   - PIL/BC: load_checkpoint with pil_mode=True ALREADY rescales the
        #     network output to expert/joystick range, so the wrapper must NOT
        #     scale again -> True. (For V5 this also makes the runtime
        #     action_history match the BC training data convention; for V3 the
        #     action_history is handled by Evaluator's own cmd_history buffer
        #     so the slot in state.obs is unused, but raw_action_mode=True is
        #     still the right setting for the locomotion command path.)
        #   - IQL/offline_rl: policy outputs in physical m/s units (the
        #     OfflineReplayBuffer derives velocities in m/s from the A*
        #     trajectory targets). The action loop already skips wrapper-side
        #     scaling for the displayed `actions` variable when iql_mode=True;
        #     the wrapper itself must also be in raw mode so it doesn't
        #     re-scale the action handed to step() and doesn't write a
        #     re-scaled value into V5's action_history. Same one-line fix as
        #     PIL/BC.
        # See experiment_for_paper/round5-V5-env/V5_BC_DATASET_BUG.md.
        # Explicit eval_config.raw_action_mode override takes precedence over
        # the pil_mode|iql_mode heuristic. Set explicitly when probing the
        # opposite convention (e.g., V5 IQL MLP with V2-style wrapper scaling).
        if 'raw_action_mode' in self.eval_config:
            raw_action_mode = bool(self.eval_config['raw_action_mode'])
        else:
            raw_action_mode = bool(
                self.eval_config.get('pil_mode', False)
                or self.eval_config.get('iql_mode', False)
            )
        self.env = HierarchicalNavigationWrapper(
            env=self.base_env,
            locomotion_apply_fn=locomotion_apply_fn,
            locomotion_params=(locomotion_normalizer, locomotion_params),
            locomotion_obs_size=48,  # FIXME: don't hardcode
            raw_action_mode=raw_action_mode,
        )

        # JIT environment functions
        self.reset_fn = jax.jit(self.env.reset)
        self.step_fn = jax.jit(self.env.step)
        
        # Setup for parallel evaluation
        self.reset_fn_batched = jax.vmap(self.reset_fn)
        self.step_fn_batched = jax.vmap(self.step_fn)
        
        # Store policy configuration for trajectory handling
        self.policy_type = policy_type

        # Command smoothing (EMA) configuration
        self.command_smoothing = getattr(self.eval_config, 'command_smoothing', None)
        if self.command_smoothing is not None and self.command_smoothing.enabled:
            print(f"  Command smoothing enabled: alpha={self.command_smoothing.alpha}, "
                  f"smooth_vx={self.command_smoothing.smooth_vx}, "
                  f"smooth_vyaw={self.command_smoothing.smooth_vyaw}")

        # Action history configuration (for policies trained with command history)
        traj_cfg = getattr(self.eval_config, 'trajectory_config', None)
        self.action_history_k = getattr(traj_cfg, 'action_history_k', 0) if traj_cfg else 0
        # Also check top-level config (for velocity policies without trajectory_config)
        if self.action_history_k == 0:
            self.action_history_k = getattr(self.eval_config, 'action_history_k', 0)
        if self.action_history_k > 0:
            print(f"  Action history enabled: K={self.action_history_k} "
                  f"(obs augmented by {self.action_history_k * 3}D)")

        # --- Obs-contract guard (R5 batch_0 audit, 2026-06-27) ---
        # evaluator.py is the spec-canonical density-sweep path (program.md §9) and
        # previously had NO check that the obs width fed to the policy matches what the
        # checkpoint trained on. With action_history_len (k) now a tunable knob, a
        # config/checkpoint k mismatch silently skews results (or crashes deep in JIT with
        # an opaque broadcast error). Fail loud and clearly BEFORE the env JITs / episodes run.
        #   trained width = normalizer 'state' vector (load_checkpoint sizes it to the
        #     checkpoint's obs for every architecture branch).
        #   fed width = env 'state' obs (2 + LIDAR + action_history_len*3 = base_env.obs_size)
        #     + any history the evaluator appends itself (action_history_k*3, see rollout L362-364).
        # Defensive: if either width can't be determined, warn-skip rather than break a valid eval.
        # See state/k1_eval_obs_skew_correction.md.
        try:
            _trained_obs_dim = int(jax.numpy.asarray(nav_normalizer_params['mean']['state']).shape[-1])
        except Exception:
            _trained_obs_dim = None
        _env_state_dim = getattr(self.base_env, 'obs_size', None)
        if _trained_obs_dim is not None and _env_state_dim is not None:
            _env_state_dim = int(_env_state_dim)
            _appended = self.action_history_k * 3 if self.action_history_k > 0 else 0
            _fed_obs_dim = _env_state_dim + _appended
            if _fed_obs_dim != _trained_obs_dim:
                raise ValueError(
                    f"OBS CONTRACT VIOLATION (evaluator.py): navigation policy trained on "
                    f"obs_dim={_trained_obs_dim} but eval will feed obs_dim={_fed_obs_dim} "
                    f"(env 'state'={_env_state_dim} at action_history_len="
                    f"{getattr(self.env_config, 'action_history_len', '?')}"
                    f"{f' + evaluator-appended cmd_history={_appended}' if _appended else ''}). "
                    f"Align ENV_CONFIG.action_history_len (and/or EVAL_CONFIG.action_history_k) with "
                    f"the checkpoint. Checkpoint: {self.navigation_checkpoint}. "
                    f"(R5 obs-skew guard; state/k1_eval_obs_skew_correction.md)"
                )
            elif getattr(self.eval_config, 'verbose', False):
                print(f"  ✓ Obs-contract OK: trained obs_dim={_trained_obs_dim} == fed obs_dim={_fed_obs_dim}")
        else:
            print(f"  ⚠ Obs-contract guard skipped (trained_obs_dim={_trained_obs_dim}, "
                  f"env_state_dim={_env_state_dim}) — could not determine both widths.")

        if policy_type == "trajectory":
            # For trajectory policies, use nav_apply_fn directly (it's already batched)
            self.apply_fn_batched = nav_apply_fn
        else:
            # For velocity policies, use vmap to process batched observations
            # nav_apply_fn expects single observations when loaded with batched_fn=True
            self.apply_fn_batched = jax.vmap(self.nav_apply_fn)

        if self.eval_config.verbose:
            print(f"✓ Environment setup complete")

    def evaluate(self) -> bool:
        """
        Run parallel evaluation across multiple environments.

        Returns:
            bool: True if evaluation completes successfully.

        Side Effects:
            - Saves evaluation metrics as a JSON file in the results directory.
            - Optionally saves plots in the plot directory if configured.
            - Prints progress and summary information if verbose mode is enabled.
        """
        if self.eval_config.verbose:
            print(f"\nStarting parallel evaluation...")
            print(f"  - Parallel environments: {self.num_envs}")
            print(f"  - Episodes per environment: {self.eval_config.num_episodes_per_env}")
            print(f"  - Total episodes: {self.num_envs * self.eval_config.num_episodes_per_env}")
        
        start_time = time.time()

        # Store data for all episodes
        all_initial_distances = []
        all_goal_positions = []
        all_trajectories = []
        all_commands = []
        all_successes = []
        all_steps_to_goal = []
        all_rewards = []
        
        # Store obstacle info for all episodes
        all_obstacle_positions = []
        all_obstacle_orientations = []
        all_obstacle_shape_types = []
        
        if self.plot_waypoints:
            # Store waypoints for all episodes
            all_waypoints = []
        
            # Store A* success data for all episodes
            all_astar_successes = []

        # Store failure data for all episodes
        all_collisions = []
        all_falls = []
        all_timeouts = []

        num_distance_bins = len(self.distance_bins) - 1
        num_episodes = self.num_envs * self.eval_config.num_episodes_per_env

        # PRE-GENERATE ALL EPISODE RNG KEYS FOR DETERMINISTIC EVALUATION
        # This ensures identical scenarios across runs (matching PIL/IQL evaluation approach)
        if self.eval_config.verbose:
            print(f"Pre-generating {self.eval_config.num_episodes_per_env} deterministic episode keys (seed={self.eval_config.seed})...")
        episode_keys = []
        episode_rng = jax.random.PRNGKey(self.eval_config.seed)
        for i in range(self.eval_config.num_episodes_per_env):
            episode_rng, episode_key = jax.random.split(episode_rng)
            episode_keys.append(episode_key)

        # Run evaluation episodes
        for episode_idx in range(self.eval_config.num_episodes_per_env):
            # Use pre-generated episode key for deterministic environment reset
            episode_key = episode_keys[episode_idx]
            episode_key, *reset_rngs = jax.random.split(episode_key, self.eval_config.num_envs + 1)
            reset_rngs = jp.stack(reset_rngs)

            j = episode_idx % num_distance_bins
            print(f"Batch {episode_idx + 1}/{self.eval_config.num_episodes_per_env}")
            # print(f"Episode {episode_idx + 1}/{self.eval_config.num_episodes_per_env}: Distance bin {j} ({self.distance_bins[j]}m to {self.distance_bins[j + 1]}m)")
            # min_goal_distance = max(self.env_config.goal_config.min_goal_distance, self.distance_bins[j])
            # max_goal_distance = min(self.env_config.goal_config.max_goal_distance, self.distance_bins[j + 1])
            # min_goal_distances = jp.zeros(self.num_envs) + min_goal_distance
            # max_goal_distances = jp.zeros(self.num_envs) + max_goal_distance
            states = self.reset_fn_batched(reset_rngs) # NOTE: `min_goal_distances` and `max_goal_distances` aren't used in current env implementation

            goal_positions = states.info['goal_position'] # (num_envs, 2)
            spawn_positions = states.info['spawn_position'] # (num_envs, 2)
            obstacle_positions = states.info['obstacle_positions']
            # These fields are optional (room-norm envs use obstacle_shapes instead)
            obstacle_orientations = states.info.get('obstacle_orientations', None)
            obstacle_shape_info = states.info.get('obstacle_shape_info', None)
            obstacle_shape_types = states.info.get('obstacle_shape_types', None)
            
            if self.plot_waypoints:
                # Extract waypoints and A* success flags
                waypoints_world = states.info['waypoints_world']  # (num_envs, max_waypoints, 2)
                astar_successes = states.info['astar_success']  # (num_envs,) boolean array

            # Calculate initial distances from spawn to goal for each env
            initial_distances = jp.linalg.norm(goal_positions - spawn_positions, axis=1)

            # Store episode data for the batch
            episode_trajectories = [spawn_positions]
            episode_commands = []
            episode_successes = jp.zeros(self.num_envs)
            episode_steps_to_goal = jp.ones(self.num_envs) * self.episode_length
            episode_rewards = jp.zeros(self.num_envs)

            # Initialize EMA state for command smoothing (reset each episode batch)
            ema_prev = jp.zeros((self.num_envs, 3))

            # Initialize action history buffer (reset each episode batch)
            if self.action_history_k > 0:
                cmd_history = jp.zeros((self.num_envs, self.action_history_k * 3))

            # Store episode failure data
            episode_collisions = jp.zeros(self.num_envs)
            episode_falls = jp.zeros(self.num_envs)
            episode_timeouts = jp.zeros(self.num_envs)
            
            # Run an episode
            for step in range(self.episode_length):
                # Get actions from navigation policy using episode-specific RNG
                episode_key, *action_rngs = jax.random.split(episode_key, self.num_envs + 1)
                action_rngs = jp.stack(action_rngs)
                
                # Augment observations with action history if enabled
                obs = states.obs['state']
                if self.action_history_k > 0:
                    obs = jp.concatenate([obs, cmd_history], axis=-1)

                if self.policy_type == "trajectory":
                    # For trajectory policies, pass environment states for trajectory-to-velocity conversion
                    normalized_actions = self.apply_fn_batched(obs, action_rngs, states)
                else:
                    # For velocity policies, use standard interface
                    normalized_actions = self.apply_fn_batched(obs, action_rngs)

                # Apply EMA command smoothing if enabled
                if self.command_smoothing is not None and self.command_smoothing.enabled:
                    normalized_actions = apply_command_smoothing(
                        normalized_actions, ema_prev,
                        alpha=self.command_smoothing.alpha,
                        smooth_vx=self.command_smoothing.smooth_vx,
                        smooth_vy=self.command_smoothing.smooth_vy,
                        smooth_vyaw=self.command_smoothing.smooth_vyaw,
                    )
                    ema_prev = normalized_actions

                # Update action history buffer with latest commands
                if self.action_history_k > 0:
                    if self.action_history_k > 1:
                        # Shift: drop oldest (first 3), append newest at end
                        # Training data order: [cmd_{t-K}, ..., cmd_{t-1}] (oldest to newest)
                        cmd_history = jp.concatenate([
                            cmd_history[:, 3:],
                            normalized_actions,
                        ], axis=-1)
                    else:
                        cmd_history = normalized_actions

                # Scale actions by max velocity (unless iql_mode - IQL outputs raw actions)
                if self.iql_mode:
                    # IQL is trained on raw expert actions, no scaling needed
                    actions = normalized_actions
                else:
                    actions = normalized_actions * self.env.max_velocity

                # Confirm the first step is proper
                if step == 0 and episode_idx == 0:
                    print(f"First step of the episode:")
                    obs_data = states.obs['state']
                    print(f"  - Observation shape: {obs_data.shape}")
                    print(f"  - First action: vx={float(actions[0,0]):.3f}, vy={float(actions[0,1]):.3f}, vyaw={float(actions[0,2]):.3f}")
                    print(f"  - First goal: {states.info['goal_position'][0]}")

                # Take a step in each environment
                states = self.step_fn_batched(states, normalized_actions)

                # Track robot positions
                robot_positions = states.data.qpos[:, :2]  # (num_envs, 2)
                episode_trajectories.append(robot_positions)

                # Track robot commands
                episode_commands.append(actions)

                # Track robot successes and steps to goal
                reached_goals = states.metrics['reward/goal_reached'] > 0
                newly_reached = reached_goals & (episode_successes == 0)
                episode_successes = jp.where(newly_reached, 1, episode_successes)
                episode_steps_to_goal = jp.where(newly_reached, step + 1, episode_steps_to_goal)

                # Track failures
                collided = states.metrics['reward/collision'] < 0
                fallen = states.metrics['reward/fall'] < 0
                timed_out = (step == self.episode_length - 1) & (episode_successes == 0) & ~collided & ~fallen
                episode_collisions = jp.where(collided & (episode_collisions == 0), 1, episode_collisions)
                episode_falls = jp.where(fallen & (episode_falls == 0), 1, episode_falls)
                episode_timeouts = jp.where(timed_out & (episode_timeouts == 0), 1, episode_timeouts)

                episode_rewards += states.reward

                # Show progress
                if self.eval_config.verbose and step % 100 == 0:
                    current_success_rate = jp.mean(episode_successes) * 100
                    print(f"    Step {step}: Success rate so far: {current_success_rate:.1f}%")

            if self.eval_config.verbose:
                batch_success_rate = jp.mean(episode_successes) * 100
                print(f"    Batch success rate: {batch_success_rate:.1f}%")

                if self.plot_waypoints:
                    batch_astar_success_rate = jp.mean(astar_successes) * 100
                    print(f"    Batch A* success rate: {batch_astar_success_rate:.1f}%")
                

            # Convert episode trajectories and commands to arrays
            episode_trajectories = jp.stack(episode_trajectories, axis=1) # (num_envs, episode_length + 1, 2)
            episode_commands = jp.stack(episode_commands, axis=1) # (num_envs, episode_length, 3)
            
            # Store results
            all_trajectories.append(episode_trajectories)
            all_initial_distances.append(initial_distances)
            # print(f"{all_initial_distances[0].shape[0] = }")
            all_goal_positions.append(goal_positions)
            all_obstacle_positions.append(obstacle_positions)
            all_obstacle_orientations.append(obstacle_orientations)
            all_obstacle_shape_types.append(obstacle_shape_types)

            if self.plot_waypoints:
                all_waypoints.append(waypoints_world)
                all_astar_successes.append(astar_successes)

            all_commands.append(episode_commands)
            all_successes.append(episode_successes)
            all_steps_to_goal.append(episode_steps_to_goal)
            all_rewards.append(episode_rewards)

            # Store failures
            all_collisions.append(episode_collisions)
            all_falls.append(episode_falls)
            all_timeouts.append(episode_timeouts)

        # Concatenate results from all batches
        all_trajectories = jp.concatenate(all_trajectories, axis=0)
        all_commands = jp.concatenate(all_commands, axis=0)
        all_successes = jp.concatenate(all_successes, axis=0)
        all_steps_to_goal = jp.concatenate(all_steps_to_goal, axis=0)
        all_rewards = jp.concatenate(all_rewards, axis=0)
        all_initial_distances = jp.concatenate(all_initial_distances, axis=0)
        all_goal_positions = jp.concatenate(all_goal_positions, axis=0)
        all_obstacle_positions = jp.concatenate(all_obstacle_positions, axis=0) if all_obstacle_positions[0] is not None else None
        all_obstacle_orientations = jp.concatenate(all_obstacle_orientations, axis=0) if all_obstacle_orientations[0] is not None else None
        all_obstacle_shape_types = jp.concatenate(all_obstacle_shape_types, axis=0) if all_obstacle_shape_types[0] is not None else None
        
        if self.plot_waypoints:
            all_waypoints = jp.concatenate(all_waypoints, axis=0) if all_waypoints[0] is not None else None
            all_astar_successes = jp.concatenate(all_astar_successes, axis=0)
        
        # Concatenate failure data
        all_collisions = jp.concatenate(all_collisions, axis=0)
        all_falls = jp.concatenate(all_falls, axis=0)
        all_timeouts = jp.concatenate(all_timeouts, axis=0)

        # Clean command data: zero out commands after failure timesteps
        all_commands = self._clean_commands_after_failure(all_commands, all_steps_to_goal, all_successes)

        # Initialize metrics dictionary
        metrics = {}
        metrics["success_rate"] = float(jp.mean(all_successes))
        metrics["time_to_goal"] = calculate_time_to_goal(all_successes, all_steps_to_goal)
        metrics["path_efficiency"] = calculate_path_efficiency(all_trajectories, all_successes)
        metrics["initial_distances"] = calculate_initial_distance_stats(all_initial_distances)
        distance_bins = self.distance_bins[1:]
        metrics["success_by_distance"] = calculate_success_by_distance(all_initial_distances, all_successes, distance_bins)
        metrics["command_smoothness"] = calculate_command_smoothness(all_commands)
        metrics["position_data"] = calculate_position_stats(all_trajectories)

        # Compute failure metrics
        metrics["collision_rate"] = float(jp.mean(all_collisions))
        metrics["fall_rate"] = float(jp.mean(all_falls))
        metrics["timeout_rate"] = float(jp.mean(all_timeouts))
        
        if self.plot_waypoints:
            # Compute A* path planning success rate
            metrics["astar_success_rate"] = float(jp.mean(all_astar_successes))

        all_waypoints = all_waypoints if self.eval_config.plot_waypoints else None

        # Save plots
        if self.eval_config.save_plots:
            # Create plot directory
            plot_dir = Path(self.plot_dir)
            plot_dir.mkdir(parents=True, exist_ok=True)
            plot_dir = str(plot_dir)
            # Generate plots
            # plot_heatmap(all_trajectories, self.room_size, plot_dir)
            plot_trajectory_comparison(
                all_trajectories,
                all_goal_positions, 
                all_successes,
                all_collisions,
                self.room_size,
                plot_dir,
                seed=self.eval_config.seed
            )
            plot_trajectories(
                all_trajectories, 
                all_goal_positions, 
                all_successes, 
                all_collisions, 
                all_obstacle_positions, 
                obstacle_shape_info,
                all_obstacle_orientations,
                all_obstacle_shape_types,
                self.room_size, 
                plot_dir,
                self.eval_config.seed,
                num_trajectories_to_plot=self.eval_config.num_trajectories_to_plot,
                waypoints=all_waypoints
            )
            plot_success_by_distance(metrics["success_by_distance"], plot_dir)
            plot_initial_distances(all_initial_distances, self.distance_bins, plot_dir)
            plot_time_distribution(all_steps_to_goal, all_successes, self.episode_length, plot_dir)
            plot_command_distributions(all_commands, plot_dir)
            num_command_plots = plot_commands_vs_episode_step(
                all_commands, 
                plot_dir, 
                seed=self.eval_config.seed,
                successes=all_successes,
                collisions=all_collisions,
                falls=all_falls,
                timeouts=all_timeouts,
                steps_to_goal=all_steps_to_goal
            )

            # Generate failure plots
            plot_failure_modes(all_collisions, all_falls, all_timeouts, plot_dir)

            # Generate individual episode plots (like eval_forest_student.py)
            num_individual_plots = plot_individual_episodes(
                all_trajectories, 
                all_goal_positions, 
                all_successes, 
                all_collisions,
                all_obstacle_positions,
                obstacle_shape_info,
                all_obstacle_orientations,
                all_obstacle_shape_types,
                all_steps_to_goal,
                all_initial_distances,
                self.room_size,
                self.env_config,
                plot_dir,
                all_falls=all_falls,
                all_timeouts=all_timeouts,
                seed=self.eval_config.seed
            )

            print(f"✓ Plots saved to {plot_dir}")
            print(f"  - 7 aggregate analysis plots")
            print(f"  - {num_individual_plots} individual episode plots")
            print(f"  - {num_command_plots} episode command subplot plots")

        eval_time = time.time() - start_time
        metrics["evaluation_time_seconds"] = eval_time

        # Save metrics
        result_dir = Path(self.results_dir)
        result_dir.mkdir(parents=True, exist_ok=True)
        self._save_results(metrics)

        # Save trajectories as .npy file
        trajectories_path = result_dir / "trajectories.npy"
        np.save(trajectories_path, np.array(all_trajectories))

        # Save step to goal as .npy file
        steps_to_goal_path = result_dir / "steps_to_goal.npy"
        np.save(steps_to_goal_path, np.array(all_steps_to_goal))

        # Save goal positions as .npy file
        goal_positions_path = result_dir / "goal_positions.npy"
        np.save(goal_positions_path, np.array(all_goal_positions))

        # Save rewards as .npy file
        rewards_path = result_dir / "rewards.npy"
        np.save(rewards_path, np.array(all_rewards))

        # Save obstacle positions as .npy file
        if all_obstacle_positions is not None:
            obstacle_positions_path = result_dir / "obstacle_positions.npy"
            np.save(obstacle_positions_path, np.array(all_obstacle_positions))

        # Save velocity commands as .npy file (num_episodes, episode_length, 3) = [vx, vy, vyaw]
        commands_path = result_dir / "commands.npy"
        np.save(commands_path, np.array(all_commands))

        # Save per-episode data (commands + trajectory) for selected episodes
        # Uses same episode selection as individual_episode plots for consistency
        episode_data_dir = result_dir / "episode_data"
        episode_data_dir.mkdir(exist_ok=True)
        num_episodes = len(all_successes)
        if num_episodes <= 10:
            episodes_to_save = list(range(num_episodes))
        else:
            rng = np.random.RandomState(self.eval_config.seed)
            episodes_to_save = sorted(rng.choice(num_episodes, size=10, replace=False))
        for idx in episodes_to_save:
            ep_data = {
                'commands': np.array(all_commands[idx]),       # (episode_length, 3) = [vx, vy, vyaw]
                'trajectory': np.array(all_trajectories[idx]), # (episode_length+1, 2) = [x, y]
                'goal_position': np.array(all_goal_positions[idx]),
                'success': bool(all_successes[idx]),
                'steps_to_goal': int(all_steps_to_goal[idx]),
            }
            np.savez(episode_data_dir / f"episode_{idx+1:03d}.npz", **ep_data)
        if self.eval_config.verbose:
            print(f"✓ Episode data saved for {len(episodes_to_save)} episodes to {episode_data_dir}")

        # Save waypoints as .npy file
        if all_waypoints is not None:
            waypoints_path = result_dir / "waypoints.npy"
            np.save(waypoints_path, np.array(all_waypoints))

        if self.eval_config.verbose:
            print(f"DEBUG: Total episodes collected: {all_initial_distances.shape[0]}")
            print(f"DEBUG: Total successes: {jp.sum(all_successes)}")
            print(f"DEBUG: Success rate: {jp.mean(all_successes):.4f}")
            if self.plot_waypoints:
                print(f"DEBUG: A* success rate: {jp.mean(all_astar_successes):.4f}")
            print(f"\nEvaluation completed in {eval_time:.2f} seconds.")
        return True

    def _clean_commands_after_failure(self, all_commands, all_steps_to_goal, all_successes):
        """
        Zero out velocity commands after failure timesteps for failed episodes.
        
        Args:
            all_commands: JAX array of shape (num_episodes, episode_length, 3)
            all_steps_to_goal: JAX array of shape (num_episodes,) containing end timesteps
            all_successes: JAX array of shape (num_episodes,) indicating success/failure
            
        Returns:
            Cleaned commands array with zeros after failure timesteps
        """
        # Convert to numpy for easier indexing
        commands = np.array(all_commands)
        steps_to_goal = np.array(all_steps_to_goal)
        successes = np.array(all_successes)
        
        num_episodes, episode_length, num_commands = commands.shape
        
        # Create a mask for valid timesteps
        for ep_idx in range(num_episodes):
            if not bool(successes[ep_idx]):  # Episode failed
                failure_step = int(steps_to_goal[ep_idx])
                # Zero out commands after failure timestep
                if failure_step < episode_length:
                    commands[ep_idx, failure_step:, :] = 0.0
        
        # Convert back to JAX array
        return jp.array(commands)

    def _save_results(self, metrics):
        """Save evaluation results as a JSON file."""
        results = {
            "timestamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
            "eval_config": self.eval_config.to_dict(),
            "env_config": self.env_config.to_dict(),
            "metrics": metrics,
            "summary": {
                "success_rate": metrics["success_rate"],
                "avg_time_to_goal": metrics["time_to_goal"]["mean"],
                "avg_path_efficiency": metrics["path_efficiency"]["mean"],
            }
        }

        # Save to JSON
        results_path = Path(self.results_dir) / "metrics.json"
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2, default=float)
        
        if self.eval_config.verbose:
            print(f"✓ Results saved to {results_path}")
        
        return results_path
