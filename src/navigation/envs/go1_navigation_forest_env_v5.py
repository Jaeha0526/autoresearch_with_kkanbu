"""
Go1 Navigation Forest Environment V5.

Extends Go1NavigationForestEnvV3 with V5 features:
1. Velocity smoothness rewards to reduce oscillations
2. Action history (last k actions) in observations — tunable via config.action_history_len
3. Updated observation size: 2 + num_beams + k*3 (default k=3 → 75D)

This environment is designed for both pure_rl and privileged_rl strategies with LIDAR.
"""

import jax
import jax.numpy as jp
import mujoco
from typing import Dict, Any, Optional, Union, Tuple, List
from pathlib import Path
import numpy as np
from scipy import ndimage
import functools
import sys
import os

# Add src to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from ml_collections import config_dict
from mujoco_playground._src.locomotion.go1 import base as go1_base
from mujoco_playground._src.locomotion.go1 import go1_constants as consts
from mujoco_playground._src import mjx_env
from mujoco import mjx
from mujoco.mjx._src import math as mjx_math

from . import go1_navigation_env_v3
from . import go1_navigation_env_v5
from . import go1_navigation_forest_env_v3
from navigation.utils.lidar_simulation import simulate_lidar_2d_with_obstacles
from navigation.planning.astar_planner import AStarPlanner, smooth_path_line_of_sight

# Constants for joint indexing
Q_X_INDEX = 0
Q_Y_INDEX = 1
Q_QUAT_INDICES = [3, 4, 5, 6]
Q_FIRST_NONFREE_JOINT_INDEX = 7
EPSILON = 1e-8

ACTION_SIZE = 3
# Legacy constant for k=3; actual size computed dynamically from action_history_len.
ACTION_HISTORY_SIZE = 9  # 3 previous actions * 3 dimensions each


def default_config() -> config_dict.ConfigDict:
    """
    Default configuration for Go1NavigationForestEnvV5.
    Extends V3 forest config with V5 features.
    """
    config = go1_navigation_forest_env_v3.default_config()
    
    # Add V5 features
    config.reward_config.scales.velocity_smoothness = -1.0  # Penalty for large velocity changes
    config.action_history_len = 3  # Number of previous actions to track
    
    return config


class Go1NavigationForestEnvV5(go1_navigation_forest_env_v3.Go1NavigationForestEnvV3):
    """
    Forest navigation environment with velocity smoothness and action history.

    Observation size: 2 + num_beams + action_history_len*3
    (default action_history_len=3 → 75D; set to 0 to disable history).

    Key changes from V3:
    1. Velocity smoothness reward to penalise abrupt velocity changes
    2. Action history in observations (k previous actions, tunable)
    3. Combines LIDAR observations with action history
    """

    def __init__(
        self,
        config: config_dict.ConfigDict = default_config(),
        config_overrides: Optional[Dict[str, Union[str, int, list[Any]]]] = None
    ) -> None:
        # Initialize forest V3 base first
        super().__init__(config=config, config_overrides=config_overrides)
        
        # Add V5-specific features
        self.action_history_len = self._config.action_history_len
        print(f"Action history length: {self.action_history_len} steps")
        
        # Strategy already set by parent
        print("Strategy:", self.strategy)

        # Override observation size: 2D base + LIDAR + action history (k steps * 3D)
        action_history_size = self.action_history_len * ACTION_SIZE
        self.obs_size = 2 + self.num_beams + action_history_size
        print(f"Observation size: {self.obs_size}D (2D base + {self.num_beams}D LIDAR + {action_history_size}D action history)")

    def reset(
        self,
        rng: jax.Array,
        min_goal_distance: float = None,
        max_goal_distance: float = None
    ) -> mjx_env.State:
        """Reset environment with obstacles, action history, and enhanced observations."""
        # Use parent forest V3 reset logic for obstacles and waypoints
        state = super().reset(rng, min_goal_distance, max_goal_distance)
        
        # Initialize action history (V5 feature)
        action_history = jp.zeros((self.action_history_len, ACTION_SIZE))
        state.info["action_history"] = action_history
        
        # Update observation to include action history (now 75D instead of 66D)
        obs = self._get_obs(state.data, state.info)
        
        return state.replace(obs=obs)

    def step(self, state: mjx_env.State, action: jax.Array) -> mjx_env.State:
        """Execute step with forest logic, action history, and smoothness rewards."""
        def done_step(state, action):
            return state.replace(reward=0.0)
        
        def active_step(state, action):
            # Handle action history tracking (V5 feature)
            action_to_track = state.info.get("hierarchical_velocity_commands", action)
            updated_info = self._update_action_history(state.info, action_to_track)
            updated_state = state.replace(info=updated_info)
            
            # Implement forest V3 step logic manually to avoid inheritance issues
            if self.strategy == "privileged_rl":
                # Update waypoint tracking
                waypoint_info = self._update_waypoint_tracking(updated_state.data, updated_state.info)
                waypoint_state = updated_state.replace(info=waypoint_info)
                
                # Call base V3 step (from go1_navigation_env_v3)
                new_state = go1_navigation_env_v3.Go1NavigationEnvV3.step(self, waypoint_state, action)
                
                # Update distance tracking
                final_info = self._update_distance_tracking(new_state.data, new_state.info)
                return new_state.replace(info=final_info)
            elif self.strategy == "pure_rl":
                # Call base V3 step directly
                return go1_navigation_env_v3.Go1NavigationEnvV3.step(self, updated_state, action)
            else:
                raise ValueError(f"Unknown strategy: {self.strategy}")
        
        return jax.lax.cond(state.done, done_step, active_step, state, action)

    def _get_obs(self, data: mjx.Data, info: Dict[str, Any]) -> Dict[str, jax.Array]:
        """
        Get observations including LIDAR scan and action history.
        
        Returns 75D observation:
        - Base navigation (2D): goal_distance, heading_to_goal
        - LIDAR scan (64D): normalized distance readings
        - Action history (9D): flattened last 3 actions
        """
        # Get base 2D observation (goal_distance, heading_to_goal)
        robot_pos = self._get_robot_pos(data)
        goal_pos = info["goal_position"]

        # Goal direction and distance (from V3)
        goal_vec = goal_pos - robot_pos
        goal_distance = jp.linalg.norm(goal_vec)
        goal_distance = jp.clip(goal_distance / self.reference_distance, 0.0, 1.0)

        # Robot heading and heading to goal (from V3)
        quat = data.qpos[Q_QUAT_INDICES[0]:Q_QUAT_INDICES[-1] + 1]
        robot_heading = jp.arctan2(
            2.0 * (quat[0] * quat[3] + quat[1] * quat[2]),
            1.0 - 2.0 * (quat[2]**2 + quat[3]**2)
        )

        goal_angle = jp.arctan2(goal_vec[1], goal_vec[0])
        heading_to_goal = goal_angle - robot_heading
        normalized_heading = (heading_to_goal + jp.pi) / (2 * jp.pi)
        normalized_heading = normalized_heading % 1.0
        normalized_heading = normalized_heading * 2.0 - 1.0

        # Base 2D observation
        base_state = jp.array([goal_distance, normalized_heading])

        # Get LIDAR scan (from V3)
        obstacle_positions = info['obstacle_positions']
        obstacle_shape_info = info['obstacle_shape_info']
        obstacle_orientations = info['obstacle_orientations']
        obstacle_shape_types = info['obstacle_shape_types']
        rng = info['rng']

        rng, lidar_key = jax.random.split(rng)

        lidar_scan = simulate_lidar_2d_with_obstacles(
            robot_pos=robot_pos,
            robot_heading=robot_heading,
            obstacle_positions=obstacle_positions,
            obstacle_shape_info=obstacle_shape_info,
            obstacle_orientations=obstacle_orientations,
            obstacle_shape_types=obstacle_shape_types,
            num_beams=self.num_beams,
            max_range=self.max_range,
            rng_key=lidar_key,
            room_xdim=self.room_xdim,
            room_ydim=self.room_ydim,
        )

        # Get action history (from V5)
        action_history = info.get("action_history", jp.zeros((self.action_history_len, ACTION_SIZE)))
        action_history_flat = action_history.flatten()

        combined_state = jp.concatenate([base_state, lidar_scan, action_history_flat])

        if self.strategy == "pure_rl":
            return {"state": combined_state}
        elif self.strategy == "privileged_rl":
            privileged_state = jp.concatenate([combined_state, info["normalized_waypoints"]])
            return {
                "state": combined_state,
                "privileged_state": privileged_state
            }
        else:
            raise ValueError(f"Unknown strategy: {self.strategy}")

    def _get_termination(self, data: mjx.Data, info: Dict[str, Any]) -> jax.Array:
        """Episode terminates on fall, goal reached, wall collision, or obstacle collision."""
        # Get base termination from V5 (which inherits from V3)
        base_termination = super()._get_termination(data, info)
        
        # Add collision detection (same as V3)
        collision_cost = self._cost_collision(data, info)
        collision = collision_cost > 0.0
        return base_termination | collision

    def _get_reward(
        self,
        data: mjx.Data,
        action: jax.Array,
        info: dict[str, Any],
        metrics: dict[str, Any],
        done: jax.Array,
    ) -> dict[str, jax.Array]:
        """Combine forest V3 rewards with V5 smoothness rewards."""
        # Get base rewards from V5 (which inherits from V3)
        base_rewards = super()._get_reward(data, action, info, metrics, done)
        
        # Add forest-specific rewards
        additional_rewards = {
            "boundary": self._cost_boundary(data, info),
        }
        forest_rewards = base_rewards | additional_rewards
        
        # Add waypoint progress for privileged RL
        if self.strategy == "privileged_rl":
            offline_rewards = {
                "waypoint_progress": self._reward_waypoint_progress(data, info)
            }
            forest_rewards = forest_rewards | offline_rewards
        
        # Add velocity smoothness reward (V5 feature)
        # Use velocity commands if available, otherwise use action directly
        if "hierarchical_velocity_commands" in info:
            action_for_smoothness = info["hierarchical_velocity_commands"] 
        else:
            action_for_smoothness = action
        smoothness_reward = self._reward_velocity_smoothness(action_for_smoothness, info)
        
        return forest_rewards | {"velocity_smoothness": smoothness_reward}
        
    def _update_action_history(self, info: Dict[str, Any], action: jax.Array) -> Dict[str, Any]:
        """Update action history by shifting and adding new action."""
        if self.action_history_len == 0:
            return info
        action_history = info.get("action_history", jp.zeros((self.action_history_len, ACTION_SIZE)))
        new_history = jp.roll(action_history, shift=-1, axis=0)
        new_history = new_history.at[-1].set(action)
        updated_info = info.copy()
        updated_info["action_history"] = new_history
        return updated_info

    def _reward_velocity_smoothness(self, current_action: jax.Array, info: Dict[str, Any]) -> jax.Array:
        """
        Reward for smooth velocity commands.

        Computes the L2 norm of velocity changes between consecutive actions.
        Returns negative reward (penalty) for large changes.
        Returns 0.0 when action_history_len == 0 (no history to compare against).
        """
        if self.action_history_len == 0:
            return jp.array(0.0)
        action_history = info.get("action_history", jp.zeros((self.action_history_len, ACTION_SIZE)))
        previous_action = action_history[-1]
        velocity_change = jp.linalg.norm(current_action - previous_action)
        max_change = 2.0 * jp.sqrt(ACTION_SIZE)
        normalized_change = velocity_change / max_change
        return -normalized_change

    def _cost_collision(self, data: mjx.Data, info: dict[str, Any]) -> float:
        """Returns 1.0 if collision with obstacle or wall, 0.0 otherwise."""
        # Get wall collision from base V5 environment (which inherits from V3)
        wall_collision_cost = super()._cost_collision(data, info)

        obstacle_positions = info['obstacle_positions']

        if obstacle_positions is None or obstacle_positions.shape[0] == 0:
            return wall_collision_cost

        robot_pos = self._get_robot_pos(data)

        distances = jp.linalg.norm(obstacle_positions - robot_pos[None, :], axis=1)
        min_distance = jp.min(distances)

        obstacle_collision_cost = (min_distance < (self.obstacle_radius + self.robot_radius)).astype(jp.float32)

        return jp.maximum(wall_collision_cost, obstacle_collision_cost)

    def _cost_boundary(self, data: mjx.Data, info: dict[str, Any]) -> float:
        """Boundary cost for proximity to obstacles."""
        robot_pos = self._get_robot_pos(data)

        obstacle_positions = info['obstacle_positions']

        deltas = obstacle_positions - robot_pos[None, :]
        dists = jp.linalg.norm(deltas, axis=1)
        min_dist = jp.min(dists)

        d_coll = self.obstacle_radius + self.robot_radius
        d_safe = d_coll + self.boundary_safety_margin

        inv_dist = 1.0 / (min_dist + EPSILON)
        inv_safe = 1.0 / d_safe
        inv_coll = 1.0 / d_coll

        penalty = (inv_dist - inv_safe) / (inv_coll - inv_safe)
        penalty = jp.clip(penalty, 0.0, 1.0)

        return jp.where(min_dist < d_safe, penalty, 0.0)

    def _reward_waypoint_progress(self, data: mjx.Data, info: dict[str, Any]) -> float:
        """Reward for progress toward next waypoint."""
        waypoints = info['waypoints_world']
        current_idx = info['current_waypoint_idx']

        valid_waypoints = jp.all(waypoints >= -999, axis=1)
        num_valid = jp.sum(valid_waypoints)

        no_waypoints = num_valid == 0
        at_last_waypoint = current_idx >= num_valid - 1
        should_return_zero = no_waypoints | at_last_waypoint

        def calculate_progress():
            robot_pos = self._get_robot_pos(data)
            current_waypoint = waypoints[current_idx]

            current_distance = jp.linalg.norm(robot_pos - current_waypoint)
            previous_distance = info['previous_distance_to_waypoint']

            progress = previous_distance - current_distance

            # Use reference_distance for normalization
            normalized_progress = progress / self.reference_distance

            return normalized_progress

        def return_zero():
            return 0.0

        return jax.lax.cond(should_return_zero, return_zero, calculate_progress)

