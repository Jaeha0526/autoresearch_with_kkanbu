"""
Go1 Navigation Environment V5.

Extends V3 with:
1. Velocity smoothness rewards to reduce oscillations
2. Action history (last 3 actions) in observations
3. Updated observation size: 11D (2D base + 9D action history)

This environment is designed for both pure_rl and privileged_rl strategies.
"""

from typing import Any, Dict, Optional, Union
from pathlib import Path

import jax
import jax.numpy as jp
from jax import vmap, debug
from ml_collections import config_dict
from mujoco import mjx
from mujoco.mjx._src import math
import numpy as np

from mujoco_playground._src import collision
from mujoco_playground._src import mjx_env
from mujoco_playground._src.locomotion.go1 import base as go1_base
from mujoco_playground._src.locomotion.go1 import go1_constants as consts

from . import go1_navigation_env_v3

ACTION_SIZE = 3
# Legacy constants for k=3 (kept for backward-compat imports); actual sizes
# are computed dynamically from action_history_len in __init__.
OBSERVATION_SIZE = 11  # 2D base + 9D action history (action_history_len=3)
ACTION_HISTORY_SIZE = 9  # 3 previous actions * 3 dimensions each

# Used by Hierarchical Wrapper.
LOCOMOTION_OBSERVATION_SIZE = 48
NUM_JOINTS = 12

# Joint indices
Q_X_INDEX = 0
Q_Y_INDEX = 1
Q_Z_INDEX = 2
Q_QUAT_INDICES = [3, 4, 5, 6]
Q_FIRST_NONFREE_JOINT_INDEX = 7

EPSILON = 1e-8


def default_config() -> config_dict.ConfigDict:
    """Configuration for Go1NavigationEnvV5 with velocity smoothness and action history."""
    config = go1_navigation_env_v3.default_config()
    
    # Add velocity smoothness reward to reward config
    config.reward_config.scales.velocity_smoothness = -1.0  # Penalty for large velocity changes
    
    # Action history configuration
    config.action_history_len = 3  # Number of previous actions to track
    
    return config


class Go1NavigationEnvV5(go1_navigation_env_v3.Go1NavigationEnvV3):
    """
    Navigation environment with velocity smoothness rewards and action history.
    
    Key changes from V3:
    1. Tracks last 3 actions for smoothness computation and observations
    2. Adds velocity_smoothness reward to penalize abrupt velocity changes
    3. Observation size increased from 2D to 11D (2D base + 9D action history)
    """

    def __init__(
        self,
        config: config_dict.ConfigDict = default_config(),
        config_overrides: Optional[Dict[str, Union[str, int, list[Any]]]] = None
    ) -> None:
        super().__init__(config=config, config_overrides=config_overrides)
        
        # Action history configuration
        self.action_history_len = self._config.action_history_len
        print(f"Action history length: {self.action_history_len} steps")
        
        # Updated observation size: 2D base + action history (k steps * 3D each)
        self.obs_size = 2 + self.action_history_len * ACTION_SIZE
        print(f"Observation size: {self.obs_size}D (2D base + {self.action_history_len * ACTION_SIZE}D action history)")

    def reset(self, rng: jax.Array) -> mjx_env.State:
        """Reset environment with action history initialization."""
        # Get base reset state
        state = super().reset(rng)
        
        # Initialize action history with zeros
        action_history = jp.zeros((self.action_history_len, ACTION_SIZE))
        state.info["action_history"] = action_history
        
        # Update observation to include action history
        obs = self._get_obs(state.data, state.info)
        
        return state.replace(obs=obs)

    def step(self, state: mjx_env.State, action: jax.Array) -> mjx_env.State:
        """Execute one timestep with action history tracking and smoothness rewards."""
        def done_step(state, action):
            return state.replace(reward=0.0)

        def active_step(state, action):
            # Determine what action to track in history
            # When used with hierarchical wrapper, track the original velocity commands
            # Otherwise, track the direct action (for standalone use)
            if "hierarchical_velocity_commands" in state.info:
                # Hierarchical mode: track velocity commands, not joint actions
                action_to_track = state.info["hierarchical_velocity_commands"]
            else:
                # Standalone mode: track the action directly
                action_to_track = action
            
            # Update action history before stepping
            updated_info = self._update_action_history(state.info, action_to_track)
            updated_state = state.replace(info=updated_info)
            
            # Call parent step method
            new_state = super(Go1NavigationEnvV5, self).step(updated_state, action)
            
            return new_state

        return jax.lax.cond(state.done, done_step, active_step, state, action)

    def _get_obs(self, data: mjx.Data, info: Dict[str, Any]) -> Dict[str, jax.Array]:
        """
        Get observations including action history.

        Returns (2 + action_history_len*3)D observation:
        - goal_distance (1D), heading_to_goal (1D)
        - action_history (action_history_len*3 D): flattened last k actions
        """
        base_obs = super()._get_obs(data, info)
        action_history = info.get("action_history", jp.zeros((self.action_history_len, ACTION_SIZE)))
        action_history_flat = action_history.flatten()
        
        # Combine base state (2D) with action history (9D) = 11D total
        combined_state = jp.concatenate([base_obs['state'], action_history_flat])
        
        return {"state": combined_state}

    def _get_reward(
        self,
        data: mjx.Data,
        action: jax.Array,
        info: dict[str, Any],
        metrics: dict[str, Any],
        done: jax.Array,
    ) -> dict[str, jax.Array]:
        """Add velocity smoothness reward to base rewards."""
        # Get base rewards from parent
        base_rewards = super()._get_reward(data, action, info, metrics, done)
        
        # Add velocity smoothness reward
        # Use velocity commands if available, otherwise use action directly
        if "hierarchical_velocity_commands" in info:
            action_for_smoothness = info["hierarchical_velocity_commands"] 
        else:
            action_for_smoothness = action
        smoothness_reward = self._reward_velocity_smoothness(action_for_smoothness, info)
        
        return base_rewards | {"velocity_smoothness": smoothness_reward}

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

    def _get_locomotion_obs(self, data: mjx.Data, info: Dict[str, Any], action: jax.Array) -> Dict[str, jax.Array]:
        """
        Enhanced locomotion observations including action history.

        Size: 48D + (action_history_len * 3)D (base locomotion + flattened action history).
        """
        # Get base locomotion observations (48D)
        base_loco_obs = super()._get_locomotion_obs(data, info, action)
        
        # Get flattened action history (9D)
        action_history = info.get("action_history", jp.zeros((self.action_history_len, ACTION_SIZE)))
        action_history_flat = action_history.flatten()
        
        # Extend locomotion observations with action history
        enhanced_state = jp.concatenate([base_loco_obs["state"], action_history_flat])
        
        return {"state": enhanced_state}