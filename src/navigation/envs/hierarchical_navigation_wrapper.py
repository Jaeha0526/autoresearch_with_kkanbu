"""Hierarchical navigation wrapper that integrates frozen locomotion policy
e.g. that of the Go1.

This wrapper handles the conversion from (x, y, yaw) velocity commands to joint actions
using a pre-loaded locomotion policy.

Used in train_hierarchical_binary_success.py.
Used in all three evaluators.
"""

import jax
import jax.numpy as jp
from typing import Any, Dict, Callable
from brax.envs.base import Env, State

ACTION_SIZE = 3 # action size for navigation policy

class HierarchicalNavigationWrapper(Env):
    """Wrapper that enables hierarchical control for navigation.
    
    This wrapper:
    1. Accepts 3D (x, y, yaw) velocity commands from navigation policy
    2. Converts them to joint actions using frozen locomotion policy
    3. Maintains compatibility with Brax training infrastructure
    """
    
    def __init__(
        self,
        env: Env,
        locomotion_apply_fn: Callable,
        locomotion_params: Any,
        locomotion_obs_size: int = 48,
        raw_action_mode: bool = False,
    ):
        """Initialize hierarchical wrapper.

        Args:
            env: Base navigation environment (expects `self._num_joints` actions)
            locomotion_apply_fn: Locomotion network apply function
            locomotion_params: Pre-loaded locomotion parameters
            locomotion_obs_size: Size of locomotion observations (default: 48)
            raw_action_mode: If True, skip max_velocity scaling (for PIL/BC checkpoints
                that already output scaled velocity commands)
        """
        super().__init__()
        self._env = env
        self._locomotion_apply_fn = locomotion_apply_fn
        self._locomotion_params = locomotion_params  # Don't use device_put here
        self._locomotion_obs_size = locomotion_obs_size
        self._raw_action_mode = raw_action_mode

        # Override action size to be velocity commands
        self._action_size = ACTION_SIZE # [vx, vy, vyaw]

        # Extract data from environment
        self._observation_size = env.obs_size
        self._num_joints = env.num_joints
        self._max_velocity = env.max_velocity

    @property
    def observation_size(self) -> int:
        """Navigation observation size."""
        return self._observation_size
    
    @property
    def action_size(self) -> int:
        """Velocity command size."""
        return self._action_size
    
    @property
    def backend(self) -> str:
        """Backend type."""
        return getattr(self._env, 'backend', 'mjx')
    
    def reset(
        self, 
        rng: jax.Array, 
        min_goal_distance: float = None, 
        max_goal_distance: float = None
    ) -> State:
        """Reset environment and return navigation observations.""" 
        # Reset underlying environment
        state = self._env.reset(rng, min_goal_distance, max_goal_distance)
        
        # Initialize hierarchical velocity commands in state.info for consistent PyTree structure
        updated_info = state.info.copy()
        updated_info["hierarchical_velocity_commands"] = jp.zeros(ACTION_SIZE)
        state = state.replace(info=updated_info)
        
        return state
    
        # # Extract navigation observations
        # if isinstance(state.obs, dict) and 'navigation' in state.obs:
        #     nav_obs = state.obs['navigation']
        # else:
        #     # Fallback: create dummy navigation obs
        #     nav_obs = jp.zeros(self._observation_size)
        
        # # Store full observation in state.info for later use
        # info = state.info.copy()
        # info['full_obs'] = state.obs
        
        # # Return state with only navigation observations
        # return state.replace(obs=nav_obs, info=info)
    
    def step(self, state: State, action: jax.Array) -> State:
        """Step environment using hierarchical policy.

        Args:
            state: Current state
            action: 3D velocity commands [vx, vy, vyaw].
                    If raw_action_mode=False: each component ranges from (-1, 1), scaled by max_velocity
                    If raw_action_mode=True: already scaled velocity commands (for PIL/BC checkpoints)

        Returns:
            Next state with navigation observations
        """
        # Capture raw action before scaling (used downstream for V5 action history
        # and smoothness reward, so it stays in the same scale as BC targets).
        raw_action = action
        # Scale action by max velocity (skip if raw_action_mode for PIL/BC checkpoints)
        if not self._raw_action_mode:
            action = jp.multiply(action, self._max_velocity)

        # Get locomotion observations according to state.info
        full_locomotion_obs = state.info["locomotion_obs"]["state"]
        
        # Handle different observation sizes between environment versions
        # V3 and earlier: 48D locomotion observations
        # V5: 57D locomotion observations (48D base + 9D action history)
        # The locomotion policy was trained on 48D, so we need to extract the base part
        if full_locomotion_obs.shape[-1] == self._locomotion_obs_size:
            # Standard case: observation size matches expected size
            locomotion_obs = full_locomotion_obs
        elif full_locomotion_obs.shape[-1] > self._locomotion_obs_size:
            # V5 case: extract only the base locomotion observations (first 48D)
            # V5 format: [base_locomotion(48D), action_history(9D)]
            locomotion_obs = full_locomotion_obs[..., :self._locomotion_obs_size]
        else:
            # Fallback: pad if somehow smaller (shouldn't happen)
            pad_size = self._locomotion_obs_size - full_locomotion_obs.shape[-1]
            locomotion_obs = jp.pad(full_locomotion_obs, ((0, 0), (0, pad_size)), mode='constant')

        # Verify we now have the correct size
        assert locomotion_obs.shape[-1] == self._locomotion_obs_size

        # The locomotion policy observes a velocity command in its last 3 elements
        # Modify this velocity command (x, y, yaw) to match that of `action`
        locomotion_obs = locomotion_obs.at[..., -3:].set(action)
        
        # Get joint actions from frozen locomotion policy
        joint_actions = self._apply_locomotion_policy(locomotion_obs)
        
        # Store original velocity commands in state.info for V5 action history tracking
        # Update existing key to maintain consistent PyTree structure
        updated_info = state.info.copy()
        updated_info["hierarchical_velocity_commands"] = raw_action
        state = state.replace(info=updated_info)
        
        # Step underlying environment with joint actions
        state = self._env.step(state, joint_actions)
        return state
    
    def _apply_locomotion_policy(self, locomotion_obs: jax.Array) -> jax.Array:
        """Apply frozen locomotion policy to get joint actions.
        
        Args:
            locomotion_obs: Locomotion observations
            
        Returns:
            An array of joint actions
        """
        # Apply locomotion network
        joint_actions = self._locomotion_apply_fn(
            self._locomotion_params,
            locomotion_obs
        )
        
        # Ensure correct shape
        if joint_actions.ndim == 1 and joint_actions.shape[0] == self._num_joints:
            return joint_actions
        elif joint_actions.ndim == 2 and joint_actions.shape[-1] == self._num_joints:
            return joint_actions.squeeze(0)
        # else:
        #     # Fallback to zeros if something goes wrong
        #     return jp.zeros(self._num_joints)
    
    # Pass through other required attributes
    def __getattr__(self, name: str) -> Any:
        """Forward other attributes to wrapped environment."""
        return getattr(self._env, name)