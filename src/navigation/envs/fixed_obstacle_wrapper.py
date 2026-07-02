"""
Fixed Obstacle Environment Wrapper

Wraps Go1NavigationForestEnvV5 (and any compatible forest env) to use
pre-defined obstacle configurations instead of generating random obstacles
on each reset.

This is essential for scenario-based demonstration collection where the
expert's pre-planned paths are specific to exact obstacle configurations.
"""

import jax
import jax.numpy as jp
from mujoco import mjx
from mujoco.mjx._src import math as mjx_math
from mujoco_playground._src import mjx_env

from .go1_navigation_forest_env_v5 import (
    Go1NavigationForestEnvV5,
    Q_X_INDEX,
    Q_Y_INDEX,
    Q_QUAT_INDICES,
    Q_FIRST_NONFREE_JOINT_INDEX
)


class FixedObstacleWrapper:
    """
    Wrapper that injects fixed obstacles into the forest environment.

    This allows using pre-generated scenarios with specific obstacle
    configurations instead of random Poisson point process generation.
    """

    def __init__(
        self,
        base_env: Go1NavigationForestEnvV5,
        obstacle_positions: jp.ndarray,
        start_position: jp.ndarray = None,
        goal_position: jp.ndarray = None,
    ):
        """
        Initialize wrapper with fixed obstacles.

        Args:
            base_env: Go1NavigationForestEnvV5 instance
            obstacle_positions: Fixed obstacle positions (N, 2)
            start_position: Fixed start position [x, y] (optional)
            goal_position: Fixed goal position [x, y] (optional)
        """
        self.base_env = base_env
        self.fixed_obstacle_positions = jp.array(obstacle_positions)
        self.fixed_start_position = jp.array(start_position) if start_position is not None else None
        self.fixed_goal_position = jp.array(goal_position) if goal_position is not None else None

        # Generate obstacle shapes for the fixed positions
        # Use all circles with default radius
        num_obstacles = len(obstacle_positions)
        obstacle_shapes = jp.zeros((num_obstacles, 6))
        obstacle_shapes = obstacle_shapes.at[:, 0].set(0)  # shape_type = 0 (circle)
        obstacle_shapes = obstacle_shapes.at[:, 2].set(0.3)  # param1 = radius (0.3m)
        self.fixed_obstacle_shapes = obstacle_shapes

        # Delegate all environment attributes to base_env
        self.mjx_model = base_env.mjx_model
        self.obs_size = base_env.obs_size
        self.action_size = base_env.action_size
        self.room_xdim = base_env.room_xdim
        self.room_ydim = base_env.room_ydim
        self._config = base_env._config
        self._wall_buffer = base_env._wall_buffer

    def reset(
        self, 
        rng: jax.Array, 
        min_goal_distance: float = None, 
        max_goal_distance: float = None
    ):
        """
        Reset environment with fixed obstacles from scenario.

        This overrides the base environment's reset to inject
        scenario-specific obstacles instead of generating random ones.

        `min_goal_distance` and `max_goal_distance` are ignored
        since start and goal positions are fixed.
        """
        # Use fixed start position if provided, otherwise generate one
        if self.fixed_start_position is not None:
            spawn_pos = self.fixed_start_position
        else:
            # Generate spawn position avoiding fixed obstacles
            rng, spawn_key = jax.random.split(rng)
            spawn_pos = self.base_env._generate_spawn_position(
                spawn_key, self.fixed_obstacle_positions, self._wall_buffer
            )

        # Initialize robot at spawn position
        qpos = self.base_env._init_q
        qvel = jp.zeros(self.mjx_model.nv)
        xy_indices = jp.array([Q_X_INDEX, Q_Y_INDEX])
        qpos = qpos.at[xy_indices].set(spawn_pos)

        # Randomize yaw orientation
        rng, yaw_key = jax.random.split(rng)
        yaw = jax.random.uniform(yaw_key, (1,), minval=-jp.pi, maxval=jp.pi)
        quat = mjx_math.axis_angle_to_quat(jp.array([0, 0, 1]), yaw)
        new_quat = mjx_math.quat_mul(qpos[Q_QUAT_INDICES[0]:Q_QUAT_INDICES[-1] + 1], quat)
        qpos = qpos.at[Q_QUAT_INDICES[0]:Q_QUAT_INDICES[-1] + 1].set(new_quat)

        # Initialize robot
        data = mjx_env.init(
            self.mjx_model,
            qpos=qpos,
            qvel=qvel,
            ctrl=qpos[Q_FIRST_NONFREE_JOINT_INDEX:]
        )

        # Use fixed goal position if provided, otherwise generate one
        if self.fixed_goal_position is not None:
            goal_pos = self.fixed_goal_position
        else:
            # Generate goal position avoiding fixed obstacles
            rng, goal_key = jax.random.split(rng)
            goal_pos = self.base_env._generate_goal_position_with_obstacles(
                goal_key, spawn_pos, self.fixed_obstacle_positions, self._wall_buffer
            )

        # Create info dictionary with FIXED obstacles  
        # Generate required obstacle metadata to match base environment
        num_obstacles = len(self.fixed_obstacle_positions)
        obstacle_orientations = jp.zeros(num_obstacles)  # All circles have no orientation
        obstacle_shape_types = jp.zeros(num_obstacles, dtype=jp.int32)  # All circles (type 0)
        
        # Extract shape configuration from base environment config
        shape_config = self.base_env._config.obstacle_config.shape_config
        circle_prob = float(shape_config.circle_prob)
        rectangle_prob = float(shape_config.rectangle_prob) 
        ellipse_prob = float(shape_config.ellipse_prob)
        circle_radius = float(shape_config.circle_radius)
        rectangle_width = float(shape_config.rectangle_width)
        rectangle_length = float(shape_config.rectangle_length)
        ellipse_semi_major = float(shape_config.ellipse_semi_major)
        ellipse_semi_minor = float(shape_config.ellipse_semi_minor)
        
        # Create obstacle_shape_info array with shape (N, 8) to match base environment
        obstacle_shape_info = jp.zeros((num_obstacles, 8))
        obstacle_shape_info = obstacle_shape_info.at[:, 0].set(circle_prob)
        obstacle_shape_info = obstacle_shape_info.at[:, 1].set(rectangle_prob)
        obstacle_shape_info = obstacle_shape_info.at[:, 2].set(ellipse_prob)
        obstacle_shape_info = obstacle_shape_info.at[:, 3].set(circle_radius)
        obstacle_shape_info = obstacle_shape_info.at[:, 4].set(rectangle_width)
        obstacle_shape_info = obstacle_shape_info.at[:, 5].set(rectangle_length)
        obstacle_shape_info = obstacle_shape_info.at[:, 6].set(ellipse_semi_major)
        obstacle_shape_info = obstacle_shape_info.at[:, 7].set(ellipse_semi_minor)
        
        info = {
            "rng": rng,
            "goal_position": goal_pos,
            "spawn_position": spawn_pos,
            "obstacle_positions": self.fixed_obstacle_positions,  # Use fixed obstacles!
            "obstacle_orientations": obstacle_orientations,  # For plotting
            "obstacle_shape_info": obstacle_shape_info,  # For plotting
            "obstacle_shape_types": obstacle_shape_types,  # Actual selected shapes
            "obstacle_shapes": self.fixed_obstacle_shapes,  # Legacy field
            "previous_distance_to_goal": jp.linalg.norm(goal_pos - spawn_pos),
            "episode_start_time": 0,
            "locomotion_obs": {}
        }

        # V5 compat: pre-seed action_history so the pytree stays invariant under
        # jax.lax.scan. V5.step() adds this key on the first transition; if it
        # is absent at reset the carry's pytree changes shape between iter 0
        # and iter 1 and tracing fails. Harmless for V3/V2/V1 (they ignore it).
        if hasattr(self.base_env, "action_history_len"):
            info["action_history"] = jp.zeros((self.base_env.action_history_len, 3))

        # Reset metrics
        metrics = {}
        for k in self._config.reward_config.scales:
            metrics[f"reward/{k}"] = jp.zeros(())

        # Get observations using base environment's method
        obs = self.base_env._get_obs(data, info)

        # Update locomotion observation
        action = jp.zeros(self.mjx_model.nu)
        info["locomotion_obs"] = self.base_env._get_locomotion_obs(data, info, action)

        reward, done = jp.zeros(2)

        # Import State from the correct module
        return mjx_env.State(data, obs, reward, done, metrics, info)

    def step(self, state, action):
        """Step environment (delegate to base environment)."""
        return self.base_env.step(state, action)

    def __getattr__(self, name):
        """Delegate any other attribute access to base environment."""
        return getattr(self.base_env, name)
