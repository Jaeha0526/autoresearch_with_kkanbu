"""
Scale-invariant forest navigation environment with LIDAR (V3).

This environment extends Go1NavigationEnvV3 with LIDAR observations for
obstacle-rich forest environments.

Observation: 66D (2D base + 64D LIDAR)
- goal_distance (1D) - clip(dist/reference_distance, 0, 1) 
- heading_to_goal (1D) - angle difference between robot heading and goal direction
- lidar_scan (64D) - normalized LIDAR readings

Convention: 0.0 = close, 1.0 = far (new convention, invert_lidar=False)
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
from navigation.utils.lidar_simulation import simulate_lidar_2d_with_obstacles
from navigation.planning.astar_planner import AStarPlanner, smooth_path_line_of_sight

# Constants for joint indexing
Q_X_INDEX = 0
Q_Y_INDEX = 1
Q_QUAT_INDICES = [3, 4, 5, 6]
Q_FIRST_NONFREE_JOINT_INDEX = 7
EPSILON = 1e-8


def default_config() -> config_dict.ConfigDict:
    """
    Default configuration for Go1 navigation forest environment V3.
    Uses scale-invariant observation design.
    """
    config = go1_navigation_env_v3.default_config()
    config.strategy = "pure_rl"  # Options: "pure_rl", "privileged_rl"
    config.reward_config.scales = config_dict.create(
        # Main navigation objectives
        goal_reached=250,
        goal_progress=10,
        waypoint_progress=20,
        goal_distance=-0.01,

        # Safety constraints
        collision=-10,
        boundary=-0.5,
        fall=-50,
    )
    config.room_config = config_dict.create(
        xml_path="src/navigation/xmls/scene_mjx_feetonly_flat_terrain.xml",
        room_xdim=30,
        room_ydim=30,
        wall_buffer=1.0
    )
    config.spawn_config = config_dict.create(
        method="uniform",
        distance_bias=0.0,
        max_spawn_candidates=100,
    )
    config.goal_config = config_dict.create(
        goal_radius=0.5,
        max_goal_distance=float('inf'),
        min_goal_distance=1.0,
        max_goal_candidates=100,
    )
    config.obstacle_config = config_dict.create(
        intensity=1/25,
        boundary_safety_margin=0.5,
        max_obstacles=300,
        shape_config=config_dict.create(
            circle_prob=1,
            rectangle_prob=0,
            ellipse_prob=0,
            circle_radius=0.3,
            rectangle_width=0.3,
            rectangle_length=0.3,
            ellipse_semi_major=0.3,
            ellipse_semi_minor=0.4,
        ),
    )
    config.lidar_config = config_dict.create(
        num_beams=64,
        max_range=10,
    )
    config.planner_config = config_dict.create(
        grid_resolution=0.2,
        max_iterations=100000,
    )
    return config


class Go1NavigationForestEnvV3(go1_navigation_env_v3.Go1NavigationEnvV3):
    """
    Scale-invariant forest navigation environment with 69D observation.

    Extends Go1NavigationEnvV3 with LIDAR for obstacle detection.
    All distance-related features use consistent convention: 1.0 = close, 0.0 = far.
    """

    def __init__(
        self,
        config: config_dict.ConfigDict = default_config(),
        config_overrides: Optional[Dict[str, Union[str, int, list[Any]]]] = None
    ) -> None:
        super().__init__(config=config, config_overrides=config_overrides)
        self.strategy = self._config.strategy
        print("Strategy:", self.strategy)

        # Obstacle info
        self.intensity = self._config.obstacle_config.intensity
        self.max_obstacles = self._config.obstacle_config.max_obstacles
        self.boundary_safety_margin = self._config.obstacle_config.boundary_safety_margin

        # Obstacle shape info
        self.shape_config = self._config.obstacle_config.shape_config
        circle_prob = self.shape_config.circle_prob
        rectangle_prob = self.shape_config.rectangle_prob
        ellipse_prob = self.shape_config.ellipse_prob
        circle_radius = self.shape_config.circle_radius
        rectangle_width = self.shape_config.rectangle_width
        rectangle_length = self.shape_config.rectangle_length
        ellipse_semi_major = self.shape_config.ellipse_semi_major
        ellipse_semi_minor = self.shape_config.ellipse_semi_minor
        self.obstacle_shape_info = jp.array([
            circle_prob, rectangle_prob, ellipse_prob,
            circle_radius, rectangle_width, rectangle_length,
            ellipse_semi_major, ellipse_semi_minor
        ])
        self.obstacle_radius = max(
            circle_radius,
            jp.sqrt((rectangle_width / 2) ** 2 + (rectangle_length / 2) ** 2),
            ellipse_semi_major
        )

        # Lidar info
        self.num_beams = self._config.lidar_config.num_beams
        self.max_range = self._config.lidar_config.max_range

        # Spawn and goal generation info
        self.max_spawn_candidates = self._config.spawn_config.max_spawn_candidates
        self.max_goal_candidates = self._config.goal_config.max_goal_candidates
        self.min_goal_distance = self._config.goal_config.min_goal_distance
        self.max_goal_distance = self._config.goal_config.max_goal_distance

        # Override observation size: 2D base + 64D LIDAR = 66D
        self.obs_size = 2 + self.num_beams
        print(f"Observation size: {self.obs_size}D (2D base + {self.num_beams}D LIDAR)")

        # Planning info
        self.grid_resolution = self._config.planner_config.grid_resolution
        self.max_planning_iterations = self._config.planner_config.max_iterations

    def reset(
        self,
        rng: jax.Array,
        min_goal_distance: float = None,
        max_goal_distance: float = None
    ) -> mjx_env.State:
        """Reset environment with obstacles spawned via Poisson point process."""
        # Generate obstacle positions first
        rng, obstacle_key = jax.random.split(rng)
        obstacle_positions = self._spawn_obstacles(obstacle_key)

        # Generate obstacle shape info and orientations
        num_obstacles = len(obstacle_positions)
        if num_obstacles > 0:
            rng, orientation_key = jax.random.split(rng)
            orientation_keys = jax.random.split(orientation_key, num_obstacles)
            obstacle_orientations = jax.vmap(
                lambda key: jax.random.uniform(key, minval=0.0, maxval=2 * jp.pi)
            )(orientation_keys)

            rng, shape_key = jax.random.split(rng)
            shape_keys = jax.random.split(shape_key, num_obstacles)

            circle_prob = self.shape_config.circle_prob
            rectangle_prob = self.shape_config.rectangle_prob

            def select_shape_type(shape_key):
                random_val = jax.random.uniform(shape_key, minval=0.0, maxval=1.0)
                cumsum_circle = circle_prob
                cumsum_rect = circle_prob + rectangle_prob

                is_circle = random_val < cumsum_circle
                is_rect = (random_val >= cumsum_circle) & (random_val < cumsum_rect)

                return jp.where(is_circle, 0, jp.where(is_rect, 1, 2))

            obstacle_shape_types = jax.vmap(select_shape_type)(shape_keys)

            obstacle_shape_info = jp.tile(
                self.obstacle_shape_info[None, :],
                (num_obstacles, 1)
            )
        else:
            obstacle_orientations = jp.zeros(0)
            obstacle_shape_info = jp.zeros((0, 8))
            obstacle_shape_types = jp.zeros(0, dtype=jp.int32)

        # Update distance constraints if provided
        if min_goal_distance is not None:
            self.min_goal_distance = min_goal_distance
        if max_goal_distance is not None:
            self.max_goal_distance = max_goal_distance

        # Get initial joint positions and velocities
        qpos = self._init_q
        qvel = jp.zeros(self.mjx_model.nv)

        # Randomize robot spawn position (with obstacle avoidance)
        rng, spawn_key = jax.random.split(rng)
        spawn_pos = self._generate_spawn_position(spawn_key, obstacle_positions, self._wall_buffer, min_goal_distance)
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

        # Generate goal position (with obstacle avoidance)
        rng, goal_key = jax.random.split(rng)
        goal_pos = self._generate_goal_position_with_obstacles(
            goal_key, spawn_pos, obstacle_positions, self._wall_buffer
        )

        # Create info dictionary
        info = {
            "rng": rng,
            "spawn_position": spawn_pos,
            "goal_position": goal_pos,
            "obstacle_positions": obstacle_positions,
            "obstacle_orientations": obstacle_orientations,
            "obstacle_shape_info": obstacle_shape_info,
            "obstacle_shape_types": obstacle_shape_types,
            "previous_distance_to_goal": jp.linalg.norm(goal_pos - spawn_pos),
            "episode_start_time": 0,
            "locomotion_obs": {}
        }

        if self.strategy == "privileged_rl":
            obstacle_clearance = self.obstacle_radius + self.boundary_safety_margin + self.robot_radius
            waypoints_world, normalized_waypoints, astar_success = self._compute_waypoints_and_normalized(
                spawn_pos, goal_pos, obstacle_positions, obstacle_clearance
            )
            waypoint_info = {
                "normalized_waypoints": normalized_waypoints,
                "waypoints_world": waypoints_world,
                "astar_success": astar_success,
                "current_waypoint_idx": jp.array(0),
                "previous_distance_to_waypoint": jp.linalg.norm(waypoints_world[0] - spawn_pos) if len(waypoints_world) > 0 else jp.array(0.0),
            }
            info.update(waypoint_info)

        # Reset metrics
        metrics = {}
        for k in self._config.reward_config.scales:
            metrics[f"reward/{k}"] = jp.zeros(())

        # Update observations
        obs = self._get_obs(data, info)

        # Update locomotion observation
        action = jp.zeros(self.mjx_model.nu)
        info["locomotion_obs"] = self._get_locomotion_obs(data, info, action)

        reward, done = jp.zeros(2)
        return mjx_env.State(data, obs, reward, done, metrics, info)

    def step(self, state: mjx_env.State, action: jax.Array) -> mjx_env.State:
        """Execute one timestep with waypoint tracking."""
        if self.strategy == "privileged_rl":
            updated_info = self._update_waypoint_tracking(state.data, state.info)
            updated_state = state.replace(info=updated_info)

            new_state = super().step(updated_state, action)

            final_info = self._update_distance_tracking(new_state.data, new_state.info)
            return new_state.replace(info=final_info)
        elif self.strategy == "pure_rl":
            new_state = super().step(state, action)
            return new_state

    def _get_termination(self, data: mjx.Data, info: Dict[str, Any]) -> jax.Array:
        """Episode terminates on fall, goal reached, wall collision, or obstacle collision."""
        base_termination = super()._get_termination(data, info)

        collision_cost = self._cost_collision(data, info)
        collision = collision_cost > 0.0
        return base_termination | collision

    def _get_obs(self, data: mjx.Data, info: Dict[str, Any]) -> Dict[str, jax.Array]:
        """
        Get observations including LIDAR scan.

        Returns observations with both navigation state (2D) and LIDAR (64D).
        Total observation size: 66D
        """
        # Get base 2D observation from parent
        base_obs = super()._get_obs(data, info)

        robot_pos = self._get_robot_pos(data)
        quat = data.qpos[Q_QUAT_INDICES[0]:Q_QUAT_INDICES[-1] + 1]
        robot_heading = jp.arctan2(
            2.0 * (quat[0] * quat[3] + quat[1] * quat[2]),
            1.0 - 2.0 * (quat[2]**2 + quat[3]**2)
        )

        # Get obstacle info
        obstacle_positions = info['obstacle_positions']
        obstacle_shape_info = info['obstacle_shape_info']
        obstacle_orientations = info['obstacle_orientations']
        obstacle_shape_types = info['obstacle_shape_types']
        rng = info['rng']

        rng, lidar_key = jax.random.split(rng)

        # Simulate LIDAR scan (already normalized: 1.0 = close, 0.0 = far)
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

        # Combine base state (2D) with LIDAR (64D) = 66D total
        combined_state = jp.concatenate([base_obs['state'], lidar_scan])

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

    def _get_reward(
        self,
        data: mjx.Data,
        action: jax.Array,
        info: dict[str, Any],
        metrics: dict[str, Any],
        done: jax.Array,
    ) -> dict[str, jax.Array]:
        """Normalized navigation rewards."""
        base_rewards = super()._get_reward(data, action, info, metrics, done)
        additional_rewards = {
            "boundary": self._cost_boundary(data, info),
        }
        rewards = base_rewards | additional_rewards
        if self.strategy == "privileged_rl":
            offline_rewards = {
                "waypoint_progress": self._reward_waypoint_progress(data, info)
            }
            rewards = rewards | offline_rewards
        return rewards

    def _cost_collision(self, data: mjx.Data, info: dict[str, Any]) -> float:
        """Returns 1.0 if collision with obstacle or wall, 0.0 otherwise."""
        collision_cost = super()._cost_collision(data, info)

        obstacle_positions = info['obstacle_positions']

        if obstacle_positions is None or obstacle_positions.shape[0] == 0:
            return collision_cost

        robot_pos = self._get_robot_pos(data)

        distances = jp.linalg.norm(obstacle_positions - robot_pos[None, :], axis=1)
        min_distance = jp.min(distances)

        obstacle_collision_cost = (min_distance < (self.obstacle_radius + self.robot_radius)).astype(jp.float32)

        return jp.maximum(collision_cost, obstacle_collision_cost)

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

    def _update_waypoint_tracking(self, data: mjx.Data, info: dict[str, Any]) -> dict[str, Any]:
        """Update current waypoint index if robot has reached it."""
        waypoints = info['waypoints_world']
        current_idx = info['current_waypoint_idx']

        valid_waypoints = jp.all(waypoints >= -999, axis=1)
        num_valid = jp.sum(valid_waypoints)

        no_waypoints = num_valid == 0
        at_last_waypoint = current_idx >= num_valid - 1
        should_return_unchanged = no_waypoints | at_last_waypoint

        def update_waypoint_tracking():
            robot_pos = self._get_robot_pos(data)
            current_waypoint = waypoints[current_idx]

            distance_to_waypoint = jp.linalg.norm(robot_pos - current_waypoint)
            waypoint_reached = distance_to_waypoint < 1.0

            new_idx = jp.where(waypoint_reached, current_idx + 1, current_idx)

            new_idx = jp.clip(new_idx, 0, num_valid - 1)

            updated_info = info.copy()
            updated_info['current_waypoint_idx'] = new_idx
            return updated_info

        def return_unchanged():
            return info

        return jax.lax.cond(should_return_unchanged, return_unchanged, update_waypoint_tracking)

    def _update_distance_tracking(self, data: mjx.Data, info: dict[str, Any]) -> dict[str, Any]:
        """Update previous_distance_to_waypoint for next step."""
        waypoints = info['waypoints_world']
        current_idx = info['current_waypoint_idx']

        valid_waypoints = jp.all(waypoints >= -999, axis=1)
        num_valid = jp.sum(valid_waypoints)

        no_waypoints = num_valid == 0
        at_last_waypoint = current_idx >= num_valid - 1
        should_return_unchanged = no_waypoints | at_last_waypoint

        def update_distance():
            robot_pos = self._get_robot_pos(data)
            current_waypoint = waypoints[current_idx]
            current_distance = jp.linalg.norm(robot_pos - current_waypoint)

            updated_info = info.copy()
            updated_info['previous_distance_to_waypoint'] = current_distance
            return updated_info

        def return_unchanged():
            return info

        return jax.lax.cond(should_return_unchanged, return_unchanged, update_distance)

    def _compute_simple_path_jax(
        self,
        start_pos: jax.Array,
        goal_pos: jax.Array,
        obstacle_positions: jax.Array,
        obstacle_clearance: float
    ) -> Tuple[jax.Array, bool]:
        """Compute path from start to goal using A*."""
        planner = AStarPlanner(
            room_xdim=self.room_xdim,
            room_ydim=self.room_ydim,
            grid_resolution=self.grid_resolution,
            obstacle_clearance=obstacle_clearance
        )

        raw_waypoints, success = planner.plan(
            start=start_pos,
            goal=goal_pos,
            obstacle_positions=obstacle_positions,
            max_iterations=self.max_planning_iterations,
        )

        def smooth_successful_path():
            smoothed = smooth_path_line_of_sight(
                waypoints=raw_waypoints,
                obstacle_positions=obstacle_positions,
                obstacle_clearance=obstacle_clearance,
                max_smoothed_length=raw_waypoints.shape[0]
            )
            return smoothed

        def return_raw_path():
            return raw_waypoints

        waypoints = jax.lax.cond(success, smooth_successful_path, return_raw_path)

        fallback_path = jp.full_like(waypoints, -1000.0)
        fallback_path = fallback_path.at[0].set(jp.array([start_pos[0], start_pos[1]]))
        fallback_path = fallback_path.at[1].set(jp.array([goal_pos[0], goal_pos[1]]))

        return jp.where(success, waypoints, fallback_path), success

    def _compute_waypoints_and_normalized(
        self,
        spawn_pos: jax.Array,
        goal_pos: jax.Array,
        obstacle_positions: jax.Array,
        obstacle_clearance: float
    ) -> Tuple[jax.Array, jax.Array, bool]:
        """Compute waypoints and return normalized version."""
        waypoints_world, astar_success = self._compute_simple_path_jax(
            spawn_pos, goal_pos, obstacle_positions, obstacle_clearance
        )

        if waypoints_world.shape[0] > 0:
            normalized_waypoints = jp.zeros_like(waypoints_world)
            # Use reference_distance for normalization
            normalized_waypoints = normalized_waypoints.at[:, 0].set(
                waypoints_world[:, 0] / self.reference_distance
            )
            normalized_waypoints = normalized_waypoints.at[:, 1].set(
                waypoints_world[:, 1] / self.reference_distance
            )
            normalized_waypoints_flat = normalized_waypoints.flatten()
        else:
            normalized_waypoints_flat = jp.zeros((0,))

        return waypoints_world, normalized_waypoints_flat, astar_success

    ### OBSTACLE SPAWNING HELPER FUNCTIONS ###

    def _spawn_obstacles(self, rng: jax.Array) -> jax.Array:
        """Spawn obstacles using Poisson point process."""
        area = self.room_xdim * self.room_ydim
        lambda_param = area * self.intensity

        rng, poisson_key = jax.random.split(rng)
        num_obstacles = jax.random.poisson(poisson_key, lambda_param, shape=())

        num_obstacles = jp.clip(num_obstacles, 0, self.max_obstacles)

        rng, pos_key = jax.random.split(rng)
        all_positions = jax.random.uniform(
            pos_key,
            shape=(self.max_obstacles, 2),
            minval=jp.array([-self.room_xdim/2, -self.room_ydim/2]),
            maxval=jp.array([self.room_xdim/2, self.room_ydim/2])
        )

        indices = jp.arange(self.max_obstacles)
        mask = indices < num_obstacles

        obstacle_positions = jp.where(
            mask[:, None],
            all_positions,
            jp.full((self.max_obstacles, 2), -1000.0)
        )

        return obstacle_positions

    def _generate_spawn_position(
        self,
        rng: jax.Array,
        obstacle_positions: jax.Array,
        buffer: float,
        min_goal_distance: float,
    ) -> jax.Array:
        """Generate spawn position avoiding obstacles."""
        N = self.max_spawn_candidates
        clearance = self.obstacle_radius + self.boundary_safety_margin + self.robot_radius

        keys = jax.random.split(rng, N)
        candidates = jax.vmap(lambda k: self._generate_random_position(k, buffer))(keys)

        deltas_obs = candidates[:, None, :] - obstacle_positions[None, :, :]
        min_dist_to_obs = jp.min(jp.linalg.norm(deltas_obs, axis=-1), axis=1)

        valid = min_dist_to_obs >= clearance

        best_idx = jp.argmax(valid)
        return candidates[best_idx]

    def _generate_goal_position_with_obstacles(
        self,
        rng: jax.Array,
        spawn_pos: jax.Array,
        obstacle_positions: jax.Array,
        buffer: float
    ) -> jax.Array:
        """Generate goal position avoiding obstacles."""
        N = self.max_goal_candidates
        clearance = self.obstacle_radius + self.boundary_safety_margin + self.robot_radius

        keys = jax.random.split(rng, N)
        candidates = jax.vmap(lambda k: self._generate_random_position(k, buffer))(keys)

        deltas_obs = candidates[:, None, :] - obstacle_positions[None, :, :]
        min_dist_to_obs = jp.min(jp.linalg.norm(deltas_obs, axis=-1), axis=1)

        dist_to_spawn = jp.linalg.norm(candidates - spawn_pos, axis=1)

        safe_from_obstacles = min_dist_to_obs >= clearance
        far_enough = dist_to_spawn >= self.min_goal_distance
        valid = jp.logical_and(safe_from_obstacles, far_enough)

        first_index = jp.argmax(valid)
        return candidates[first_index]
