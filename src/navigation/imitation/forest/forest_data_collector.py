"""
Forest Expert Data Collector for Privileged Imitation Learning.

Extends ExpertDataCollector to support forest navigation with:
- Obstacle positions (privileged information for A* expert)
- 70D student observations (6D base + 64D LIDAR)
- Forest Navigation Expert (A* + Pure Pursuit)
"""

import jax
import jax.numpy as jnp
from typing import Dict
from ..open.data_collector import ExpertDataCollector


class ForestDataCollector(ExpertDataCollector):
    """
    Data collector for forest navigation with obstacle avoidance.

    Key differences from base collector:
    - Expert uses obstacle positions (privileged)
    - Student uses LIDAR observations (70D)
    - Longer episodes (up to 10,000 steps)
    """

    def _extract_privileged_state(self, state) -> Dict[str, jnp.ndarray]:
        """
        Extract privileged information for forest navigation expert.

        Extends base implementation to include obstacle positions
        needed by A* path planner.

        Privileged information:
        - Perfect robot position
        - Perfect robot velocity
        - Perfect robot heading
        - Perfect goal position
        - Perfect obstacle positions (for A* planning)

        Args:
            state: Environment state from Go1NavigationForestEnv

        Returns:
            privileged_state: Dict with all privileged information
        """
        data = state.data  # MJX simulation data (perfect state)
        info = state.info

        # Extract yaw from quaternion
        # qpos[3:7] = [qw, qx, qy, qz] (orientation quaternion)
        quat = data.qpos[3:7]
        robot_heading = jnp.arctan2(
            2.0 * (quat[0] * quat[3] + quat[1] * quat[2]),
            1.0 - 2.0 * (quat[2]**2 + quat[3]**2)
        )

        return {
            'robot_pos': data.qpos[:2],           # Perfect [x, y]
            'robot_vel': data.qvel[:2],           # Perfect [vx, vy]
            'robot_heading': robot_heading,        # Proper yaw from quaternion
            'goal_pos': info['goal_position'],     # Known goal location
            'obstacle_positions': info['obstacle_positions'],  # For A* planner (privileged!)
        }


def create_forest_data_collector(env, forest_expert):
    """
    Factory function to create forest data collector.

    Args:
        env: HierarchicalNavigationWrapper wrapping Go1NavigationForestEnv
        forest_expert: ForestNavigationExpert (A* + Pure Pursuit)

    Returns:
        collector: ForestDataCollector instance

    Example:
        >>> from navigation.planning.forest_navigation_expert import ForestNavigationExpert
        >>> from navigation.envs import HierarchicalNavigationWrapper
        >>>
        >>> # Create environment
        >>> base_env = Go1NavigationForestEnv()
        >>> env = HierarchicalNavigationWrapper(base_env, ...)
        >>>
        >>> # Create expert
        >>> expert = ForestNavigationExpert(
        >>>     room_xdim=30.0,
        >>>     room_ydim=60.0,
        >>>     max_speed=1.0,
        >>>     max_yaw_rate=1.0,
        >>>     lookahead_distance=1.0,
        >>>     replan_distance=2.0,
        >>> )
        >>>
        >>> # Create collector
        >>> collector = create_forest_data_collector(env, expert)
        >>>
        >>> # Collect demonstrations
        >>> dataset = collector.collect_dataset(
        >>>     num_episodes=3000,
        >>>     rng=jax.random.PRNGKey(42),
        >>>     save_path="data/forest_demos.hdf5",
        >>>     max_steps_per_episode=10000
        >>> )
    """
    return ForestDataCollector(env, forest_expert)
