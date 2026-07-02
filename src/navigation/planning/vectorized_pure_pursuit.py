"""
Vectorized Pure Pursuit Expert for JAX vmap.

This is a JAX-compatible version of the pure pursuit controller
that can be vmapped over batches of scenarios.
"""

import jax
import jax.numpy as jnp
from typing import Tuple


class VectorizedPurePursuit:
    """
    Pure pursuit controller that works with JAX vmap.

    Key differences from standard Pure Pursuit:
    - No mutable state (functional API)
    - All operations use JAX arrays
    - Can be vmapped over batches
    """

    def __init__(
        self,
        max_speed: float = 1.0,
        max_yaw_rate: float = 1.0,
        lookahead_distance: float = 2.0,
        goal_threshold: float = 0.5,
        min_alignment_factor: float = 0.3,
    ):
        self.max_speed = max_speed
        self.max_yaw_rate = max_yaw_rate
        self.lookahead_distance = lookahead_distance
        self.goal_threshold = goal_threshold
        self.min_alignment_factor = min_alignment_factor

    def compute_action(
        self,
        robot_pos: jnp.ndarray,
        robot_heading: float,
        goal_pos: jnp.ndarray,
        waypoints: jnp.ndarray,
        path_progress: float,
    ) -> Tuple[jnp.ndarray, float]:
        """
        Compute velocity command using pure pursuit.

        Args:
            robot_pos: Current position [x, y]
            robot_heading: Current heading (yaw) in radians
            goal_pos: Goal position [x, y]
            waypoints: Path waypoints (max_waypoints, 2), padded with goal
            path_progress: Current progress along path (arclength)

        Returns:
            action: Velocity command [vx, vy, vyaw]
            new_progress: Updated path progress
        """
        # Update path progress based on distance to waypoints
        distances_to_waypoints = jnp.linalg.norm(waypoints - robot_pos, axis=1)
        closest_idx = jnp.argmin(distances_to_waypoints)

        # Get lookahead point
        lookahead_point = self._get_lookahead_point(
            robot_pos, goal_pos, waypoints, closest_idx
        )

        # Compute velocity command
        action = self._compute_velocity_command(
            robot_pos, robot_heading, lookahead_point, goal_pos
        )

        # Update progress (arclength to closest waypoint)
        new_progress = jnp.float32(closest_idx)

        return action, new_progress

    def _get_lookahead_point(
        self,
        robot_pos: jnp.ndarray,
        goal_pos: jnp.ndarray,
        waypoints: jnp.ndarray,
        closest_idx: int,
    ) -> jnp.ndarray:
        """
        Get lookahead point along path.

        Args:
            robot_pos: Current position [x, y]
            goal_pos: Goal position [x, y]
            waypoints: Path waypoints (max_waypoints, 2)
            closest_idx: Index of closest waypoint

        Returns:
            lookahead_point: Target point [x, y]
        """
        # Distance to goal
        goal_dist = jnp.linalg.norm(goal_pos - robot_pos)

        # If close to goal, target goal directly
        near_goal = goal_dist < self.lookahead_distance

        # Otherwise, look ahead along path
        max_waypoints = waypoints.shape[0]
        lookahead_idx = jnp.minimum(
            closest_idx + 3,  # Look 3 waypoints ahead
            max_waypoints - 1
        )

        path_lookahead = waypoints[lookahead_idx]

        # Choose between path lookahead and goal
        lookahead_point = jnp.where(
            near_goal,
            goal_pos,
            path_lookahead
        )

        return lookahead_point

    def _compute_velocity_command(
        self,
        robot_pos: jnp.ndarray,
        robot_heading: float,
        target_pos: jnp.ndarray,
        goal_pos: jnp.ndarray,
    ) -> jnp.ndarray:
        """
        Compute velocity command to track target point.

        Args:
            robot_pos: Current position [x, y]
            robot_heading: Current heading (yaw) in radians
            target_pos: Target point to track [x, y]
            goal_pos: Final goal position [x, y]

        Returns:
            action: Velocity command [vx, vy, vyaw]
        """
        # Vector to target in global frame
        to_target = target_pos - robot_pos
        distance = jnp.linalg.norm(to_target)

        # Desired heading (angle to target)
        desired_heading = jnp.arctan2(to_target[1], to_target[0])

        # Heading error (wrapped to [-pi, pi])
        heading_error = desired_heading - robot_heading
        heading_error = jnp.arctan2(jnp.sin(heading_error), jnp.cos(heading_error))

        # Angular velocity (proportional control)
        # Reduced gain from 2.0 → 1.0 for smoother turning
        vyaw = jnp.clip(
            1.0 * heading_error,  # Proportional gain (reduced for smoothness)
            -self.max_yaw_rate,
            self.max_yaw_rate
        )

        # Forward velocity (slow down when turning or near goal)
        goal_dist = jnp.linalg.norm(goal_pos - robot_pos)

        # Slow down when misaligned
        alignment_factor = jnp.cos(heading_error)
        alignment_factor = jnp.maximum(alignment_factor, self.min_alignment_factor)

        # Slow down near goal
        slowdown_distance = 2.0
        goal_factor = jnp.minimum(goal_dist / slowdown_distance, 1.0)

        vx = self.max_speed * alignment_factor * goal_factor

        # No lateral velocity for differential drive
        vy = 0.0

        # Stop if at goal
        at_goal = goal_dist < self.goal_threshold
        vx = jnp.where(at_goal, 0.0, vx)
        vyaw = jnp.where(at_goal, 0.0, vyaw)

        return jnp.array([vx, vy, vyaw])


def create_batch_pure_pursuit(batch_size: int, **kwargs):
    """
    Create a vectorized pure pursuit controller for a batch.

    Args:
        batch_size: Number of episodes in batch
        **kwargs: Arguments to VectorizedPurePursuit

    Returns:
        compute_action_batch: Vmapped function for batch
    """
    controller = VectorizedPurePursuit(**kwargs)

    # Vmap over batch dimension
    compute_action_batch = jax.vmap(
        controller.compute_action,
        in_axes=(0, 0, 0, 0, 0)  # Vmap all inputs
    )

    return compute_action_batch
