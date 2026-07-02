"""
Pure Pursuit Expert Controller for Go1 Navigation.

This expert uses privileged information (perfect state) to compute
optimal velocity commands for reaching a goal on flat terrain.

Privileged information:
- Perfect robot position
- Perfect robot velocity
- Perfect robot heading
- Perfect goal position

Student only sees noisy observations, so imitation learning is needed
to learn the mapping from noisy obs -> expert-like actions.
"""

import jax
import jax.numpy as jnp
from typing import Union


class PurePursuitExpert:
    """
    Pure Pursuit controller with privileged state information.

    Generates optimal velocity commands [vx, vy, vyaw] to reach a goal.
    Uses proportional navigation with speed control.
    """

    def __init__(
        self,
        max_speed: float = 1.0,
        max_yaw_rate: float = 1.0,
        goal_threshold: float = 0.5,
        slowdown_distance: float = None,
        stop_when_misaligned: bool = False
    ):
        """
        Initialize Pure Pursuit expert.

        Args:
            max_speed: Maximum linear velocity (m/s)
            max_yaw_rate: Maximum angular velocity (rad/s)
            goal_threshold: Distance threshold for goal success check (m)
            slowdown_distance: Distance at which to start slowing down (m).
                             If None, defaults to goal_threshold for backward compatibility.
                             Recommend 2.0-3.0m for long episodes to improve stability.
            stop_when_misaligned: If True, stop moving forward when facing away from target
                                 (alignment < 0, yaw_error > 90°). Useful for obstacle-dense
                                 environments to prevent rotating-in-place collisions.
        """
        self.max_speed = max_speed
        self.max_yaw_rate = max_yaw_rate
        self.goal_threshold = goal_threshold
        self.slowdown_distance = slowdown_distance if slowdown_distance is not None else goal_threshold
        self.stop_when_misaligned = stop_when_misaligned

    def compute_action(
        self,
        robot_pos: jnp.ndarray,      # [x, y] - perfect localization
        robot_vel: jnp.ndarray,      # [vx, vy] - perfect velocity
        robot_heading: float,         # yaw - perfect orientation
        goal_pos: jnp.ndarray        # [gx, gy] - known goal
    ) -> jnp.ndarray:
        """
        Compute optimal velocity command given privileged state.

        Args:
            robot_pos: Robot position [x, y] in world frame
            robot_vel: Robot velocity [vx, vy] in world frame
            robot_heading: Robot yaw angle (radians)
            goal_pos: Goal position [gx, gy] in world frame

        Returns:
            action: Velocity command [vx_local, vy_local, vyaw] in robot frame
        """
        # Vector from robot to goal (world frame)
        to_goal = goal_pos - robot_pos
        distance = jnp.linalg.norm(to_goal)

        # Calculate desired heading to goal
        desired_heading = jnp.arctan2(to_goal[1], to_goal[0])
        yaw_error = desired_heading - robot_heading

        # Wrap angle to [-pi, pi]
        yaw_error = jnp.arctan2(jnp.sin(yaw_error), jnp.cos(yaw_error))

        # Yaw rate: turn toward goal
        vyaw = jnp.clip(yaw_error * 2.0, -self.max_yaw_rate, self.max_yaw_rate)

        # Forward speed: max when aligned, reduced when turning
        # alignment = 1.0 when facing goal, 0.0 when perpendicular, -1.0 when opposite
        alignment = jnp.cos(yaw_error)

        # Desired forward speed based on distance
        # Use slowdown_distance for speed ramping (separate from goal_threshold)
        # This allows earlier deceleration for stability in long episodes
        desired_speed = jnp.minimum(distance / self.slowdown_distance, 1.0) * self.max_speed

        # Scale speed by alignment: slower when not facing goal
        if self.stop_when_misaligned:
            # Stop only when very misaligned (alignment < -0.3 means yaw_error > ~108°)
            # This allows some forward motion while rotating, preventing getting stuck
            ALIGNMENT_THRESHOLD = -0.3  # Allow movement when within ~108° of target
            vx = jnp.where(
                alignment > ALIGNMENT_THRESHOLD,
                desired_speed * jnp.maximum(alignment, 0.3),  # Move forward
                0.0  # Stop only when facing way off (> 108° from target)
            )
        else:
            # Original behavior: keep minimum 30% speed even when turning
            vx = desired_speed * jnp.maximum(alignment, 0.3)

        # NO lateral motion (car-like control)
        vy = 0.0

        return jnp.array([vx, vy, vyaw])

    def __call__(self, *args, **kwargs) -> jnp.ndarray:
        """Allow calling expert as a function."""
        return self.compute_action(*args, **kwargs)
