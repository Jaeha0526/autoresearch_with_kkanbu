"""
Pure Pursuit Expert Controller for Go1 Navigation (VMAP-COMPATIBLE VERSION).

This expert uses privileged information (perfect state) to compute
optimal velocity commands for reaching a goal on flat terrain.

Privileged information:
- Perfect robot position
- Perfect robot velocity
- Perfect robot heading
- Perfect goal position

Student only sees noisy observations, so imitation learning is needed
to learn the mapping from noisy obs -> expert-like actions.

VMAP CHANGES:
- Converted from class to pure function for JAX vmap compatibility
- All parameters passed as function arguments (no state)
- Fully JIT-compilable and vmappable
"""

import jax
import jax.numpy as jnp
from typing import Union


def pure_pursuit_action(
    robot_pos: jnp.ndarray,      # [x, y] - perfect localization
    robot_vel: jnp.ndarray,      # [vx, vy] - perfect velocity
    robot_heading: float,         # yaw - perfect orientation
    goal_pos: jnp.ndarray,        # [gx, gy] - known goal
    max_speed: float = 1.0,
    max_yaw_rate: float = 1.0,
    goal_threshold: float = 0.5,
    slowdown_distance: float = None,
    stop_when_misaligned: bool = False,
    min_alignment_factor: float = 0.3,
) -> jnp.ndarray:
    """
    Compute optimal velocity command given privileged state.

    Pure function version - no class state, fully vmappable.

    Args:
        robot_pos: Robot position [x, y] in world frame
        robot_vel: Robot velocity [vx, vy] in world frame
        robot_heading: Robot yaw angle (radians)
        goal_pos: Goal position [gx, gy] in world frame
        max_speed: Maximum linear velocity (m/s)
        max_yaw_rate: Maximum angular velocity (rad/s)
        goal_threshold: Distance threshold for goal success check (m)
        slowdown_distance: Distance at which to start slowing down (m).
                         If None, defaults to goal_threshold for backward compatibility.
                         Recommend 2.0-3.0m for long episodes to improve stability.
        stop_when_misaligned: If True, stop moving forward when facing away from target
                             (alignment < 0, yaw_error > 90°). Useful for obstacle-dense
                             environments to prevent rotating-in-place collisions.
        min_alignment_factor: Minimum alignment factor for forward speed (default 0.3).
                             0.3 = at least 30% speed even when misaligned (original).
                             0.0 = allow stopping to rotate in place when misaligned.

    Returns:
        action: Velocity command [vx_local, vy_local, vyaw] in robot frame
    """
    # Handle default slowdown_distance
    effective_slowdown = slowdown_distance if slowdown_distance is not None else goal_threshold

    # Vector from robot to goal (world frame)
    to_goal = goal_pos - robot_pos
    distance = jnp.linalg.norm(to_goal)

    # Calculate desired heading to goal
    desired_heading = jnp.arctan2(to_goal[1], to_goal[0])
    yaw_error = desired_heading - robot_heading

    # Wrap angle to [-pi, pi]
    yaw_error = jnp.arctan2(jnp.sin(yaw_error), jnp.cos(yaw_error))

    # Yaw rate: turn toward goal
    # NOTE: Using gain=1.0 to match data collection (vectorized_pure_pursuit.py)
    # Previously was 2.0 which caused more aggressive turning than training data
    vyaw = jnp.clip(yaw_error * 1.0, -max_yaw_rate, max_yaw_rate)

    # Forward speed: max when aligned, reduced when turning
    # alignment = 1.0 when facing goal, 0.0 when perpendicular, -1.0 when opposite
    alignment = jnp.cos(yaw_error)

    # Desired forward speed based on distance
    # Use slowdown_distance for speed ramping (separate from goal_threshold)
    # This allows earlier deceleration for stability in long episodes
    desired_speed = jnp.minimum(distance / effective_slowdown, 1.0) * max_speed

    # Scale speed by alignment: slower when not facing goal
    # Use jnp.where for JAX compatibility (no Python if/else)
    ALIGNMENT_THRESHOLD = -min_alignment_factor  # Allow movement when within threshold

    # Conditional logic using jnp.where
    vx_misaligned = jnp.where(
        alignment > ALIGNMENT_THRESHOLD,
        desired_speed * jnp.maximum(alignment, min_alignment_factor),  # Move forward
        0.0  # Stop when facing too far off
    )
    vx_normal = desired_speed * jnp.maximum(alignment, min_alignment_factor)

    vx = jnp.where(stop_when_misaligned, vx_misaligned, vx_normal)

    # NO lateral motion (car-like control)
    vy = 0.0

    return jnp.array([vx, vy, vyaw])
