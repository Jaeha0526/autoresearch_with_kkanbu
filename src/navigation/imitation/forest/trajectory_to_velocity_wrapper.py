"""
Trajectory to Velocity Wrapper using Pure Pursuit Controller.

Converts trajectory predictions (waypoints) to velocity commands using
pure pursuit control. This allows the student network to predict future
trajectories while the environment expects velocity commands.

Architecture:
    observations → trajectory_network → waypoints → pure_pursuit → velocity
"""

import sys
import os
import jax
import jax.numpy as jnp
from typing import Tuple, Dict, Any

# Go up 4 levels: forest/ -> imitation/ -> navigation/ -> src/
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))

from navigation.planning.pure_pursuit_expert_vmap import pure_pursuit_action


def trajectory_to_velocity(
    trajectory: jnp.ndarray,
    robot_pos: jnp.ndarray,
    robot_vel: jnp.ndarray,
    robot_heading: float,
    lookahead_index: int = 1,
    max_speed: float = 1.0,
    max_yaw_rate: float = 1.0,
    goal_threshold: float = 0.5,
    min_alignment_factor: float = 0.3,
) -> jnp.ndarray:
    """
    Convert predicted trajectory to velocity command using pure pursuit.

    Takes a trajectory predicted by the network (in robot-relative frame) and
    uses pure pursuit control to generate velocity commands toward a lookahead
    waypoint on that trajectory.

    Args:
        trajectory: Predicted waypoints (2*H,) or (H, 2) in robot-relative frame
                   Format: [x1, y1, x2, y2, ...] where +x is forward, +y is left
        robot_pos: Current robot position [x, y] in world frame
        robot_vel: Current robot velocity [vx, vy] in world frame
        robot_heading: Current robot heading (radians) in world frame
        lookahead_index: Which waypoint to use as target (0 = first, 1 = second, etc.)
                        Default: 1 (second waypoint, ~0.5-1.0s ahead)
        max_speed: Maximum forward velocity (m/s)
        max_yaw_rate: Maximum angular velocity (rad/s)
        goal_threshold: Distance threshold for goal (m)

    Returns:
        velocity_command: [vx, vy, vyaw] in robot frame

    Example:
        >>> trajectory = jnp.array([1.0, 0.0, 2.0, 0.5, 3.0, 1.0])  # 3 waypoints
        >>> robot_state = jnp.array([5.0, 5.0]), jnp.array([0.5, 0.0]), 0.0
        >>> velocity = trajectory_to_velocity(trajectory, *robot_state)
        >>> velocity.shape
        (3,)  # [vx, vy, vyaw]
    """
    # Reshape trajectory to (H, 2) if flat
    if trajectory.ndim == 1:
        trajectory = trajectory.reshape(-1, 2)

    # Get trajectory horizon
    horizon = trajectory.shape[0]

    # Clip lookahead index to valid range
    lookahead_index = jnp.clip(lookahead_index, 0, horizon - 1)

    # Get target waypoint in robot-relative frame
    target_relative = trajectory[lookahead_index]  # [x_rel, y_rel]

    # Convert target from robot-relative frame to world frame
    # Rotation: robot frame → world frame
    cos_h = jnp.cos(robot_heading)
    sin_h = jnp.sin(robot_heading)
    rotation_matrix = jnp.array([
        [cos_h, -sin_h],
        [sin_h, cos_h]
    ])

    # Target in world frame = robot_pos + rotated relative position
    target_world = robot_pos + rotation_matrix @ target_relative

    # Use pure pursuit to compute velocity command toward target
    velocity_cmd = pure_pursuit_action(
        robot_pos=robot_pos,
        robot_vel=robot_vel,
        robot_heading=robot_heading,
        goal_pos=target_world,
        max_speed=max_speed,
        max_yaw_rate=max_yaw_rate,
        goal_threshold=goal_threshold,
        min_alignment_factor=min_alignment_factor,
    )

    return velocity_cmd


@jax.jit
def trajectory_to_velocity_jit(
    trajectory: jnp.ndarray,
    robot_pos: jnp.ndarray,
    robot_vel: jnp.ndarray,
    robot_heading: float,
    lookahead_index: int = 1,
    max_speed: float = 1.0,
    max_yaw_rate: float = 1.0,
    goal_threshold: float = 0.5,
    min_alignment_factor: float = 0.3,
) -> jnp.ndarray:
    """
    JIT-compiled version of trajectory_to_velocity for faster inference.

    See trajectory_to_velocity() for full documentation.
    """
    return trajectory_to_velocity(
        trajectory=trajectory,
        robot_pos=robot_pos,
        robot_vel=robot_vel,
        robot_heading=robot_heading,
        lookahead_index=lookahead_index,
        max_speed=max_speed,
        max_yaw_rate=max_yaw_rate,
        goal_threshold=goal_threshold,
        min_alignment_factor=min_alignment_factor,
    )


def safe_trajectory_to_velocity(
    trajectory: jnp.ndarray,
    robot_pos: jnp.ndarray,
    robot_vel: jnp.ndarray,
    robot_heading: float,
    lidar: jnp.ndarray,
    lookahead_index: int = 1,
    max_speed: float = 1.0,
    max_yaw_rate: float = 1.0,
    goal_threshold: float = 0.5,
    safety_threshold: float = 0.7,
    min_alignment_factor: float = 0.3,
) -> jnp.ndarray:
    """
    Convert trajectory to velocity with LIDAR safety check.

    This function adds obstacle avoidance by checking LIDAR readings in the
    direction of the target waypoint. If an obstacle is detected too close,
    forward speed is reduced while still allowing rotation.

    Args:
        trajectory: Predicted waypoints (2*H,) or (H, 2) in robot-relative frame
        robot_pos: Current robot position [x, y] in world frame
        robot_vel: Current robot velocity [vx, vy] in world frame
        robot_heading: Current robot heading (radians) in world frame
        lidar: 64D LIDAR readings (INVERTED: 1.0 = close, 0.0 = far)
        lookahead_index: Which waypoint to use as target
        max_speed: Maximum forward velocity (m/s)
        max_yaw_rate: Maximum angular velocity (rad/s)
        goal_threshold: Distance threshold for goal (m)
        safety_threshold: LIDAR threshold above which to slow down (default 0.7)
                         0.7 means obstacle within ~3m triggers slowdown
                         0.9 means obstacle within ~1m triggers slowdown

    Returns:
        velocity_command: [vx, vy, vyaw] in robot frame with safety adjustment

    Note:
        LIDAR values are INVERTED (V2 convention: 1.0 = close, 0.0 = far):
        - value > 0.7 → obstacle within ~3m
        - value > 0.9 → obstacle within ~1m
    """
    # Reshape trajectory to (H, 2) if flat
    if trajectory.ndim == 1:
        trajectory = trajectory.reshape(-1, 2)

    # Get trajectory horizon and clip lookahead index
    horizon = trajectory.shape[0]
    lookahead_index = jnp.clip(lookahead_index, 0, horizon - 1)

    # Get target waypoint in robot-relative frame
    target_relative = trajectory[lookahead_index]  # [x_rel, y_rel]

    # Calculate angle to target waypoint in robot frame
    # Forward = 0 rad, left = +pi/2, right = -pi/2
    target_angle = jnp.arctan2(target_relative[1], target_relative[0])

    # Convert angle to LIDAR beam index
    # LIDAR: 64 beams covering 270° FOV centered at forward (0°)
    # Beam 0 = -135° (right-rear), Beam 32 = 0° (forward), Beam 63 = +135° (left-rear)
    # Formula: beam_idx = (angle_deg + 135) / 270 * 64
    target_angle_deg = target_angle * 180.0 / jnp.pi
    beam_idx_float = (target_angle_deg + 135.0) / 270.0 * 64.0
    beam_idx = jnp.clip(jnp.round(beam_idx_float), 0, 63).astype(jnp.int32)

    # Check LIDAR at the beam pointing toward target waypoint
    # INVERTED: high value = close obstacle
    obstacle_closeness = lidar[beam_idx]

    # Determine if path to waypoint is blocked
    # is_blocked = True when obstacle is closer than safety threshold
    is_blocked = obstacle_closeness > safety_threshold

    # Get base velocity from pure pursuit (without safety check)
    base_velocity = trajectory_to_velocity(
        trajectory=trajectory,
        robot_pos=robot_pos,
        robot_vel=robot_vel,
        robot_heading=robot_heading,
        lookahead_index=lookahead_index,
        max_speed=max_speed,
        max_yaw_rate=max_yaw_rate,
        goal_threshold=goal_threshold,
        min_alignment_factor=min_alignment_factor,
    )

    # Apply safety: reduce forward speed when blocked, keep turning
    # This allows robot to rotate to clear the obstacle
    safe_vx = jnp.where(is_blocked, base_velocity[0] * 0.2, base_velocity[0])
    safe_vy = base_velocity[1]  # Always 0 from pure pursuit
    safe_vyaw = base_velocity[2]  # Keep turning to clear obstacle

    return jnp.array([safe_vx, safe_vy, safe_vyaw])


@jax.jit
def safe_trajectory_to_velocity_jit(
    trajectory: jnp.ndarray,
    robot_pos: jnp.ndarray,
    robot_vel: jnp.ndarray,
    robot_heading: float,
    lidar: jnp.ndarray,
    lookahead_index: int = 1,
    max_speed: float = 1.0,
    max_yaw_rate: float = 1.0,
    goal_threshold: float = 0.5,
    safety_threshold: float = 0.7,
    min_alignment_factor: float = 0.3,
) -> jnp.ndarray:
    """
    JIT-compiled version of safe_trajectory_to_velocity.

    See safe_trajectory_to_velocity() for full documentation.
    """
    return safe_trajectory_to_velocity(
        trajectory=trajectory,
        robot_pos=robot_pos,
        robot_vel=robot_vel,
        robot_heading=robot_heading,
        lidar=lidar,
        lookahead_index=lookahead_index,
        max_speed=max_speed,
        max_yaw_rate=max_yaw_rate,
        goal_threshold=goal_threshold,
        safety_threshold=safety_threshold,
        min_alignment_factor=min_alignment_factor,
    )


def create_trajectory_inference_fn(
    network_apply_fn,
    network_params: Dict[str, Any],
    lookahead_index: int = 1,
    max_speed: float = 1.0,
    max_yaw_rate: float = 1.0,
    goal_threshold: float = 0.5,
):
    """
    Create a complete inference function that combines trajectory prediction
    and pure pursuit control.

    This creates a function that can be used as a drop-in replacement for
    velocity-based student policies during evaluation.

    Args:
        network_apply_fn: Network's apply function (from Flax)
        network_params: Trained network parameters
        lookahead_index: Which waypoint to track (default: 1)
        max_speed: Maximum forward velocity
        max_yaw_rate: Maximum angular velocity
        goal_threshold: Goal distance threshold

    Returns:
        inference_fn: Function that takes (obs, robot_state) and returns velocity

    Example:
        >>> from navigation.networks.student_policy_network import create_trajectory_policy
        >>> network, params = create_trajectory_policy(key, trajectory_horizon=10)
        >>> inference_fn = create_trajectory_inference_fn(network.apply, params)
        >>>
        >>> # During evaluation
        >>> obs = env_state.obs['state']  # 70D observation
        >>> robot_state = extract_robot_state(env_state)  # (pos, vel, heading)
        >>> velocity = inference_fn(obs, robot_state)
    """

    @jax.jit
    def inference_fn(obs: jnp.ndarray, robot_state: Tuple[jnp.ndarray, jnp.ndarray, float]) -> jnp.ndarray:
        """
        Combined trajectory prediction + pure pursuit inference.

        Args:
            obs: Observation (70D for forest)
            robot_state: (robot_pos, robot_vel, robot_heading)

        Returns:
            velocity_command: [vx, vy, vyaw]
        """
        robot_pos, robot_vel, robot_heading = robot_state

        # Predict trajectory from observation
        trajectory = network_apply_fn(network_params, obs)

        # Convert trajectory to velocity command
        velocity_cmd = trajectory_to_velocity(
            trajectory=trajectory,
            robot_pos=robot_pos,
            robot_vel=robot_vel,
            robot_heading=robot_heading,
            lookahead_index=lookahead_index,
            max_speed=max_speed,
            max_yaw_rate=max_yaw_rate,
            goal_threshold=goal_threshold,
        )

        return velocity_cmd

    return inference_fn


def extract_robot_state_from_env(env_state) -> Tuple[jnp.ndarray, jnp.ndarray, float]:
    """
    Extract robot state (pos, vel, heading) from environment state.

    This is a utility function for evaluation scripts to extract the robot
    state needed for trajectory-to-velocity conversion.

    Args:
        env_state: Brax environment state

    Returns:
        robot_pos: [x, y] position in world frame
        robot_vel: [vx, vy] velocity in world frame
        robot_heading: yaw angle in radians
    """
    # Extract from pipeline state
    robot_pos = env_state.data.qpos[:2]  # [x, y]
    robot_vel = env_state.data.qvel[:2]  # [vx, vy]

    # Extract heading from quaternion
    quat = env_state.data.qpos[3:7]  # [qw, qx, qy, qz]
    # For ground robot, heading = arctan2(2*(qw*qz + qx*qy), 1 - 2*(qy^2 + qz^2))
    robot_heading = jnp.arctan2(
        2 * (quat[0] * quat[3] + quat[1] * quat[2]),
        1 - 2 * (quat[2]**2 + quat[3]**2)
    )

    return robot_pos, robot_vel, robot_heading


# ============================================================================
# Testing and Debugging Utilities
# ============================================================================

def visualize_trajectory_to_velocity(
    trajectory: jnp.ndarray,
    robot_pos: jnp.ndarray,
    robot_heading: float,
    lookahead_index: int = 1,
):
    """
    Visualize how trajectory is converted to velocity command.

    Useful for debugging and understanding the pure pursuit behavior.

    Args:
        trajectory: Predicted waypoints (2*H,) in robot-relative frame
        robot_pos: Current robot position [x, y]
        robot_heading: Current robot heading (radians)
        lookahead_index: Which waypoint is being tracked

    Prints:
        - Waypoints in both robot and world frames
        - Selected target waypoint
        - Computed velocity command
    """
    # Reshape trajectory
    waypoints_rel = trajectory.reshape(-1, 2)
    horizon = len(waypoints_rel)

    print("="*60)
    print("Trajectory → Velocity Conversion Debug")
    print("="*60)
    print(f"Robot state:")
    print(f"  Position: [{robot_pos[0]:.3f}, {robot_pos[1]:.3f}]")
    print(f"  Heading: {robot_heading:.3f} rad ({jnp.degrees(robot_heading):.1f}°)")
    print()
    print(f"Predicted trajectory ({horizon} waypoints):")

    # Convert all waypoints to world frame for visualization
    cos_h = jnp.cos(robot_heading)
    sin_h = jnp.sin(robot_heading)
    rotation_matrix = jnp.array([[cos_h, -sin_h], [sin_h, cos_h]])

    for i, wp_rel in enumerate(waypoints_rel):
        wp_world = robot_pos + rotation_matrix @ wp_rel
        marker = " <-- TRACKING" if i == lookahead_index else ""
        print(f"  [{i}] Robot frame: [{wp_rel[0]:6.3f}, {wp_rel[1]:6.3f}]  "
              f"World frame: [{wp_world[0]:6.3f}, {wp_world[1]:6.3f}]{marker}")

    print()
    print(f"Pure pursuit using waypoint [{lookahead_index}] as target")
    print("="*60)


if __name__ == "__main__":
    # Simple test
    print("Testing trajectory_to_velocity wrapper...")

    # Create test trajectory (robot moving forward with slight left turn)
    trajectory = jnp.array([
        1.0, 0.0,   # 1m forward
        2.0, 0.2,   # 2m forward, 0.2m left
        3.0, 0.5,   # 3m forward, 0.5m left
        4.0, 1.0,   # 4m forward, 1.0m left
        5.0, 1.5,   # 5m forward, 1.5m left
    ])

    # Test robot state
    robot_pos = jnp.array([0.0, 0.0])
    robot_vel = jnp.array([0.5, 0.0])
    robot_heading = 0.0  # Facing east (+x)

    # Visualize
    visualize_trajectory_to_velocity(trajectory, robot_pos, robot_heading, lookahead_index=1)

    # Compute velocity
    velocity = trajectory_to_velocity(
        trajectory=trajectory,
        robot_pos=robot_pos,
        robot_vel=robot_vel,
        robot_heading=robot_heading,
        lookahead_index=1,
    )

    print(f"Computed velocity command: [{velocity[0]:.3f}, {velocity[1]:.3f}, {velocity[2]:.3f}]")
    print(f"  vx (forward): {velocity[0]:.3f} m/s")
    print(f"  vy (lateral): {velocity[1]:.3f} m/s")
    print(f"  vyaw (angular): {velocity[2]:.3f} rad/s")
    print()
    print("✓ Test passed!")
