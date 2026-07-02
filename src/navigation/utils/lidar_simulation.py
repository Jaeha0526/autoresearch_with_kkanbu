"""
2D LIDAR simulation for obstacle detection using MuJoCo MJX ray casting.

This module implements LIDAR scanning by casting rays in a 360° circle around
the robot and measuring distances to obstacles.
"""

import jax
import jax.numpy as jp
from mujoco import mjx
from typing import Tuple

def ray_circle_intersection(
    robot_pos: jp.ndarray,
    ray_dir: jp.ndarray,
    obstacle_pos: jp.ndarray,
    radius: float,
) -> float:
    """
    Compute distance from robot to circle obstacle along ray.

    Args:
        robot_pos: Robot position [x, y]
        ray_dir: Ray direction unit vector [x, y]
        obstacle_pos: Obstacle center position [x, y]
        radius: Circle radius

    Returns:
        Distance to intersection, or large value if no intersection
    """
    # Vector from robot to obstacle
    to_obstacle = obstacle_pos - robot_pos

    # Project obstacle onto ray direction
    projection = jp.sum(to_obstacle * ray_dir)

    # Distance from ray to obstacle center
    obstacle_dist_sq = jp.sum(to_obstacle ** 2)
    ray_dist_sq = obstacle_dist_sq - projection ** 2

    # Check if ray intersects obstacle
    intersects = ray_dist_sq <= radius ** 2

    # Distance to intersection point
    intersection_offset = jp.sqrt(jp.maximum(radius ** 2 - ray_dist_sq, 0.0))
    intersection_distance = projection - intersection_offset

    # Valid if ahead of robot and intersecting
    valid = intersects & (intersection_distance > 0)

    return jp.where(valid, intersection_distance, 10000.0)


def ray_rectangle_intersection(
    robot_pos: jp.ndarray,
    ray_dir: jp.ndarray,
    rect_pos: jp.ndarray,
    width: float,
    height: float,
    orientation: float,
) -> float:
    """
    Compute distance from robot to rectangle obstacle along ray.

    Uses axis-aligned bounding box (AABB) method with rotation.

    Args:
        robot_pos: Robot position [x, y]
        ray_dir: Ray direction unit vector [x, y]
        rect_pos: Rectangle center position [x, y]
        width: Rectangle width
        height: Rectangle height
        orientation: Rectangle orientation (radians)

    Returns:
        Distance to intersection, or large value if no intersection
    """
    # Rotate ray and robot position to rectangle's local frame
    cos_theta = jp.cos(-orientation)
    sin_theta = jp.sin(-orientation)

    # Transform robot position to rectangle frame
    rel_pos = robot_pos - rect_pos
    local_robot_x = rel_pos[0] * cos_theta - rel_pos[1] * sin_theta
    local_robot_y = rel_pos[0] * sin_theta + rel_pos[1] * cos_theta
    local_robot = jp.array([local_robot_x, local_robot_y])

    # Transform ray direction to rectangle frame
    local_ray_x = ray_dir[0] * cos_theta - ray_dir[1] * sin_theta
    local_ray_y = ray_dir[0] * sin_theta + ray_dir[1] * cos_theta
    local_ray = jp.array([local_ray_x, local_ray_y])

    # Rectangle bounds in local frame
    half_width = width / 2.0
    half_height = height / 2.0

    # Ray-AABB intersection using slab method
    # Compute intersection with vertical slabs (x = ±half_width)
    inv_dir_x = 1.0 / (local_ray[0] + 1e-10)  # Avoid division by zero
    t1_x = (-half_width - local_robot[0]) * inv_dir_x
    t2_x = (half_width - local_robot[0]) * inv_dir_x
    tmin_x = jp.minimum(t1_x, t2_x)
    tmax_x = jp.maximum(t1_x, t2_x)

    # Compute intersection with horizontal slabs (y = ±half_height)
    inv_dir_y = 1.0 / (local_ray[1] + 1e-10)
    t1_y = (-half_height - local_robot[1]) * inv_dir_y
    t2_y = (half_height - local_robot[1]) * inv_dir_y
    tmin_y = jp.minimum(t1_y, t2_y)
    tmax_y = jp.maximum(t1_y, t2_y)

    # Find intersection of slabs
    tmin = jp.maximum(tmin_x, tmin_y)
    tmax = jp.minimum(tmax_x, tmax_y)

    # Check if ray intersects rectangle (tmax >= tmin and tmax > 0)
    intersects = (tmax >= tmin) & (tmax > 0) & (tmin < 10000)

    # Take first intersection (entry point)
    t_hit = jp.where(tmin > 0, tmin, tmax)

    return jp.where(intersects & (t_hit > 0), t_hit, 10000.0)


def ray_ellipse_intersection(
    robot_pos: jp.ndarray,
    ray_dir: jp.ndarray,
    ellipse_pos: jp.ndarray,
    semi_major: float,
    semi_minor: float,
    orientation: float,
) -> float:
    """
    Compute distance from robot to ellipse obstacle along ray.

    Args:
        robot_pos: Robot position [x, y]
        ray_dir: Ray direction unit vector [x, y]
        ellipse_pos: Ellipse center position [x, y]
        semi_major: Semi-major axis length (a)
        semi_minor: Semi-minor axis length (b)
        orientation: Ellipse orientation (radians)

    Returns:
        Distance to intersection, or large value if no intersection
    """
    # Rotate to ellipse's local frame
    cos_theta = jp.cos(-orientation)
    sin_theta = jp.sin(-orientation)

    # Transform robot position to ellipse frame
    rel_pos = robot_pos - ellipse_pos
    local_robot_x = rel_pos[0] * cos_theta - rel_pos[1] * sin_theta
    local_robot_y = rel_pos[0] * sin_theta + rel_pos[1] * cos_theta

    # Transform ray direction to ellipse frame
    local_ray_x = ray_dir[0] * cos_theta - ray_dir[1] * sin_theta
    local_ray_y = ray_dir[0] * sin_theta + ray_dir[1] * cos_theta

    # Ray equation: P = robot + t * ray_dir
    # Ellipse equation: (x/a)² + (y/b)² = 1
    # Substitute and solve quadratic equation: At² + Bt + C = 0

    a_sq = semi_major ** 2
    b_sq = semi_minor ** 2

    A = (local_ray_x ** 2) / a_sq + (local_ray_y ** 2) / b_sq
    B = 2 * (local_robot_x * local_ray_x / a_sq + local_robot_y * local_ray_y / b_sq)
    C = (local_robot_x ** 2) / a_sq + (local_robot_y ** 2) / b_sq - 1.0

    # Discriminant
    discriminant = B ** 2 - 4 * A * C

    # Check if ray intersects ellipse
    intersects = discriminant >= 0

    # Solve for t (distance along ray)
    sqrt_disc = jp.sqrt(jp.maximum(discriminant, 0.0))
    t1 = (-B - sqrt_disc) / (2 * A + 1e-10)
    t2 = (-B + sqrt_disc) / (2 * A + 1e-10)

    # Take closest positive intersection
    t_hit = jp.where(t1 > 0, t1, t2)

    return jp.where(intersects & (t_hit > 0), t_hit, 10000.0)


def ray_wall_intersection(
    robot_pos: jp.ndarray,
    ray_dir: jp.ndarray,
    room_xdim: float,
    room_ydim: float,
) -> float:
    """
    Compute distance from robot to room walls along ray.

    Room boundaries are at:
    - Left wall: x = -room_xdim/2
    - Right wall: x = +room_xdim/2
    - Bottom wall: y = -room_ydim/2
    - Top wall: y = +room_ydim/2

    Args:
        robot_pos: Robot position [x, y]
        ray_dir: Ray direction unit vector [x, y]
        room_xdim: Room width in meters
        room_ydim: Room length in meters

    Returns:
        Distance to nearest wall, or large value if no intersection in forward direction
    """
    # Wall positions (centered at origin)
    x_min = -room_xdim / 2.0
    x_max = room_xdim / 2.0
    y_min = -room_ydim / 2.0
    y_max = room_ydim / 2.0

    # Ray-plane intersection: t = (plane_pos - robot_pos) / ray_dir
    # For vertical walls (constant x): t = (wall_x - robot_x) / ray_dir_x
    # For horizontal walls (constant y): t = (wall_y - robot_y) / ray_dir_y

    # Avoid division by zero
    eps = 1e-10

    # Left wall (x = x_min)
    t_left = (x_min - robot_pos[0]) / (ray_dir[0] + eps)
    y_left = robot_pos[1] + t_left * ray_dir[1]
    valid_left = (t_left > 0) & (y_left >= y_min) & (y_left <= y_max)

    # Right wall (x = x_max)
    t_right = (x_max - robot_pos[0]) / (ray_dir[0] + eps)
    y_right = robot_pos[1] + t_right * ray_dir[1]
    valid_right = (t_right > 0) & (y_right >= y_min) & (y_right <= y_max)

    # Bottom wall (y = y_min)
    t_bottom = (y_min - robot_pos[1]) / (ray_dir[1] + eps)
    x_bottom = robot_pos[0] + t_bottom * ray_dir[0]
    valid_bottom = (t_bottom > 0) & (x_bottom >= x_min) & (x_bottom <= x_max)

    # Top wall (y = y_max)
    t_top = (y_max - robot_pos[1]) / (ray_dir[1] + eps)
    x_top = robot_pos[0] + t_top * ray_dir[0]
    valid_top = (t_top > 0) & (x_top >= x_min) & (x_top <= x_max)

    # Select minimum valid distance
    distances = jp.array([
        jp.where(valid_left, t_left, 10000.0),
        jp.where(valid_right, t_right, 10000.0),
        jp.where(valid_bottom, t_bottom, 10000.0),
        jp.where(valid_top, t_top, 10000.0),
    ])

    return jp.min(distances)


def simulate_lidar_2d_with_obstacles(
    robot_pos: jp.ndarray,
    robot_heading: float,
    obstacle_positions: jp.ndarray,
    obstacle_shape_info: jp.ndarray,
    obstacle_orientations: jp.ndarray,
    obstacle_shape_types: jp.ndarray,
    num_beams: int,
    max_range: float,
    rng_key: jax.random.PRNGKey,
    room_xdim: float = None,
    room_ydim: float = None,
    invert_lidar: bool = False,
) -> jp.ndarray:
    """
    LIDAR simulation supporting multiple obstacle shapes (circle, rectangle, ellipse) and room walls.

    Args:
        robot_pos: Robot position [x, y]
        robot_heading: Robot yaw angle (radians)
        obstacle_positions: Array of shape (N, 2) with obstacle positions
        obstacle_shape_info: Array of shape (N, 8) with shape information:
                        [:, 0]: probability of obstacle being a circle
                        [:, 1]: probability of obstacle being a rectangle
                        [:, 2]: probability of obstacle being an ellipse
                        [:, 3]: circle_radius,
                        [:, 4]: rectangle_width,
                        [:, 5]: rectangle_length,
                        [:, 6]: ellipse_semi_major,
                        [:, 7]: ellipse_semi_minor,
        num_beams: Number of laser beams (default: 64)
        max_range: Maximum LIDAR range in meters (default: 10m)
        obstacle_orientations: Pre-computed orientations for each obstacle
        obstacle_shape_types: Pre-computed shape types (0=circle, 1=rectangle, 2=ellipse)
        room_xdim: Room width in meters (if None, walls are not detected)
        room_ydim: Room length in meters (if None, walls are not detected)
        invert_lidar: If True, use old convention (1=close, 0=far).
                      If False (default), use new convention (0=close, 1=far).
                      Models trained before commit 6951ca50 (Jan 16, 2026) need invert_lidar=True.

    Returns:
        distances: Array of shape (num_beams,) with normalized distances [0, 1]
    """
    # Generate ray angles
    angles_robot_frame = jp.linspace(0, 2 * jp.pi, num_beams, endpoint=False)
    angles_world_frame = angles_robot_frame + robot_heading

    # Ray directions
    ray_dirs = jp.stack([jp.cos(angles_world_frame), jp.sin(angles_world_frame)], axis=1)

    num_obstacles = len(obstacle_positions)
    def ray_obstacle_distance_with_shapes(ray_dir, obstacle_positions, obstacle_shape_info, obstacle_orientations, obstacle_shape_types):
        """Find minimum distance along ray to any obstacle (multiple shapes)."""
        def single_obstacle(obs_pos, obs_shape_info, orientation, shape_type):
            # Extract shape-specific parameters
            circle_radius = obs_shape_info[3]
            rectangle_width = obs_shape_info[4]
            rectangle_length = obs_shape_info[5]
            ellipse_semi_major = obs_shape_info[6]
            ellipse_semi_minor = obs_shape_info[7]

            # Use pre-determined shape type instead of random selection
            is_circle = shape_type == 0
            is_rect = shape_type == 1
            # is_ellipse = shape_type == 2 (remaining case)

            # Compute distance for each shape type
            circle_dist = ray_circle_intersection(
                robot_pos, 
                ray_dir, 
                obs_pos, 
                circle_radius
            )
            rect_dist = ray_rectangle_intersection(
                robot_pos, 
                ray_dir, 
                obs_pos, 
                rectangle_width, 
                rectangle_length, 
                orientation
            )
            ellipse_dist = ray_ellipse_intersection(
                robot_pos, 
                ray_dir, 
                obs_pos, 
                ellipse_semi_major, 
                ellipse_semi_minor, 
                orientation
            )

            # Select the appropriate distance based on predetermined shape
            dist = jp.where(is_circle, circle_dist,
                    jp.where(is_rect, rect_dist, ellipse_dist))

            return dist

        distances_to_obstacles = jax.vmap(single_obstacle)(obstacle_positions, obstacle_shape_info, obstacle_orientations, obstacle_shape_types)
        return jp.min(distances_to_obstacles)

    distances = jax.vmap(lambda ray_dir: ray_obstacle_distance_with_shapes(
        ray_dir, obstacle_positions, obstacle_shape_info, obstacle_orientations, obstacle_shape_types))(ray_dirs)

    # Add wall detection if room dimensions are provided
    if room_xdim is not None and room_ydim is not None:
        # Compute distance to walls for each ray
        wall_distances = jax.vmap(lambda ray_dir: ray_wall_intersection(
            robot_pos, ray_dir, room_xdim, room_ydim))(ray_dirs)

        # Take minimum of obstacle distance and wall distance
        distances = jp.minimum(distances, wall_distances)

    # Clamp to max_range
    distances = jp.minimum(distances, max_range)

    # normalized_distances = distances * jp.sqrt(
    #     (jp.cos(angles_world_frame) / (room_xdim / 2)) ** 2 +
    #     (jp.sin(angles_world_frame) / (room_ydim / 2)) ** 2)

    # Normalize to [0, 1]
    if invert_lidar:
        # Old convention (pre-6951ca50): 1.0 = close, 0.0 = far
        normalized_distances = 1.0 - (distances / max_range)
    else:
        # New convention (default): 0.0 = close, 1.0 = far
        normalized_distances = distances / max_range
    return normalized_distances


def visualize_lidar_scan(
    robot_pos: jp.ndarray,
    robot_heading: float,
    lidar_distances: jp.ndarray,
    max_range: float = 10.0,
) -> None:
    """
    Visualize LIDAR scan (for debugging).

    Args:
        robot_pos: Robot position [x, y]
        robot_heading: Robot yaw angle (radians)
        lidar_distances: Normalized LIDAR distances [0, 1]
        max_range: Maximum LIDAR range
    """
    import matplotlib.pyplot as plt
    import numpy as np

    num_beams = len(lidar_distances)
    angles = np.linspace(0, 2 * np.pi, num_beams, endpoint=False) + robot_heading

    # Convert normalized distances back to meters
    distances_m = (1.0 - np.array(lidar_distances)) * max_range

    # Convert to Cartesian coordinates
    x_points = robot_pos[0] + distances_m * np.cos(angles)
    y_points = robot_pos[1] + distances_m * np.sin(angles)

    # Plot
    plt.figure(figsize=(10, 10))
    plt.scatter(x_points, y_points, c=distances_m, cmap='RdYlGn_r', s=20)
    plt.plot(robot_pos[0], robot_pos[1], 'bo', markersize=10, label='Robot')
    plt.colorbar(label='Distance (m)')
    plt.xlabel('X (m)')
    plt.ylabel('Y (m)')
    plt.title('LIDAR Scan')
    plt.legend()
    plt.axis('equal')
    plt.grid(True)
    plt.show()
