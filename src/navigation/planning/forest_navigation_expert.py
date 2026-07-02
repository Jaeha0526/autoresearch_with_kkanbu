"""
Forest Navigation Expert: A* + Pure Pursuit for obstacle avoidance.

OPTIMIZED VERSION - No debug prints, vectorized lookahead.
"""

import jax
import jax.numpy as jnp
import numpy as np
from typing import Dict, Any, Optional, Tuple

from .astar_planner import AStarPlanner
from .pure_pursuit_expert import PurePursuitExpert


class ForestNavigationExpert:
    """
    Navigation expert for forest environments with obstacles.

    Uses privileged obstacle information to plan collision-free paths,
    then tracks those paths using Pure Pursuit.
    """

    def __init__(
        self,
        room_xdim: float = 30.0,
        room_ydim: float = 60.0,
        max_speed: float = 1.0,
        max_yaw_rate: float = 1.0,
        lookahead_distance: float = 2.0,
        replan_distance: float = 1.0,
        goal_threshold: float = 0.5,
    ):
        """Initialize forest navigation expert."""
        # A* planner for global path planning
        self.planner = AStarPlanner(
            room_xdim=room_xdim,
            room_ydim=room_ydim,
            grid_resolution=0.2,
            obstacle_inflation=0.6,  # Increased from 0.4m to reduce early collisions
        )

        # Pure pursuit for path tracking
        # Enable stop_when_misaligned for forest navigation to prevent rotating-in-place
        # Use larger slowdown_distance (2.0m) to decelerate earlier for stability
        self.tracker = PurePursuitExpert(
            max_speed=max_speed,
            max_yaw_rate=max_yaw_rate,
            goal_threshold=goal_threshold,
            slowdown_distance=2.0,  # Start slowing at 2.0m for stability in long episodes
            stop_when_misaligned=True,  # Stop when facing away to avoid collisions
        )

        self.lookahead_distance = lookahead_distance
        self.replan_distance = replan_distance
        self.goal_threshold = goal_threshold

        # Cache for current path
        self.current_path = None
        self.current_goal = None

        # Arclength-based tracking (prevents oscillations)
        self.path_progress = 0.0  # Current position along path (meters)
        self.path_arclengths = None  # Precomputed cumulative distances
        self.prev_robot_pos = None  # Previous robot position for distance calculation

    def reset(self):
        """Reset expert state (clear cached path and progress tracking)."""
        self.current_path = None
        self.current_goal = None
        self.path_progress = 0.0
        self.path_arclengths = None
        self.prev_robot_pos = None

    def compute_action(
        self,
        robot_pos: jnp.ndarray,
        robot_vel: jnp.ndarray,
        robot_heading: float,
        goal_pos: jnp.ndarray,
        obstacle_positions: jnp.ndarray,
        debug: bool = False,
    ) -> jnp.ndarray:
        """Compute velocity command with obstacle avoidance."""
        # Check if we need to plan a new path
        needs_planning = self._needs_replanning(robot_pos, goal_pos)

        if debug:
            print(f"[DEBUG] needs_planning={needs_planning}, has_path={self.current_path is not None}")

        if needs_planning:
            if debug:
                print(f"[DEBUG] Planning new path...")
            # Plan path from current position to goal
            path, success = self.planner.plan(
                start=robot_pos,
                goal=goal_pos,
                obstacle_positions=obstacle_positions,
                obstacle_radius=0.3,
            )

            if debug:
                print(f"[DEBUG] Planning success={success}, path_len={len(path) if success else 0}")
                if success and self.path_arclengths is not None:
                    print(f"[DEBUG] Total path length: {self.path_arclengths[-1]:.2f}m")

            if success:
                # Cache successful path (convert to numpy for speed)
                self.current_path = np.array(path)
                self.current_goal = np.array(goal_pos)

                # Precompute path arclengths for efficient lookup
                self._precompute_path_arclengths()

                # Reset progress tracking when new path is created
                self.path_progress = 0.0
                self.prev_robot_pos = np.array(robot_pos)
            else:
                # No path found - use direct Pure Pursuit toward goal
                if debug:
                    print(f"[DEBUG] PATH FAILED - falling back to GOAL")
                return self.tracker.compute_action(
                    robot_pos, robot_vel, robot_heading, goal_pos
                )

        # Update path progress based on distance traveled (arclength tracking)
        if self.current_path is not None and self.prev_robot_pos is not None:
            distance_traveled = np.linalg.norm(np.array(robot_pos) - self.prev_robot_pos)
            self.path_progress += distance_traveled

            # Clamp progress to valid range [0, total_path_length]
            if self.path_arclengths is not None and len(self.path_arclengths) > 0:
                self.path_progress = np.clip(self.path_progress, 0.0, self.path_arclengths[-1])

        # Update previous position for next step
        self.prev_robot_pos = np.array(robot_pos)

        # Check if we're close to the end of the path OR close to the goal - if so, track goal directly
        # This handles two cases:
        # 1. Lookahead would be behind the robot near path end
        # 2. A* path doesn't end exactly at goal (ends at nearest grid cell)
        if self.current_path is not None:
            path_end_dist = np.linalg.norm(self.current_path[-1] - np.array(robot_pos))
            goal_dist = np.linalg.norm(np.array(goal_pos) - np.array(robot_pos))

            if debug:
                print(f"[DEBUG] path_end_dist={path_end_dist:.2f}, goal_dist={goal_dist:.2f}, threshold={self.lookahead_distance}")

            # Switch to goal when close to path end OR close to goal itself
            # Use lookahead_distance as threshold for both checks
            if path_end_dist < self.lookahead_distance or goal_dist < self.lookahead_distance * 1.5:
                if debug:
                    print(f"[DEBUG] Near path end or goal - switching to GOAL")
                return self.tracker.compute_action(robot_pos, robot_vel, robot_heading, goal_pos)

        # Find lookahead point on path using arclength-based tracking
        lookahead_point = self._get_lookahead_point(np.array(robot_pos))

        if debug:
            total_length = self.path_arclengths[-1] if self.path_arclengths is not None else 0
            progress_pct = (self.path_progress / total_length * 100) if total_length > 0 else 0
            print(f"[DEBUG] Path progress: {self.path_progress:.2f}m / {total_length:.2f}m ({progress_pct:.1f}%)")

        # Check alignment to lookahead - if very misaligned, track first waypoint instead
        to_lookahead = lookahead_point - np.array(robot_pos)
        heading_to_lookahead = np.arctan2(to_lookahead[1], to_lookahead[0])
        yaw_error = heading_to_lookahead - float(robot_heading)
        yaw_error = np.arctan2(np.sin(yaw_error), np.cos(yaw_error))
        alignment_to_lookahead = np.cos(yaw_error)

        # If very misaligned with lookahead (facing away), track first waypoint instead
        # This helps robot get oriented when path starts in wrong direction
        if alignment_to_lookahead < -0.3:  # More than ~108° off
            target_point = self.current_path[0] if len(self.current_path) > 0 else lookahead_point
            if debug:
                print(f"[DEBUG] Very misaligned ({alignment_to_lookahead:.2f}) - tracking FIRST waypoint at ({target_point[0]:.2f}, {target_point[1]:.2f})")
        else:
            target_point = lookahead_point
            if debug:
                print(f"[DEBUG] Tracking PATH via lookahead at ({lookahead_point[0]:.2f}, {lookahead_point[1]:.2f})")

        # Use Pure Pursuit to track target point
        action = self.tracker.compute_action(
            robot_pos, robot_vel, robot_heading, jnp.array(target_point)
        )

        return action

    def _precompute_path_arclengths(self):
        """
        Precompute cumulative arclengths for current path.

        Creates array where path_arclengths[i] = distance from start to waypoint i.
        Used for efficient arclength-based lookahead calculation.
        """
        if self.current_path is None or len(self.current_path) <= 1:
            self.path_arclengths = np.array([0.0])
            return

        # Compute segment lengths
        segments = self.current_path[1:] - self.current_path[:-1]
        segment_lengths = np.linalg.norm(segments, axis=1)

        # Cumulative sum gives arclength to each waypoint
        # Prepend 0 for starting position
        self.path_arclengths = np.concatenate([[0.0], np.cumsum(segment_lengths)])

    def _needs_replanning(
        self,
        robot_pos: jnp.ndarray,
        goal_pos: jnp.ndarray,
    ) -> bool:
        """Check if replanning is needed."""
        # No path cached - need to plan
        if self.current_path is None:
            return True

        # Goal changed - need to replan
        if self.current_goal is None or not np.allclose(goal_pos, self.current_goal):
            return True

        # Check distance to path (use numpy for speed)
        robot_pos_np = np.array(robot_pos)
        distances = np.linalg.norm(self.current_path - robot_pos_np[None, :], axis=1)
        min_distance = np.min(distances)

        # Too far from path - replan
        if min_distance > self.replan_distance:
            return True

        return False

    def _get_lookahead_point(self, robot_pos: np.ndarray) -> np.ndarray:
        """
        Find lookahead point on path using arclength-based tracking.

        Uses monotonically increasing path_progress to prevent oscillations.
        Lookahead is always (path_progress + lookahead_distance) along the path.

        This eliminates the "closest waypoint" recalculation that caused
        oscillations when robot drifts sideways off the path.
        """
        if self.current_path is None or len(self.current_path) == 0:
            return robot_pos

        if self.path_arclengths is None or len(self.path_arclengths) == 0:
            # Fallback: return first waypoint
            return self.current_path[0]

        # Target arclength = current progress + lookahead distance
        target_arclength = self.path_progress + self.lookahead_distance

        # Clamp to path bounds
        total_path_length = self.path_arclengths[-1]
        target_arclength = np.clip(target_arclength, 0.0, total_path_length)

        # Find waypoint closest to target arclength
        # Binary search for efficiency (path_arclengths is sorted)
        target_idx = np.searchsorted(self.path_arclengths, target_arclength)

        # Clamp to valid indices
        target_idx = np.clip(target_idx, 0, len(self.current_path) - 1)

        return self.current_path[target_idx]

    def __call__(
        self,
        robot_pos: jnp.ndarray,
        robot_vel: jnp.ndarray,
        robot_heading: float,
        goal_pos: jnp.ndarray,
        obstacle_positions: jnp.ndarray,
    ) -> jnp.ndarray:
        """Allow calling expert as a function."""
        return self.compute_action(
            robot_pos, robot_vel, robot_heading, goal_pos, obstacle_positions
        )
