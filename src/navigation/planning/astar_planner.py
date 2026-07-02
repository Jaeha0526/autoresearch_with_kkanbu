"""
A* path planner implementation in JAX for forest navigation.

This module implements the A* algorithm for 2D grid-based path planning with
obstacle avoidance. Designed for static obstacles in a known environment.
"""

import jax
import jax.numpy as jp
from typing import Tuple


class AStarPlanner:
    """
    A* path planner for 2D navigation with obstacles.

    Uses a grid-based representation with configurable resolution.
    Implements A* search with Euclidean distance heuristic.
    """

    def __init__(
        self,
        room_xdim: float,
        room_ydim: float,
        grid_resolution: float, 
        obstacle_clearance: float,
    ):
        """
        Initialize A* planner.

        Args:
            room_xdim: Room width in meters
            room_ydim: Room length in meters
            grid_resolution: Grid cell size in meters
            obstacle_clearance: distance between obstacle center and robot center to be considered in collision (m)
        """
        self.room_xdim = room_xdim
        self.room_ydim = room_ydim
        self.resolution = grid_resolution
        self.obstacle_clearance = obstacle_clearance

        # Grid dimensions
        self.grid_width = int(room_xdim / grid_resolution)
        self.grid_height = int(room_ydim / grid_resolution)

        # Coordinate system: grid origin at (-xdim/2, -ydim/2)
        self.origin_x = -room_xdim / 2
        self.origin_y = -room_ydim / 2

    def world_to_grid(self, pos: jp.ndarray) -> jp.ndarray:
        """
        Convert world coordinates to grid indices.

        Args:
            pos: World position [x, y]

        Returns:
            grid_pos: Grid indices [i, j]
        """
        # Use floor instead of truncation for more precise conversion
        grid_x = jp.floor((pos[0] - self.origin_x) / self.resolution).astype(jp.int32)
        grid_y = jp.floor((pos[1] - self.origin_y) / self.resolution).astype(jp.int32)

        # Clamp to valid grid bounds
        grid_x = jp.clip(grid_x, 0, self.grid_width - 1)
        grid_y = jp.clip(grid_y, 0, self.grid_height - 1)

        return jp.array([grid_x, grid_y])

    def grid_to_world(self, grid_pos: jp.ndarray) -> jp.ndarray:
        """
        Convert grid indices to world coordinates (cell centers).

        Args:
            grid_pos: Grid indices [i, j]

        Returns:
            pos: World position [x, y]
        """
        x = self.origin_x + (grid_pos[0] + 0.5) * self.resolution
        y = self.origin_y + (grid_pos[1] + 0.5) * self.resolution
        return jp.array([x, y])

    def build_occupancy_grid(
        self,
        obstacle_positions: jp.ndarray,
    ) -> jp.ndarray:
        """
        Build binary occupancy grid from obstacle positions.

        OPTIMIZED: Uses vectorized computation instead of loops.

        Args:
            obstacle_positions: Array of shape (N, 2) with obstacle [x, y]

        Returns:
            occupancy_grid: Binary array of shape (grid_width, grid_height)
                           1 = occupied, 0 = free
        """
        # Create meshgrid of all cell center positions in world coordinates
        # Grid cells: [0, grid_width) × [0, grid_height)
        i_indices = jp.arange(self.grid_width)
        j_indices = jp.arange(self.grid_height)
        i_grid, j_grid = jp.meshgrid(i_indices, j_indices, indexing='ij')

        # Convert grid indices to world coordinates (cell centers)
        x_world = self.origin_x + (i_grid + 0.5) * self.resolution
        y_world = self.origin_y + (j_grid + 0.5) * self.resolution

        # Cell positions: (grid_width, grid_height, 2)
        cell_positions = jp.stack([x_world, y_world], axis=-1)

        # Compute distances from each cell to ALL obstacles (including invalid ones)
        # Invalid obstacles at (-1000, -1000) will have huge distances and won't affect result
        # Reshape for broadcasting: cells (W, H, 1, 2) - obstacles (1, 1, N, 2)
        cells_expanded = cell_positions[:, :, None, :]  # (W, H, 1, 2)
        obstacles_expanded = obstacle_positions[None, None, :, :]  # (1, 1, N, 2)

        # Compute distances: (W, H, N)
        distances = jp.linalg.norm(cells_expanded - obstacles_expanded, axis=-1)

        # Mark cells as occupied if:
        # 1. Within clearance distance from obstacle center
        # 2. Obstacle is valid (x > -500)
        valid_mask = obstacle_positions[:, 0] > -500  # (N,)
        within_range = distances <= self.obstacle_clearance  # (W, H, N)
        valid_and_close = within_range & valid_mask[None, None, :]  # (W, H, N)

        # Occupied if ANY valid obstacle is close
        occupied = jp.any(valid_and_close, axis=-1)  # (W, H)

        return occupied.astype(jp.float32)

    def plan(
        self,
        start: jp.ndarray,
        goal: jp.ndarray,
        obstacle_positions: jp.ndarray,
        max_iterations: int,
    ) -> Tuple[jp.ndarray, bool]:
        """
        Plan a path from start to goal using A* search.

        Args:
            start: Start position [x, y]
            goal: Goal position [x, y]
            obstacle_positions: Array of shape (N, 2) with obstacle positions
            max_iterations: Maximum A* iterations

        Returns:
            waypoints: Array of shape (M, 2) with waypoint positions
            success: Boolean indicating if path was found
        """
        # Build occupancy grid
        occupancy_grid = self.build_occupancy_grid(obstacle_positions)

        # Convert start and goal to grid coordinates
        start_grid = self.world_to_grid(start)
        goal_grid = self.world_to_grid(goal)

        # Check if start or goal is in collision using JAX conditionals
        start_in_collision = occupancy_grid[start_grid[0], start_grid[1]] > 0.5
        goal_in_collision = occupancy_grid[goal_grid[0], goal_grid[1]] > 0.5
        
        # Define max path length for consistent array shapes
        max_path_length = min(max_iterations, self.grid_width + self.grid_height)
        
        def run_astar():
            # A* search implementation using JAX for JIT compilation
            path_grid, success = self._astar_search_jax(
                start_grid,
                goal_grid,
                occupancy_grid,
                max_iterations
            )
            
            def process_successful_path():
                # Convert grid path to world coordinates (handle padding with conditional)
                valid_mask = jp.all(path_grid >= 0, axis=1)
                
                # Convert all grid positions to world coordinates using vmap
                def convert_point(grid_pos, is_valid):
                    world_pos = jp.where(
                        is_valid,
                        self.grid_to_world(grid_pos),
                        jp.array([-1000.0, -1000.0])  # Invalid marker
                    )
                    return world_pos
                
                # Convert all points using vectorized mapping
                waypoints = jax.vmap(convert_point)(path_grid, valid_mask)
                
                return waypoints, True
            
            def return_straight_line():
                # Create padded array with same shape as successful path
                padded_path = jp.full((max_path_length, 2), -1, dtype=jp.float32)
                padded_path = padded_path.at[0].set(start)
                padded_path = padded_path.at[1].set(goal)
                return padded_path, False
            
            return jax.lax.cond(success, process_successful_path, return_straight_line)
        
        def return_start_only():
            # Create padded array with same shape
            padded_path = jp.full((max_path_length, 2), -1, dtype=jp.float32)
            padded_path = padded_path.at[0].set(start)
            return padded_path, False
        
        def check_goal_collision():
            def return_straight_line_goal():
                # Create padded array with same shape
                padded_path = jp.full((max_path_length, 2), -1, dtype=jp.float32)
                padded_path = padded_path.at[0].set(start)
                padded_path = padded_path.at[1].set(goal)
                return padded_path, False
            
            return jax.lax.cond(goal_in_collision, return_straight_line_goal, run_astar)
        
        return jax.lax.cond(start_in_collision, return_start_only, check_goal_collision)

    def _astar_search_jax(
        self,
        start_grid: jp.ndarray,
        goal_grid: jp.ndarray,
        occupancy_grid: jp.ndarray,
        max_iterations: int,
    ) -> Tuple[jp.ndarray, bool]:
        """Wrapper for the JIT-compiled static A* function."""
        return _astar_search_jax_jit(
            start_grid, goal_grid, occupancy_grid, max_iterations,
            self.grid_width, self.grid_height
        )

def _astar_search_jax_static(
    start_grid: jp.ndarray,
    goal_grid: jp.ndarray,
    occupancy_grid: jp.ndarray,
    max_iterations: int,
    grid_width: int,
    grid_height: int,
) -> Tuple[jp.ndarray, bool]:
    """
    A* search implementation using JAX for JIT compilation.

    Uses fixed-size arrays and jax.lax.while_loop for efficiency.

    Args:
        start_grid: Start grid position [i, j]
        goal_grid: Goal grid position [i, j]
        occupancy_grid: Binary occupancy grid
        max_iterations: Maximum iterations
        grid_width: Width of the grid
        grid_height: Height of the grid

    Returns:
        path: Array of grid positions from start to goal (padded with -1)
        success: Boolean indicating if path was found
    """
    # Maximum path length (conservatively estimate) 
    max_path_length = min(max_iterations, grid_width + grid_height)
    
    # 8-connected grid neighbors
    neighbors = jp.array([
        [1, 0], [-1, 0], [0, 1], [0, -1],  # 4-connected
        [1, 1], [1, -1], [-1, 1], [-1, -1]  # Diagonals
    ])
    neighbor_costs = jp.array([1.0, 1.0, 1.0, 1.0, 1.414, 1.414, 1.414, 1.414])

    def heuristic(pos):
        """Euclidean distance heuristic."""
        return jp.linalg.norm(pos - goal_grid)

    # Initialize state arrays
    grid_size = grid_width * grid_height
    
    # Open set represented as arrays (using simple priority queue approach)
    open_f_scores = jp.full(grid_size, jp.inf)  # f-scores for open nodes
    open_mask = jp.zeros(grid_size, dtype=bool)  # which nodes are in open set
    
    # G-scores and came_from
    g_scores = jp.full(grid_size, jp.inf)
    came_from = jp.full((grid_size, 2), -1, dtype=jp.int32)
    
    # Closed set
    closed_mask = jp.zeros(grid_size, dtype=bool)
    
    # Helper function to convert 2D grid pos to 1D index
    def grid_to_index(pos):
        return pos[0] * grid_height + pos[1]
    
    # Helper function to convert 1D index to 2D grid pos
    def index_to_grid(idx):
        return jp.array([idx // grid_height, idx % grid_height])

    # Initialize with start position
    start_idx = grid_to_index(start_grid)
    g_scores = g_scores.at[start_idx].set(0.0)
    open_f_scores = open_f_scores.at[start_idx].set(heuristic(start_grid))
    open_mask = open_mask.at[start_idx].set(True)

    def search_step(carry):
        g_scores, open_f_scores, open_mask, closed_mask, came_from, iteration, found = carry
        
        # Find node with minimum f-score in open set
        open_indices = jp.where(open_mask, open_f_scores, jp.inf)
        current_idx = jp.argmin(open_indices)
        current_pos = index_to_grid(current_idx)
        
        # Check if open set is empty (no valid nodes)
        open_set_empty = jp.all(~open_mask)
        
        # Check if goal reached
        goal_reached = jp.all(current_pos == goal_grid) & ~open_set_empty
        
        # Remove current from open set, add to closed set
        open_mask = open_mask.at[current_idx].set(False)
        closed_mask = closed_mask.at[current_idx].set(True)
        
        # Explore neighbors
        current_g = g_scores[current_idx]
        
        def process_neighbor(i, arrays):
            g_scores, open_f_scores, open_mask, came_from = arrays
            
            neighbor_pos = current_pos + neighbors[i]
            
            # Check bounds
            valid_bounds = (
                (neighbor_pos[0] >= 0) & (neighbor_pos[0] < grid_width) &
                (neighbor_pos[1] >= 0) & (neighbor_pos[1] < grid_height)
            )
            
            # Check if not obstacle
            not_obstacle = jp.where(
                valid_bounds,
                occupancy_grid[neighbor_pos[0], neighbor_pos[1]] <= 0.5,
                False
            )
            
            neighbor_idx = jp.where(valid_bounds, grid_to_index(neighbor_pos), -1)
            
            # Check if not in closed set
            not_closed = jp.where(
                (neighbor_idx >= 0) & valid_bounds,
                ~closed_mask[neighbor_idx],
                False
            )
            
            # Calculate tentative g-score
            tentative_g = current_g + neighbor_costs[i]
            
            # Check if this path is better
            current_neighbor_g = jp.where(
                (neighbor_idx >= 0) & valid_bounds,
                g_scores[neighbor_idx],
                jp.inf
            )
            
            better_path = (tentative_g < current_neighbor_g) & valid_bounds & not_obstacle & not_closed
            
            # Update if better path
            g_scores = jp.where(
                better_path & (neighbor_idx >= 0),
                g_scores.at[neighbor_idx].set(tentative_g),
                g_scores
            )
            
            f_score = tentative_g + heuristic(neighbor_pos)
            open_f_scores = jp.where(
                better_path & (neighbor_idx >= 0),
                open_f_scores.at[neighbor_idx].set(f_score),
                open_f_scores
            )
            
            open_mask = jp.where(
                better_path & (neighbor_idx >= 0),
                open_mask.at[neighbor_idx].set(True),
                open_mask
            )
            
            came_from = jp.where(
                better_path & (neighbor_idx >= 0),
                came_from.at[neighbor_idx].set(current_pos),
                came_from
            )
            
            return g_scores, open_f_scores, open_mask, came_from
        
        # Process all neighbors (only when not at goal and open set not empty)
        should_process = ~goal_reached & ~open_set_empty
        g_scores, open_f_scores, open_mask, came_from = jax.lax.cond(
            should_process,
            lambda: jax.lax.fori_loop(
                0, 8, process_neighbor, (g_scores, open_f_scores, open_mask, came_from)
            ),
            lambda: (g_scores, open_f_scores, open_mask, came_from)
        )
        
        iteration = iteration + 1
        found = goal_reached | found
        
        return g_scores, open_f_scores, open_mask, closed_mask, came_from, iteration, found

    # Main search loop
    def continue_search(carry):
        _, _, open_mask, _, _, iteration, found = carry
        return (~found) & (iteration < max_iterations) & jp.any(open_mask)

    initial_carry = (g_scores, open_f_scores, open_mask, closed_mask, came_from, 0, False)
    final_carry = jax.lax.while_loop(continue_search, search_step, initial_carry)
    
    _, _, _, _, final_came_from, final_iteration, path_found = final_carry

    # Reconstruct path if found
    def reconstruct_path():
        path = jp.full((max_path_length, 2), -1, dtype=jp.int32)
        
        def trace_back(carry):
            path, current_pos, path_idx, _ = carry
            path = path.at[path_idx].set(current_pos)
            next_pos = final_came_from[grid_to_index(current_pos)]
            next_valid = jp.all(next_pos >= 0)
            return path, next_pos, path_idx + 1, next_valid
        
        def continue_trace(carry):
            _, _, path_idx, valid = carry
            return valid & (path_idx < max_path_length)
        
        initial_trace = (path, goal_grid, 0, True)
        final_path, _, final_idx, _ = jax.lax.while_loop(
            continue_trace, 
            lambda carry: trace_back(carry)[:3] + (jp.all(trace_back(carry)[1] >= 0),),
            initial_trace
        )
        
        # Simply reverse the path - the calling code will handle filtering valid positions
        return jp.flip(final_path, axis=0)

    # Return empty path if not found
    empty_path = jp.full((max_path_length, 2), -1, dtype=jp.int32)
    
    final_path = jax.lax.cond(
        path_found,
        reconstruct_path,
        lambda: empty_path
    )
    
    return final_path, path_found


def smooth_path_line_of_sight(
    waypoints: jp.ndarray,
    obstacle_positions: jp.ndarray, 
    obstacle_clearance: float,
    max_smoothed_length: int = 50
) -> jp.ndarray:
    """
    Smooth path using line-of-sight optimization.
    
    Removes unnecessary waypoints by checking direct line connections.
    Maintains obstacle clearance using collision checking along line segments.
    
    Args:
        waypoints: Path waypoints (M, 2) - may contain padding (-1 values)
        obstacle_positions: Obstacle positions (N, 2)
        obstacle_clearance: Required clearance from obstacles
        max_smoothed_length: Maximum length of smoothed path
        
    Returns:
        smoothed_path: Smoothed waypoints (max_smoothed_length, 2) with padding
    """
    # Create validity mask for waypoints
    valid_mask = jp.all(waypoints >= -500, axis=1)  # -1000 markers are invalid
    
    # Initialize smoothed path
    smoothed = jp.full((max_smoothed_length, 2), -1000.0)
    
    def smooth_step(carry):
        smoothed, current_wp_idx, smoothed_idx, finished = carry
        
        # Get current waypoint (must be valid since we start with first valid)
        current_waypoint = jp.where(
            valid_mask[current_wp_idx],
            waypoints[current_wp_idx],
            jp.array([-1000.0, -1000.0])  # Fallback (shouldn't happen)
        )
        
        # Add current waypoint to smoothed path
        smoothed = smoothed.at[smoothed_idx].set(current_waypoint)
        
        # Find furthest reachable waypoint from current position
        # Use fixed lookahead size to avoid tracer issues
        FIXED_LOOKAHEAD = waypoints.shape[0] # FIXME: tune this value as needed
        
        def check_reachable(offset):
            # Check waypoint at current_wp_idx + offset + 1
            target_idx = current_wp_idx + offset + 1
            
            # Make sure target index is valid and within reasonable lookahead
            idx_in_bounds = target_idx < waypoints.shape[0]
            within_lookahead = offset < FIXED_LOOKAHEAD
            target_valid = jp.where(idx_in_bounds, valid_mask[target_idx], False)
            
            def check_line_clear():
                target_waypoint = waypoints[target_idx]
                return _line_obstacle_free(current_waypoint, target_waypoint, obstacle_positions, obstacle_clearance)
            
            def return_false():
                return False
            
            return jp.where(
                idx_in_bounds & target_valid & within_lookahead,
                check_line_clear(),
                False
            )
        
        # Check reachability for different offsets (from far to near)
        # Use fixed-size array
        offsets = jp.arange(FIXED_LOOKAHEAD - 1, -1, -1)  # [9, 8, 7, ..., 0]
        reachable = jax.vmap(check_reachable)(offsets)
        
        # Find furthest reachable waypoint
        has_reachable = jp.any(reachable)
        furthest_offset = jp.where(
            has_reachable,
            FIXED_LOOKAHEAD - 1 - jp.argmax(reachable),  # Convert back to forward offset
            0  # Default to next waypoint
        )
        
        # Calculate next waypoint index
        next_wp_idx = current_wp_idx + furthest_offset + 1
        next_wp_idx = jp.minimum(next_wp_idx, waypoints.shape[0] - 1)
        
        # Check if we're at the end or if we should finish
        at_end = next_wp_idx >= waypoints.shape[0] - 1
        buffer_full = smoothed_idx >= max_smoothed_length - 2
        finished = at_end | buffer_full
        
        return smoothed, next_wp_idx, smoothed_idx + 1, finished
    
    def continue_smoothing(carry):
        _, current_wp_idx, smoothed_idx, finished = carry
        return (~finished) & (smoothed_idx < max_smoothed_length - 1) & (current_wp_idx < waypoints.shape[0] - 1)
    
    # Find first valid waypoint to start with
    has_valid_waypoints = jp.any(valid_mask)
    first_valid_idx = jp.argmax(valid_mask)
    
    def perform_smoothing():
        initial_carry = (smoothed, first_valid_idx, 0, False)
        final_carry = jax.lax.while_loop(continue_smoothing, smooth_step, initial_carry)
        final_smoothed, final_wp_idx, final_smoothed_idx, _ = final_carry
        
        # Always ensure the final valid waypoint (goal) is included
        # Find the last valid waypoint in the original path
        last_valid_idx = waypoints.shape[0] - 1 - jp.argmax(jp.flip(valid_mask))
        last_valid_waypoint = waypoints[last_valid_idx]
        
        # Check if the last waypoint in smoothed path is the goal
        last_smoothed_waypoint = final_smoothed[final_smoothed_idx]
        is_goal_already_included = jp.linalg.norm(last_smoothed_waypoint - last_valid_waypoint) < 0.1
        
        # Add goal waypoint if not already included and we have space
        def add_goal():
            return final_smoothed.at[final_smoothed_idx + 1].set(last_valid_waypoint)
        
        def keep_current():
            return final_smoothed
        
        # Add goal if not already there and we have space in the buffer
        has_space = final_smoothed_idx < max_smoothed_length - 1
        should_add_goal = (~is_goal_already_included) & has_space
        
        final_smoothed = jax.lax.cond(should_add_goal, add_goal, keep_current)
        
        return final_smoothed
    
    def return_original():
        padded = jp.full((max_smoothed_length, 2), -1000.0)
        
        # Copy waypoints element by element to avoid dynamic slicing
        def copy_waypoint(i):
            # Copy waypoint if within bounds of both arrays
            within_source = i < waypoints.shape[0]
            within_target = i < max_smoothed_length
            should_copy = within_source & within_target
            
            return jp.where(
                should_copy,
                waypoints[i],
                jp.array([-1000.0, -1000.0])
            )
        
        # Use vmap to copy all waypoints at once
        max_copy = min(waypoints.shape[0], max_smoothed_length)
        indices = jp.arange(max_copy)
        copied_waypoints = jax.vmap(copy_waypoint)(indices)
        
        return padded.at[:max_copy].set(copied_waypoints)
    
    # Only smooth if we have valid waypoints
    return jax.lax.cond(has_valid_waypoints, perform_smoothing, return_original)


def _line_obstacle_free(
    start: jp.ndarray,
    end: jp.ndarray, 
    obstacle_positions: jp.ndarray,
    clearance: float
) -> bool:
    """
    Check if line segment from start to end is obstacle-free.
    
    Uses point-to-line distance calculation for collision detection.
    
    Args:
        start: Start point [x, y]
        end: End point [x, y]
        obstacle_positions: Obstacle centers (N, 2)
        clearance: Required clearance distance
        
    Returns:
        is_free: True if line segment is collision-free
    """
    # Vector from start to end
    line_vec = end - start
    line_length = jp.linalg.norm(line_vec)
    
    # Handle zero-length line
    is_zero_length = line_length < 1e-6
    
    def check_nonzero_line():
        line_dir = line_vec / line_length
        
        # For each obstacle, compute distance to line segment
        def obstacle_distance(obs_pos):
            # Vector from start to obstacle
            start_to_obs = obs_pos - start
            
            # Project onto line direction
            projection = jp.dot(start_to_obs, line_dir)
            
            # Clamp projection to line segment
            clamped_proj = jp.clip(projection, 0.0, line_length)
            
            # Closest point on line segment
            closest_point = start + clamped_proj * line_dir
            
            # Distance from obstacle to closest point
            return jp.linalg.norm(obs_pos - closest_point)
        
        # Compute distances for all obstacles (including invalid ones)
        distances = jax.vmap(obstacle_distance)(obstacle_positions)
        
        # Check if all valid obstacles are far enough
        # Invalid obstacles at (-1000, -1000) will have large distances
        valid_obstacles = obstacle_positions[:, 0] > -500
        valid_distances = jp.where(valid_obstacles, distances, jp.inf)
        
        min_distance = jp.min(valid_distances)
        return min_distance >= clearance
    
    def check_zero_line():
        # For zero-length line, just check if start point is clear
        distances = jp.linalg.norm(obstacle_positions - start, axis=1)
        valid_obstacles = obstacle_positions[:, 0] > -500
        valid_distances = jp.where(valid_obstacles, distances, jp.inf)
        return jp.min(valid_distances) >= clearance
    
    return jax.lax.cond(is_zero_length, check_zero_line, check_nonzero_line)


# Create JIT-compiled version of the static function
_astar_search_jax_jit = jax.jit(_astar_search_jax_static, static_argnames=['max_iterations', 'grid_width', 'grid_height'])


