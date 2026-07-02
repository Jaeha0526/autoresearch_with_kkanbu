"""
Reward computation utilities for offline RL from demonstrations.

The existing HDF5 datasets contain (observations, actions) but not rewards.
This module provides functions to compute rewards from observations:

1. Sparse goal-reaching rewards
2. Dense distance-based rewards (progress toward goal)
3. Collision penalty (from LIDAR readings)
4. Combined rewards (for velocity mode)
5. Path-following rewards (for trajectory mode) - RECOMMENDED

Observation format V3 (66D):
- normalized_distance: [0] clip(dist / reference_distance, 0, 1)  (0=close, 1=far)
- heading_to_goal: [1] angle difference between robot heading and goal direction
- lidar_scans: [2:66] 64 distance readings

Observation format V5 (66 + k*3 D, k = action_history_len >= 0):
- V3 fields [0:66]
- action_history: [66:66+k*3] last k actions × 3 dims (raw, post-fix)
  default k=3 → 75D; k=0 → 66D (same layout as V3)

Trajectory format (20D):
- waypoints: [x1, y1, x2, y2, ..., x10, y10] in robot-relative frame
"""

from typing import Callable, Optional, Union
import numpy as np


def _extract_distances(
    observations: np.ndarray,
    obs_format: str = "v5",
    reference_distance: float = 42.4264,
) -> np.ndarray:
    """
    Extract goal distances in meters from observations (V3 or V5 format).

    V3 (66D): obs[0] = clip(dist / reference_distance, 0, 1)  (0=close, 1=far)
    V5 (75D): obs[0] = clip(dist / reference_distance, 0, 1)  (V3-style; default
              reference_distance for 30x30 room is sqrt(2)*30 ≈ 42.4264)

    Args:
        observations: Observations array (N, obs_dim)
        obs_format: "v3" or "v5"
        reference_distance: D0 for distance denormalization (default 42.4264 = 30x30 diagonal)

    Returns:
        distances: Goal distances in meters (N,)
    """
    if obs_format not in ("v3", "v5"):
        raise ValueError(f"Unsupported obs_format {obs_format!r}; only 'v3' and 'v5' are supported.")
    # V3/V5: obs[0] = clip(distance / reference_distance, 0, 1)
    return reference_distance * observations[:, 0]


def sparse_goal_reward(
    observations: np.ndarray,
    actions: np.ndarray,
    next_observations: np.ndarray,
    dones: np.ndarray,
    goal_threshold: float = 0.5,
    goal_tolerance: float = 0.01,
    success_reward: float = 10.0,
    obs_format: str = "v5",
    reference_distance: float = 42.4264,
) -> np.ndarray:
    """
    Sparse goal-reaching reward.

    Returns success_reward when robot reaches goal (distance <= threshold + tolerance).
    Zero otherwise.

    Args:
        observations: Current observations (N, obs_dim)
        actions: Actions taken (N, action_dim)
        next_observations: Next observations (N, obs_dim)
        dones: Done flags (N,)
        goal_threshold: Distance threshold for goal reaching (meters)
        goal_tolerance: Additional tolerance for near-goal episodes (meters)
        success_reward: Reward for reaching goal
        obs_format: "v3" or "v5"
        reference_distance: D0 for distance decoding (default 42.4264 = 30x30 diagonal)

    Returns:
        rewards: Sparse rewards (N,)
    """
    distances = _extract_distances(
        next_observations, obs_format, reference_distance
    )

    # Use threshold + tolerance to catch near-goal episodes
    # Episodes may end at 0.5003m, 0.5008m due to simulation stepping
    effective_threshold = goal_threshold + goal_tolerance
    rewards = np.where(distances <= effective_threshold, success_reward, 0.0)

    return rewards


def dense_distance_reward(
    observations: np.ndarray,
    actions: np.ndarray,
    next_observations: np.ndarray,
    dones: np.ndarray,
    scale: float = 1.0,
    obs_format: str = "v5",
    reference_distance: float = 42.4264,
) -> np.ndarray:
    """
    Dense distance-based reward (progress shaping).

    Reward = scale * (prev_distance - curr_distance)
    Positive when approaching goal, negative when moving away.

    Args:
        observations: Current observations (N, obs_dim)
        actions: Actions taken (N, action_dim)
        next_observations: Next observations (N, obs_dim)
        dones: Done flags (N,)
        scale: Scaling factor for reward magnitude
        obs_format: "v3" or "v5"
        reference_distance: D0 for distance decoding (default 42.4264 = 30x30 diagonal)

    Returns:
        rewards: Dense rewards (N,)
    """
    prev_distances = _extract_distances(
        observations, obs_format, reference_distance
    )
    curr_distances = _extract_distances(
        next_observations, obs_format, reference_distance
    )

    # Progress reward: positive for getting closer
    rewards = scale * (prev_distances - curr_distances)

    return rewards


def collision_penalty(
    observations: np.ndarray,
    actions: np.ndarray,
    next_observations: np.ndarray,
    dones: np.ndarray,
    lidar_threshold: float = 0.95,
    penalty: float = 0.0,  # DISABLED: Expert demos are success-only, no collisions to learn from
    lidar_start_idx: int = 2,
    lidar_end_idx: int = 66,
    obs_format: str = "v5",
) -> np.ndarray:
    """
    Collision penalty based on LIDAR readings.

    Returns negative reward when any LIDAR reading exceeds threshold
    (indicating very close obstacle, likely collision).

    LIDAR format (from lidar_simulation.py):
    - normalized = 1.0 - (distance / max_range)
    - 0.0 = obstacle at max_range (far, no obstacle nearby)
    - 1.0 = obstacle at 0m (collision)

    NOTE: Collision penalty is DISABLED by default (penalty=0.0) because:
    1. Expert demonstrations are SUCCESS-ONLY (no collision states to learn from)
    2. Using collision penalty with such data provides no learning signal

    To enable, set penalty=-1.0 and adjust lidar_threshold:
    - 0.95 = obstacle within 5% of max_range (0.5m if max_range=10m)
    - 0.90 = obstacle within 10% of max_range (1.0m if max_range=10m)

    Args:
        observations: Current observations (N, obs_dim)
        actions: Actions taken (N, action_dim)
        next_observations: Next observations (N, obs_dim)
        dones: Done flags (N,)
        lidar_threshold: Collision threshold in normalized units [0, 1].
                        Higher value = stricter (only very close = collision).
                        Default 0.95 = obstacle within 0.5m (if max_range=10m).
        penalty: Negative reward for collision (default 0.0 = disabled)
        lidar_start_idx: Start index of LIDAR readings in observation (V3/V5 default: 2)
        lidar_end_idx: End index of LIDAR readings in observation (V3/V5 default: 66)
        obs_format: "v3" or "v5"

    Returns:
        rewards: Collision penalty (N,)
    """
    # Extract LIDAR readings from next observation
    lidar_readings = next_observations[:, lidar_start_idx:lidar_end_idx]

    # POLARITY (empirically verified on V5 data): 1.0 = ray clear / max range,
    # values near 0 = obstacle very close. So the closest obstacle is min(lidar),
    # and a (near-)collision is when min(lidar) < a SMALL threshold. The previous
    # `max(lidar) > threshold` was inverted and fired on essentially every step
    # (some ray is always clear), making the penalty useless.
    min_lidar = np.min(lidar_readings, axis=1)
    collision = min_lidar < lidar_threshold

    # Apply penalty for near-collision states
    rewards = np.where(collision, penalty, 0.0)

    return rewards


def combined_reward(
    observations: np.ndarray,
    actions: np.ndarray,
    next_observations: np.ndarray,
    dones: np.ndarray,
    # Sparse goal reward params
    goal_threshold: float = 0.5,
    goal_tolerance: float = 0.01,
    success_reward: float = 10.0,
    # Dense distance reward params.
    # Boosted 0.5 -> 2.0: stronger goal-progress drive to fight the over-caution
    # timeouts (A5: 49% timeout). Makes "commit to the goal" the dominant signal.
    distance_scale: float = 2.0,
    # Collision penalty params (ENABLED for mixed-quality data). Polarity: 1.0 =
    # clear, ~0 = obstacle touching. Near-collision = min(lidar) < threshold.
    # Softened -10 -> -3: avoid the over-caution that traded collisions for
    # timeouts (A2 reckless 70% coll / A5 timid 49% timeout -> aim for balance).
    lidar_threshold: float = 0.08,
    collision_penalty_value: float = -3.0,
    # Per-step living cost: makes timing out / stalling actively expensive
    # (-0.02 x up to 3000 steps), so the value function favors committing to the
    # goal over the "safe" stall. Targets the ~50% timeout plateau.
    step_penalty: float = 0.02,
    # Common params
    lidar_start_idx: int = 2,
    lidar_end_idx: int = 66,
    obs_format: str = "v5",
    reference_distance: float = 42.4264,
) -> np.ndarray:
    """
    Combined reward: sparse goal + dense distance + collision penalty.

    Args:
        observations: Current observations (N, obs_dim)
        actions: Actions taken (N, action_dim)
        next_observations: Next observations (N, obs_dim)
        dones: Done flags (N,)
        goal_threshold: Distance threshold for goal reaching (meters)
        goal_tolerance: Additional tolerance for near-goal episodes (meters)
        success_reward: Reward for reaching goal
        distance_scale: Scaling for dense progress reward
        lidar_threshold: Collision threshold [0, 1]. Higher = stricter.
        collision_penalty_value: Negative reward for collision (0.0 = disabled)
        lidar_start_idx: Start index of LIDAR readings (V3/V5 default: 2)
        lidar_end_idx: End index of LIDAR readings (V3/V5 default: 66)
        obs_format: "v3" or "v5"
        reference_distance: D0 for distance decoding (default 42.4264 = 30x30 diagonal)

    Returns:
        rewards: Combined rewards (N,)
    """
    # Compute individual reward components
    sparse = sparse_goal_reward(
        observations, actions, next_observations, dones,
        goal_threshold=goal_threshold,
        goal_tolerance=goal_tolerance,
        success_reward=success_reward,
        obs_format=obs_format,
        reference_distance=reference_distance,
    )

    dense = dense_distance_reward(
        observations, actions, next_observations, dones,
        scale=distance_scale,
        obs_format=obs_format,
        reference_distance=reference_distance,
    )

    collision = collision_penalty(
        observations, actions, next_observations, dones,
        lidar_threshold=lidar_threshold,
        penalty=collision_penalty_value,
        lidar_start_idx=lidar_start_idx,
        lidar_end_idx=lidar_end_idx,
        obs_format=obs_format,
    )

    # Sum all components (minus a constant per-step living cost)
    rewards = sparse + dense + collision - step_penalty

    return rewards


def path_following_reward(
    observations: np.ndarray,
    actions: np.ndarray,
    next_observations: np.ndarray,
    dones: np.ndarray,
    trajectories: np.ndarray,
    # Path proximity params - scale=5.0 makes proximity dominant over progress
    proximity_scale: float = 5.0,
    waypoint_index: int = 0,
    # Goal reaching params
    goal_threshold: float = 0.5,
    goal_tolerance: float = 0.01,
    success_reward: float = 10.0,
    distance_scale: float = 0.5,
    # Common params
    obs_format: str = "v5",
    reference_distance: float = 42.4264,
) -> np.ndarray:
    """
    Path-following reward for offline RL on A* trajectory data.

    This reward encourages the agent to:
    1. Stay close to trajectory waypoints (path proximity)
    2. Make progress toward the goal (dense distance)
    3. Reach the goal (sparse reward)

    NOTE: No collision penalty - expert demonstrations are SUCCESS-ONLY,
    so there are no collision states to learn from. LIDAR data with 0 values
    indicates "no obstacle" (ray reaches max range), not collision.

    Args:
        observations: Current observations (N, obs_dim)
        actions: Velocity actions (N, 3) - not used but required for interface
        next_observations: Next observations (N, obs_dim)
        dones: Done flags (N,)
        trajectories: Trajectory waypoints (N, 2*H) in robot-relative frame
        proximity_scale: Scaling for path proximity reward (higher = stronger path following)
            - Default 5.0 makes proximity dominant over progress reward (~0.5/step)
            - At waypoint: reward = 5.0 * exp(0) = 5.0
            - At 0.5m off path: reward = 5.0 * exp(-0.5) = 3.0
            - At 2.0m off path: reward = 5.0 * exp(-2.0) = 0.7
        waypoint_index: Which waypoint to use for proximity (0=first)
        goal_threshold: Distance for goal reaching (meters)
        goal_tolerance: Additional tolerance for near-goal episodes (meters, default 1cm)
        success_reward: Reward for reaching goal
        distance_scale: Scale for dense progress reward
        obs_format: "v3" or "v5"
        reference_distance: D0 for distance decoding (default 42.4264 = 30x30 diagonal)

    Returns:
        rewards: Combined path-following rewards (N,)
    """
    # ========== 1. Path Proximity Reward ==========
    # Encourage staying close to trajectory waypoint
    # In robot-relative frame, distance to waypoint = sqrt(dx^2 + dy^2)
    idx = waypoint_index * 2
    dx = trajectories[:, idx]
    dy = trajectories[:, idx + 1]
    dist_to_waypoint = np.sqrt(dx**2 + dy**2)

    # Small positive reward for being close to waypoint
    # Using exp(-dist) gives reward in [0, 1] that peaks when on path
    proximity_reward = proximity_scale * np.exp(-dist_to_waypoint)

    # ========== 2. Goal Progress Reward ==========
    prev_distances = _extract_distances(
        observations, obs_format, reference_distance
    )
    curr_distances = _extract_distances(
        next_observations, obs_format, reference_distance
    )

    # Progress reward: positive for getting closer
    progress_reward = distance_scale * (prev_distances - curr_distances)

    # ========== 3. Sparse Goal Reward ==========
    # Use threshold + tolerance to catch near-goal episodes
    # Episodes may end at 0.5003m, 0.5008m due to simulation stepping
    effective_threshold = goal_threshold + goal_tolerance
    sparse_reward = np.where(curr_distances <= effective_threshold, success_reward, 0.0)

    # ========== Combine ==========
    rewards = proximity_reward + progress_reward + sparse_reward

    return rewards


def create_reward_fn(
    reward_type: str = "combined",
    **kwargs
) -> Callable:
    """
    Factory function to create reward computation function.

    Args:
        reward_type: One of "sparse", "dense", "collision", "combined", "path_following"
        **kwargs: Additional arguments passed to reward function

    Returns:
        reward_fn: Callable that computes rewards from transitions
            - For standard types: fn(obs, actions, next_obs, dones) -> rewards
            - For path_following: fn(obs, actions, next_obs, dones, trajectories) -> rewards

    Example:
        >>> reward_fn = create_reward_fn("combined", success_reward=20.0)
        >>> rewards = reward_fn(obs, actions, next_obs, dones)

        >>> # Path following mode (for trajectory datasets)
        >>> reward_fn = create_reward_fn("path_following", proximity_scale=5.0)
        >>> rewards = reward_fn(obs, actions, next_obs, dones, trajectories)
    """
    # Standard reward functions (4 args)
    standard_reward_functions = {
        "sparse": sparse_goal_reward,
        "dense": dense_distance_reward,
        "collision": collision_penalty,
        "combined": combined_reward,
    }

    # Trajectory reward function (5 args, includes trajectories)
    trajectory_reward_functions = {
        "path_following": path_following_reward,
    }

    all_types = list(standard_reward_functions.keys()) + list(trajectory_reward_functions.keys())

    if reward_type in standard_reward_functions:
        base_fn = standard_reward_functions[reward_type]

        def reward_fn(observations, actions, next_observations, dones, trajectories=None):
            # Ignore trajectories for standard reward functions
            return base_fn(observations, actions, next_observations, dones, **kwargs)

        return reward_fn

    elif reward_type in trajectory_reward_functions:
        base_fn = trajectory_reward_functions[reward_type]

        def reward_fn(observations, actions, next_observations, dones, trajectories=None):
            if trajectories is None:
                raise ValueError(f"Reward type '{reward_type}' requires trajectories, but none provided.")
            return base_fn(observations, actions, next_observations, dones, trajectories, **kwargs)

        return reward_fn

    else:
        raise ValueError(f"Unknown reward type: {reward_type}. "
                        f"Choose from: {all_types}")


def compute_returns(
    rewards: np.ndarray,
    dones: np.ndarray,
    discount: float = 0.99,
) -> np.ndarray:
    """
    Compute discounted returns for each transition (backward pass).

    G_t = r_t + gamma * G_{t+1} * (1 - done_t)

    Args:
        rewards: Rewards for each transition (N,)
        dones: Done flags (N,)
        discount: Discount factor gamma

    Returns:
        returns: Discounted returns (N,)
    """
    n = len(rewards)
    returns = np.zeros(n, dtype=np.float32)

    # Backward pass
    G = 0.0
    for t in reversed(range(n)):
        G = rewards[t] + discount * G * (1 - dones[t])
        returns[t] = G

    return returns


def normalize_rewards(
    rewards: np.ndarray,
    mean: Optional[float] = None,
    std: Optional[float] = None,
) -> np.ndarray:
    """
    Normalize rewards to zero mean and unit variance.

    Args:
        rewards: Raw rewards (N,)
        mean: Optional mean (computed from data if not provided)
        std: Optional std (computed from data if not provided)

    Returns:
        normalized_rewards: (N,)
    """
    if mean is None:
        mean = np.mean(rewards)
    if std is None:
        std = np.std(rewards) + 1e-8

    return (rewards - mean) / std
