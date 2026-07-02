"""
Student Policy Network for Privileged Imitation Learning (PIL).

This network learns to map observations to expert actions via behavioral cloning.
The expert (Pure Pursuit) has access to privileged information (perfect state),
while the student only sees noisy observations from the environment.

Architecture:
    - Input: 6D observation (goal_direction, distance, robot_pos, heading)
    - Hidden: 256 → 128 → 64 neurons (Swish activation)
    - Output: 3D action [vx, vy, vyaw] (Tanh + scaling to match expert ranges)
        - vx: [0, 1.5] m/s
        - vy: [-0.6, 0.6] m/s
        - vyaw: [-1.2, 1.2] rad/s

The student network is intentionally larger than the RL policy (128, 128) to provide
sufficient capacity for learning from diverse expert demonstrations in supervised learning.
"""

from typing import Tuple
from flax import linen as nn
import jax
import jax.numpy as jnp


def infer_attention_obs_layout(
    obs_dim: int,
    obs_format: str = "v5",
    num_lidar_beams: int = 64,
) -> Tuple[int, int, int]:
    """Infer the LIDAR-attention obs split: (goal_dim, num_lidar_beams, action_history_dim).

    The attention feature extractor carves the observation by fixed position:
    ``[goal(goal_dim), lidar(num_lidar_beams), action_history(k*3)]``. R5's V3/V5
    observations use a 2D goal (distance, heading); the action-history block is
    whatever trails the goal+lidar block, i.e. ``k*3`` dims for k previous actions.

    Keying off ``obs_format`` (not ``obs_dim``) is deliberate: a V5 k=1 obs is
    ``2 + 64 + 3 = 69D``, which collides with the legacy "V2" layout (goal 5 +
    lidar 64 = 69D). The old per-trainer obs_dim ladder mapped 69D -> goal_dim=5,
    mis-slicing LIDAR as obs[5:69] and dropping the history. Here goal_dim is
    always 2 for the supported v3/v5 formats, so the history is sized correctly
    for any k and the attention net actually consumes it.
    """
    goal_dim = 2  # V3/V5 standard goal encoding (distance, heading)
    action_history_dim = max(0, obs_dim - goal_dim - num_lidar_beams)
    return goal_dim, num_lidar_beams, action_history_dim


class StudentPolicyNetwork(nn.Module):
    """
    Student policy network for behavioral cloning from expert demonstrations.

    Attributes:
        hidden_layer_sizes: Tuple of hidden layer sizes (default: (256, 128, 64))
        action_size: Dimension of action space (default: 3 for vx, vy, vyaw)
        scale_outputs: Whether to scale tanh outputs to match expert action ranges
        action_scales: Scaling factors for each action dimension (multiplier)
        action_offsets: Offset to add after scaling (for asymmetric ranges like vx)
    """
    hidden_layer_sizes: Tuple[int, ...] = (256, 128, 64)
    action_size: int = 3
    scale_outputs: bool = True  # Default to True to match expert action ranges
    action_scales: Tuple[float, ...] = (0.75, 0.6, 1.2)  # [vx, vy, vyaw]
    action_offsets: Tuple[float, ...] = (0.75, 0.0, 0.0)  # [vx, vy, vyaw]

    @nn.compact
    def __call__(self, observations: jnp.ndarray) -> jnp.ndarray:
        """
        Forward pass through the student policy network.

        Args:
            observations: Batch of observations with shape (batch_size, 6)
                - goal_direction: [2D] unit vector toward goal
                - normalized_distance: [1D] distance to goal / room_diagonal
                - robot_pos: [2D] robot position [x, y]
                - robot_heading: [1D] robot yaw angle

        Returns:
            actions: Batch of actions with shape (batch_size, 3)
                - vx: forward velocity command [0, 1.5] m/s
                - vy: lateral velocity command [-0.6, 0.6] m/s
                - vyaw: angular velocity command [-1.2, 1.2] rad/s
                All outputs are bounded and scaled to match expert action ranges.
        """
        x = observations

        # Hidden layers with Swish activation
        for size in self.hidden_layer_sizes:
            x = nn.Dense(size)(x)
            x = nn.swish(x)

        # Output layer with Tanh activation for bounded actions
        actions = nn.Dense(self.action_size)(x)
        actions = nn.tanh(actions)  # Bound to [-1, 1]

        # Optional scaling to match expert action ranges
        if self.scale_outputs:
            # Scale from [-1, 1] to expert ranges:
            # vx: [-1, 1] → [0, 1.5]  (scale=0.75, offset=0.75)
            # vy: [-1, 1] → [-0.6, 0.6]  (scale=0.6, offset=0.0)
            # vyaw: [-1, 1] → [-1.2, 1.2]  (scale=1.2, offset=0.0)
            scales = jnp.array(self.action_scales)
            offsets = jnp.array(self.action_offsets)
            actions = actions * scales + offsets

        return actions


def create_student_policy(
    key: jax.Array,
    obs_size: int = 6,
    action_size: int = 3,
    hidden_sizes: Tuple[int, ...] = (256, 128, 64)
) -> Tuple[StudentPolicyNetwork, dict]:
    """
    Factory function to create and initialize a student policy network.

    Args:
        key: JAX random key for parameter initialization
        obs_size: Size of observation space (default: 6)
        action_size: Size of action space (default: 3)
        hidden_sizes: Tuple of hidden layer sizes (default: (256, 128, 64))

    Returns:
        network: Initialized StudentPolicyNetwork module
        params: Initialized network parameters (Flax PyTree)

    Example:
        >>> key = jax.random.PRNGKey(0)
        >>> network, params = create_student_policy(key)
        >>> obs = jnp.zeros((32, 6))  # Batch of 32 observations
        >>> actions = network.apply(params, obs)
        >>> actions.shape
        (32, 3)
    """
    network = StudentPolicyNetwork(
        hidden_layer_sizes=hidden_sizes,
        action_size=action_size
    )

    # Initialize parameters with dummy input
    dummy_obs = jnp.zeros((1, obs_size))
    params = network.init(key, dummy_obs)

    return network, params


class TrajectoryPolicyNetwork(nn.Module):
    """
    Trajectory prediction network for behavioral cloning.

    Similar to StudentPolicyNetwork, but outputs a sequence of future waypoints
    instead of velocity commands. The waypoints are in robot-relative frame.

    Attributes:
        hidden_layer_sizes: Tuple of hidden layer sizes (default: (256, 128, 64))
        trajectory_horizon: Number of waypoints to predict (default: 10)
        scale_outputs: Whether to scale tanh outputs to reasonable trajectory ranges
        trajectory_scale: Max distance for waypoints in meters (default: 5.0)
    """
    hidden_layer_sizes: Tuple[int, ...] = (256, 128, 64)
    trajectory_horizon: int = 10
    scale_outputs: bool = True
    trajectory_scale: float = 5.0  # Max waypoint distance in meters

    @nn.compact
    def __call__(self, observations: jnp.ndarray) -> jnp.ndarray:
        """
        Forward pass through the trajectory prediction network.

        Args:
            observations: Batch of observations with shape (batch_size, obs_dim)
                - For forest navigation: 70D (6D base + 64D LIDAR)
                - goal_direction: [2D] unit vector toward goal
                - normalized_distance: [1D] distance to goal / room_diagonal
                - robot_pos: [2D] robot position [x, y]
                - robot_heading: [1D] robot yaw angle
                - lidar_scans: [64D] distance readings

        Returns:
            trajectories: Batch of trajectory waypoints with shape (batch_size, 2*H)
                - Format: [x1, y1, x2, y2, ..., xH, yH]
                - Coordinates are in robot-relative frame (forward = +x, left = +y)
                - Scaled to approximately [-trajectory_scale, trajectory_scale] meters
        """
        x = observations

        # Hidden layers with Swish activation
        for size in self.hidden_layer_sizes:
            x = nn.Dense(size)(x)
            x = nn.swish(x)

        # Output layer: 2*H waypoint coordinates
        trajectory_dim = 2 * self.trajectory_horizon
        trajectories = nn.Dense(trajectory_dim)(x)
        trajectories = nn.tanh(trajectories)  # Bound to [-1, 1]

        # Scale to reasonable trajectory ranges
        if self.scale_outputs:
            # Scale from [-1, 1] to approximately [-trajectory_scale, trajectory_scale] meters
            trajectories = trajectories * self.trajectory_scale

        return trajectories


def create_trajectory_policy(
    key: jax.Array,
    obs_size: int = 70,
    trajectory_horizon: int = 10,
    hidden_sizes: Tuple[int, ...] = (256, 128, 64),
    trajectory_scale: float = 5.0
) -> Tuple[TrajectoryPolicyNetwork, dict]:
    """
    Factory function to create and initialize a trajectory prediction network.

    Args:
        key: JAX random key for parameter initialization
        obs_size: Size of observation space (default: 70 for forest env)
        trajectory_horizon: Number of waypoints to predict (default: 10)
        hidden_sizes: Tuple of hidden layer sizes (default: (256, 128, 64))
        trajectory_scale: Max waypoint distance in meters (default: 5.0)

    Returns:
        network: Initialized TrajectoryPolicyNetwork module
        params: Initialized network parameters (Flax PyTree)

    Example:
        >>> key = jax.random.PRNGKey(0)
        >>> network, params = create_trajectory_policy(key, trajectory_horizon=10)
        >>> obs = jnp.zeros((32, 70))  # Batch of 32 forest observations
        >>> trajectories = network.apply(params, obs)
        >>> trajectories.shape
        (32, 20)  # 10 waypoints * 2 coordinates
    """
    network = TrajectoryPolicyNetwork(
        hidden_layer_sizes=hidden_sizes,
        trajectory_horizon=trajectory_horizon,
        trajectory_scale=trajectory_scale
    )

    # Initialize parameters with dummy input
    dummy_obs = jnp.zeros((1, obs_size))
    params = network.init(key, dummy_obs)

    return network, params


def get_num_parameters(params: dict) -> int:
    """
    Count the total number of parameters in the network.

    Args:
        params: Flax parameters PyTree

    Returns:
        Total number of trainable parameters

    Example:
        >>> key = jax.random.PRNGKey(0)
        >>> _, params = create_student_policy(key)
        >>> num_params = get_num_parameters(params)
        >>> print(f"Student network has {num_params:,} parameters")
    """
    return sum(p.size for p in jax.tree_util.tree_leaves(params))


class LIDARAttentionFeatureExtractor(nn.Module):
    """
    Shared LIDAR attention feature extractor for goal-conditioned navigation.

    Splits observations into goal features and LIDAR beams, processes them through
    separate branches, and returns a fused feature vector. This module is shared
    between trajectory prediction (LIDARAttentionTrajectoryNetwork), velocity
    control (LIDARAttentionControlNetwork), and IQL networks.

    Architecture:
        Goal Branch:  [goal features] -> MLP -> goal_features (goal_hidden_sizes[-1])
        LIDAR Branch: [lidar(64)] -> Positional Embedding + Self-Attention -> Weighted Pooling
                      -> lidar_features (lidar_hidden_size) + attention_weights (num_lidar_beams)
        Output:       concatenation of [goal_features, lidar_features, attention_weights]

    Supports multiple observation formats:
        - V1 (70D): [goal_dir(2), dist(1), robot_pos(2), heading(1), lidar(64)] - goal_dim=6
        - V2 (69D): [goal_dir(2), dist_near(1), dist_far(1), heading(1), lidar(64)] - goal_dim=5
        - V3 (66D): [goal_distance(1), heading_to_goal(1), lidar(64)] - goal_dim=2

    Attributes:
        goal_dim: Number of goal-related features (6 for V1, 5 for V2, 2 for V3)
        num_lidar_beams: Number of LIDAR beams (default 64)
        goal_hidden_sizes: Hidden layer sizes for goal processing branch
        lidar_hidden_size: Hidden size for LIDAR processing
        num_attention_heads: Number of attention heads for self-attention
    """
    goal_dim: int = 5
    num_lidar_beams: int = 64
    goal_hidden_sizes: Tuple[int, ...] = (64, 64)
    lidar_hidden_size: int = 64
    num_attention_heads: int = 4
    normalize_pooling: bool = True
    action_history_dim: int = 0  # K*3 for K previous commands; 0 = disabled
    action_history_hidden: int = 32  # Hidden size for action history branch

    @nn.compact
    def __call__(self, observations: jnp.ndarray) -> jnp.ndarray:
        """
        Extract fused goal + LIDAR attention features from observations.

        Args:
            observations: Batched observations with shape (batch_size, obs_dim).
                obs_dim = goal_dim + num_lidar_beams [+ action_history_dim]
                Caller is responsible for adding batch dimension if needed.

        Returns:
            fused: Feature vector with shape
                (batch_size, goal_hidden_sizes[-1] + lidar_hidden_size + num_lidar_beams [+ action_history_hidden])
        """
        batch_size = observations.shape[0]

        # Split observations into goal features, LIDAR, and optional action history
        goal_features = observations[:, :self.goal_dim]
        lidar = observations[:, self.goal_dim:self.goal_dim + self.num_lidar_beams]

        # === Goal Branch ===
        x_goal = goal_features
        for hidden_size in self.goal_hidden_sizes:
            x_goal = nn.Dense(hidden_size)(x_goal)
            x_goal = nn.relu(x_goal)

        # === LIDAR Branch with Attention ===
        lidar_2d = lidar[:, :, None]  # (batch, num_beams, 1 feature)

        # Positional embeddings for each beam
        beam_indices = jnp.arange(self.num_lidar_beams).reshape(1, self.num_lidar_beams, 1)
        beam_indices = jnp.broadcast_to(beam_indices, (batch_size, self.num_lidar_beams, 1))
        beam_positions = beam_indices / float(self.num_lidar_beams)

        # Project LIDAR values and positions to hidden size
        lidar_proj = nn.Dense(self.lidar_hidden_size, name='lidar_proj')(lidar_2d)
        pos_proj = nn.Dense(self.lidar_hidden_size, name='pos_proj')(beam_positions)

        # Combine LIDAR values with positional embeddings
        lidar_embedded = lidar_proj + pos_proj  # (batch, num_beams, hidden)

        # Self-attention over beams
        lidar_attended = nn.SelfAttention(
            num_heads=self.num_attention_heads,
            qkv_features=self.lidar_hidden_size,
            deterministic=True,
            name='lidar_attention'
        )(lidar_embedded)

        # Attention weights for interpretability and weighted pooling
        attention_weights = nn.sigmoid(nn.Dense(1, name='attn_weights')(lidar_attended))
        attention_weights = attention_weights.squeeze(-1)  # (batch, num_beams)

        # Pool attended LIDAR features using learned weights
        weighted_lidar = lidar_attended * attention_weights[:, :, None]
        if self.normalize_pooling:
            # Weighted mean: normalize by sum of weights to prevent magnitude explosion
            x_lidar = weighted_lidar.sum(axis=1) / (attention_weights.sum(axis=1, keepdims=True) + 1e-8)
        else:
            x_lidar = weighted_lidar.sum(axis=1)  # (batch, hidden)

        # Additional projection
        x_lidar = nn.Dense(self.lidar_hidden_size, name='lidar_out')(x_lidar)
        x_lidar = nn.relu(x_lidar)

        # === Action History Branch (optional) ===
        if self.action_history_dim > 0:
            history_start = self.goal_dim + self.num_lidar_beams
            action_history = observations[:, history_start:history_start + self.action_history_dim]
            x_history = nn.Dense(self.action_history_hidden, name='history_proj')(action_history)
            x_history = nn.relu(x_history)

        # Concatenate goal features, LIDAR features, attention weights, and optional history
        if self.action_history_dim > 0:
            fused = jnp.concatenate([x_goal, x_lidar, attention_weights, x_history], axis=-1)
        else:
            fused = jnp.concatenate([x_goal, x_lidar, attention_weights], axis=-1)

        return fused

    def get_output_dim(self) -> int:
        """Return the dimension of the fused output vector."""
        base = self.goal_hidden_sizes[-1] + self.lidar_hidden_size + self.num_lidar_beams
        if self.action_history_dim > 0:
            return base + self.action_history_hidden
        return base


class LIDARAttentionControlNetwork(nn.Module):
    """
    Velocity control network with LIDAR attention feature extraction.

    Uses the shared LIDARAttentionFeatureExtractor to process goal and LIDAR inputs,
    then maps fused features through a fusion MLP to 3D velocity commands [vx, vy, vyaw].

    This is the attention-based counterpart to StudentPolicyNetwork for PIL Control.

    Architecture:
        Feature Extractor: observations -> [goal_features, lidar_features, attention_weights]
        Fusion MLP:        fused_features -> hidden layers -> 3D velocity [vx, vy, vyaw]

    Attributes:
        goal_dim: Number of goal-related features (6 for V1, 5 for V2, 2 for V3)
        num_lidar_beams: Number of LIDAR beams (default 64)
        goal_hidden_sizes: Hidden layer sizes for goal processing branch
        lidar_hidden_size: Hidden size for LIDAR processing
        num_attention_heads: Number of attention heads for self-attention
        fusion_hidden_sizes: Hidden layer sizes for fusion network
        action_size: Dimension of action space (default: 3 for vx, vy, vyaw)
        scale_outputs: Whether to scale tanh outputs to match expert action ranges
        action_scales: Scaling factors for each action dimension
        action_offsets: Offset to add after scaling (for asymmetric ranges like vx)
    """
    goal_dim: int = 6  # V1 default: [goal_dir(2), dist(1), robot_pos(2), heading(1)]
    num_lidar_beams: int = 64
    goal_hidden_sizes: Tuple[int, ...] = (64, 64)
    lidar_hidden_size: int = 64
    num_attention_heads: int = 4
    fusion_hidden_sizes: Tuple[int, ...] = (256, 128)
    action_size: int = 3
    scale_outputs: bool = True
    action_scales: Tuple[float, ...] = (0.75, 0.6, 1.2)
    action_offsets: Tuple[float, ...] = (0.75, 0.0, 0.0)
    normalize_pooling: bool = True
    action_history_dim: int = 0  # K*3 for K previous commands; 0 = disabled

    @nn.compact
    def __call__(self, observations: jnp.ndarray) -> jnp.ndarray:
        """
        Forward pass through the LIDAR attention control network.

        Args:
            observations: Observations with shape (batch_size, obs_dim) or (obs_dim,)

        Returns:
            actions: Velocity commands with shape (batch_size, 3) or (3,)
                - vx: forward velocity [0, 1.5] m/s
                - vy: lateral velocity [-0.6, 0.6] m/s
                - vyaw: angular velocity [-1.2, 1.2] rad/s
        """
        # Handle both batched and unbatched inputs
        input_is_batched = observations.ndim == 2
        if not input_is_batched:
            observations = observations[None, :]

        # Shared feature extraction
        fused = LIDARAttentionFeatureExtractor(
            goal_dim=self.goal_dim,
            num_lidar_beams=self.num_lidar_beams,
            goal_hidden_sizes=self.goal_hidden_sizes,
            lidar_hidden_size=self.lidar_hidden_size,
            num_attention_heads=self.num_attention_heads,
            normalize_pooling=self.normalize_pooling,
            action_history_dim=self.action_history_dim,
            name='feature_extractor',
        )(observations)

        # Fusion MLP
        x = fused
        for i, hidden_size in enumerate(self.fusion_hidden_sizes):
            x = nn.Dense(hidden_size, name=f'fusion_{i}')(x)
            x = nn.relu(x)

        # Output velocity commands
        actions = nn.Dense(self.action_size, name='action_out')(x)
        actions = nn.tanh(actions)

        # Scale to match expert action ranges
        if self.scale_outputs:
            scales = jnp.array(self.action_scales)
            offsets = jnp.array(self.action_offsets)
            actions = actions * scales + offsets

        if not input_is_batched:
            actions = actions[0]

        return actions


class LIDARAttentionTrajectoryNetwork(nn.Module):
    """
    Trajectory prediction network with LIDAR attention feature extraction.

    Uses the shared LIDARAttentionFeatureExtractor to process goal and LIDAR inputs,
    then maps fused features through a fusion MLP to future trajectory waypoints.

    Architecture:
        Feature Extractor: observations -> [goal_features, lidar_features, attention_weights]
        Fusion MLP:        fused_features -> hidden layers -> trajectory (2*H waypoints)

    Supports multiple observation formats:
        - V2 (69D): [goal_dir(2), dist_near(1), dist_far(1), heading(1), lidar(64)] - goal_dim=5
        - V3 (66D): [goal_distance(1), heading_to_goal(1), lidar(64)] - goal_dim=2

    Attributes:
        goal_dim: Number of goal-related features (5 for V2, 2 for V3)
        num_lidar_beams: Number of LIDAR beams (default 64)
        goal_hidden_sizes: Hidden layer sizes for goal processing branch
        lidar_hidden_size: Hidden size for LIDAR processing
        num_attention_heads: Number of attention heads for self-attention
        fusion_hidden_sizes: Hidden layer sizes for fusion network
        trajectory_horizon: Number of waypoints to predict
        trajectory_scale: Max distance for waypoints in meters
    """
    goal_dim: int = 5  # V2 default: [goal_dir(2), dist_near(1), dist_far(1), heading(1)]
    num_lidar_beams: int = 64
    goal_hidden_sizes: Tuple[int, ...] = (64, 64)
    lidar_hidden_size: int = 64
    num_attention_heads: int = 4
    fusion_hidden_sizes: Tuple[int, ...] = (256, 128)
    trajectory_horizon: int = 10
    trajectory_scale: float = 5.0
    normalize_pooling: bool = False
    action_history_dim: int = 0  # K*3 for K previous commands; 0 = disabled

    @nn.compact
    def __call__(self, observations: jnp.ndarray) -> jnp.ndarray:
        """
        Forward pass through the LIDAR attention trajectory network.

        Args:
            observations: Observations with shape (batch_size, obs_dim) or (obs_dim,)

        Returns:
            trajectories: Trajectory waypoints with shape (batch_size, 2*H) or (2*H,)
                - Format: [x1, y1, x2, y2, ..., xH, yH]
                - Coordinates in robot-relative frame
        """
        # Handle both batched and unbatched inputs
        input_is_batched = observations.ndim == 2
        if not input_is_batched:
            observations = observations[None, :]

        # Shared feature extraction
        fused = LIDARAttentionFeatureExtractor(
            goal_dim=self.goal_dim,
            num_lidar_beams=self.num_lidar_beams,
            goal_hidden_sizes=self.goal_hidden_sizes,
            lidar_hidden_size=self.lidar_hidden_size,
            num_attention_heads=self.num_attention_heads,
            normalize_pooling=self.normalize_pooling,
            action_history_dim=getattr(self, 'action_history_dim', 0),
            name='feature_extractor',
        )(observations)

        # Fusion MLP
        x = fused
        for i, hidden_size in enumerate(self.fusion_hidden_sizes):
            x = nn.Dense(hidden_size, name=f'fusion_{i}')(x)
            x = nn.relu(x)

        # Output trajectory
        trajectory_dim = 2 * self.trajectory_horizon
        trajectory = nn.Dense(trajectory_dim, name='trajectory_out')(x)
        trajectory = nn.tanh(trajectory) * self.trajectory_scale

        # Remove batch dimension if input wasn't batched
        if not input_is_batched:
            trajectory = trajectory[0]

        return trajectory


def create_lidar_attention_control_policy(
    key: jax.Array,
    obs_size: int = 70,
    goal_dim: int = 6,
    num_lidar_beams: int = 64,
    action_size: int = 3,
    goal_hidden_sizes: Tuple[int, ...] = (64, 64),
    lidar_hidden_size: int = 64,
    num_attention_heads: int = 4,
    fusion_hidden_sizes: Tuple[int, ...] = (256, 128),
) -> Tuple[LIDARAttentionControlNetwork, dict]:
    """
    Factory function to create and initialize a LIDAR attention control network.

    Args:
        key: JAX random key for parameter initialization
        obs_size: Size of observation space (default: 70 for V1 forest env)
        goal_dim: Number of goal features (6 for V1, 5 for V2, 2 for V3)
        num_lidar_beams: Number of LIDAR beams (default: 64)
        action_size: Size of action space (default: 3)
        goal_hidden_sizes: Hidden sizes for goal branch (default: (64, 64))
        lidar_hidden_size: Hidden size for LIDAR branch (default: 64)
        num_attention_heads: Number of attention heads (default: 4)
        fusion_hidden_sizes: Hidden sizes for fusion MLP (default: (256, 128))

    Returns:
        network: Initialized LIDARAttentionControlNetwork module
        params: Initialized network parameters (Flax PyTree)

    Example:
        >>> key = jax.random.PRNGKey(0)
        >>> network, params = create_lidar_attention_control_policy(key)
        >>> obs = jnp.zeros((32, 70))  # Batch of 32 V1 observations
        >>> actions = network.apply(params, obs)
        >>> actions.shape
        (32, 3)
    """
    network = LIDARAttentionControlNetwork(
        goal_dim=goal_dim,
        num_lidar_beams=num_lidar_beams,
        goal_hidden_sizes=goal_hidden_sizes,
        lidar_hidden_size=lidar_hidden_size,
        num_attention_heads=num_attention_heads,
        fusion_hidden_sizes=fusion_hidden_sizes,
        action_size=action_size,
    )

    # Initialize parameters with dummy input
    dummy_obs = jnp.zeros((1, obs_size))
    params = network.init(key, dummy_obs)

    return network, params


def create_lidar_attention_trajectory_policy(
    key: jax.Array,
    obs_size: int = 69,
    goal_dim: int = 5,
    num_lidar_beams: int = 64,
    trajectory_horizon: int = 10,
    trajectory_scale: float = 5.0,
    goal_hidden_sizes: Tuple[int, ...] = (64, 64),
    lidar_hidden_size: int = 64,
    num_attention_heads: int = 4,
    fusion_hidden_sizes: Tuple[int, ...] = (256, 128),
) -> Tuple[LIDARAttentionTrajectoryNetwork, dict]:
    """
    Factory function to create and initialize a LIDAR attention trajectory network.

    Args:
        key: JAX random key for parameter initialization
        obs_size: Size of observation space (default: 69 for V2 forest env)
        goal_dim: Number of goal features (5 for V2, 2 for V3)
        num_lidar_beams: Number of LIDAR beams (default: 64)
        trajectory_horizon: Number of waypoints to predict (default: 10)
        trajectory_scale: Max waypoint distance in meters (default: 5.0)
        goal_hidden_sizes: Hidden sizes for goal branch (default: (64, 64))
        lidar_hidden_size: Hidden size for LIDAR branch (default: 64)
        num_attention_heads: Number of attention heads (default: 4)
        fusion_hidden_sizes: Hidden sizes for fusion MLP (default: (256, 128))

    Returns:
        network: Initialized LIDARAttentionTrajectoryNetwork module
        params: Initialized network parameters (Flax PyTree)

    Example:
        >>> key = jax.random.PRNGKey(0)
        >>> network, params = create_lidar_attention_trajectory_policy(key)
        >>> obs = jnp.zeros((32, 69))  # Batch of 32 V2 observations
        >>> trajectories = network.apply(params, obs)
        >>> trajectories.shape
        (32, 20)  # 10 waypoints * 2 coordinates
    """
    network = LIDARAttentionTrajectoryNetwork(
        goal_dim=goal_dim,
        num_lidar_beams=num_lidar_beams,
        goal_hidden_sizes=goal_hidden_sizes,
        lidar_hidden_size=lidar_hidden_size,
        num_attention_heads=num_attention_heads,
        fusion_hidden_sizes=fusion_hidden_sizes,
        trajectory_horizon=trajectory_horizon,
        trajectory_scale=trajectory_scale,
    )

    # Initialize parameters with dummy input
    dummy_obs = jnp.zeros((1, obs_size))
    params = network.init(key, dummy_obs)

    return network, params


class PointNetTrajectoryNetwork(nn.Module):
    """
    Trajectory prediction network using PointNet-style LIDAR processing.

    Treats each LIDAR beam as a 2D point (distance, angle) and applies a shared
    per-point MLP followed by global max-pooling. This architecture is inherently
    density-invariant: max-pool extracts the most salient feature per dimension
    regardless of how many beams detect obstacles, so the representation stays
    stable as obstacle density changes.

    Instance normalization on LIDAR values further removes density-dependent mean
    shifts before feature extraction.

    Architecture:
        LIDAR Branch:  [64 beams] -> instance norm -> per-beam MLP -> max-pool -> 128D
        Goal Branch:   [goal features] -> MLP -> 64D
        Fusion:        [goal(64), pointnet(128)] = 192D -> MLP -> trajectory (2*H)

    Attributes:
        goal_dim: Number of goal-related features (2 for V3)
        num_lidar_beams: Number of LIDAR beams (default 64)
        trajectory_horizon: Number of waypoints to predict (default: 10)
        trajectory_scale: Max distance for waypoints in meters (default: 5.0)
        scale_outputs: Whether to scale tanh outputs to trajectory ranges
        pointnet_hidden_sizes: Per-point MLP layer sizes
        pointnet_feature_dim: Output dimension of max-pooled PointNet features
        goal_hidden_sizes: Hidden layer sizes for goal processing branch
        fusion_hidden_sizes: Hidden layer sizes for fusion network
    """
    goal_dim: int = 2
    num_lidar_beams: int = 64
    trajectory_horizon: int = 10
    trajectory_scale: float = 5.0
    scale_outputs: bool = True
    pointnet_hidden_sizes: Tuple[int, ...] = (64, 64)
    pointnet_feature_dim: int = 128
    goal_hidden_sizes: Tuple[int, ...] = (64, 64)
    fusion_hidden_sizes: Tuple[int, ...] = (256, 128)

    @nn.compact
    def __call__(self, observations: jnp.ndarray) -> jnp.ndarray:
        """
        Forward pass through the PointNet trajectory network.

        Args:
            observations: Observations with shape (batch_size, obs_dim) or (obs_dim,)
                obs[:, :goal_dim] = goal features
                obs[:, goal_dim:] = LIDAR beam distances

        Returns:
            trajectories: Trajectory waypoints with shape (batch_size, 2*H) or (2*H,)
                - Format: [x1, y1, x2, y2, ..., xH, yH]
                - Coordinates in robot-relative frame
        """
        # Handle both batched and unbatched inputs
        input_is_batched = observations.ndim == 2
        if not input_is_batched:
            observations = observations[None, :]

        batch_size = observations.shape[0]

        # Split observations
        goal_features = observations[:, :self.goal_dim]
        lidar = observations[:, self.goal_dim:self.goal_dim + self.num_lidar_beams]

        # === Instance Normalization on LIDAR ===
        # Removes density-dependent mean shifts
        lidar_mean = jnp.mean(lidar, axis=-1, keepdims=True)
        lidar_std = jnp.std(lidar, axis=-1, keepdims=True)
        lidar_norm = (lidar - lidar_mean) / (lidar_std + 1e-6)

        # === LIDAR Branch (PointNet-style) ===
        # Construct 2D points: (normalized_distance, beam_angle)
        beam_angles = jnp.linspace(0.0, 2.0 * jnp.pi, self.num_lidar_beams, endpoint=False)
        beam_angles = jnp.broadcast_to(
            beam_angles[None, :], (batch_size, self.num_lidar_beams)
        )  # (batch, num_beams)

        # Stack into per-point features: (batch, num_beams, 2)
        points = jnp.stack([lidar_norm, beam_angles], axis=-1)

        # Shared per-point MLP
        x_points = points
        for i, hidden_size in enumerate(self.pointnet_hidden_sizes):
            x_points = nn.Dense(hidden_size, name=f'pointnet_{i}')(x_points)
            x_points = nn.relu(x_points)
        x_points = nn.Dense(self.pointnet_feature_dim, name='pointnet_out')(x_points)
        # x_points: (batch, num_beams, pointnet_feature_dim)

        # Global max-pool across beams
        x_lidar = jnp.max(x_points, axis=1)  # (batch, pointnet_feature_dim)

        # === Goal Branch ===
        x_goal = goal_features
        for i, hidden_size in enumerate(self.goal_hidden_sizes):
            x_goal = nn.Dense(hidden_size, name=f'goal_{i}')(x_goal)
            x_goal = nn.relu(x_goal)

        # === Fusion ===
        fused = jnp.concatenate([x_goal, x_lidar], axis=-1)

        x = fused
        for i, hidden_size in enumerate(self.fusion_hidden_sizes):
            x = nn.Dense(hidden_size, name=f'fusion_{i}')(x)
            x = nn.relu(x)

        # Output trajectory
        trajectory_dim = 2 * self.trajectory_horizon
        trajectory = nn.Dense(trajectory_dim, name='trajectory_out')(x)
        trajectory = nn.tanh(trajectory)

        # Scale to reasonable trajectory ranges
        if self.scale_outputs:
            trajectory = trajectory * self.trajectory_scale

        # Remove batch dimension if input wasn't batched
        if not input_is_batched:
            trajectory = trajectory[0]

        return trajectory


def create_pointnet_trajectory_policy(
    key: jax.Array,
    obs_size: int = 66,
    goal_dim: int = 2,
    num_lidar_beams: int = 64,
    trajectory_horizon: int = 10,
    trajectory_scale: float = 5.0,
    pointnet_hidden_sizes: Tuple[int, ...] = (64, 64),
    pointnet_feature_dim: int = 128,
    goal_hidden_sizes: Tuple[int, ...] = (64, 64),
    fusion_hidden_sizes: Tuple[int, ...] = (256, 128),
) -> Tuple[PointNetTrajectoryNetwork, dict]:
    """
    Factory function to create and initialize a PointNet trajectory network.

    Args:
        key: JAX random key for parameter initialization
        obs_size: Size of observation space (default: 66 for V3)
        goal_dim: Number of goal features (default: 2 for V3)
        num_lidar_beams: Number of LIDAR beams (default: 64)
        trajectory_horizon: Number of waypoints to predict (default: 10)
        trajectory_scale: Max waypoint distance in meters (default: 5.0)
        pointnet_hidden_sizes: Per-point MLP sizes (default: (64, 64))
        pointnet_feature_dim: PointNet output dim after max-pool (default: 128)
        goal_hidden_sizes: Hidden sizes for goal branch (default: (64, 64))
        fusion_hidden_sizes: Hidden sizes for fusion MLP (default: (256, 128))

    Returns:
        network: Initialized PointNetTrajectoryNetwork module
        params: Initialized network parameters (Flax PyTree)

    Example:
        >>> key = jax.random.PRNGKey(0)
        >>> network, params = create_pointnet_trajectory_policy(key)
        >>> obs = jnp.zeros((32, 66))  # Batch of 32 V3 observations
        >>> trajectories = network.apply(params, obs)
        >>> trajectories.shape
        (32, 20)  # 10 waypoints * 2 coordinates
    """
    network = PointNetTrajectoryNetwork(
        goal_dim=goal_dim,
        num_lidar_beams=num_lidar_beams,
        trajectory_horizon=trajectory_horizon,
        trajectory_scale=trajectory_scale,
        pointnet_hidden_sizes=pointnet_hidden_sizes,
        pointnet_feature_dim=pointnet_feature_dim,
        goal_hidden_sizes=goal_hidden_sizes,
        fusion_hidden_sizes=fusion_hidden_sizes,
    )

    # Initialize parameters with dummy input
    dummy_obs = jnp.zeros((1, obs_size))
    params = network.init(key, dummy_obs)

    return network, params


class DensityAwarePointNetTrajectoryNetwork(nn.Module):
    """
    PointNet trajectory network with explicit density estimation branch.

    Extends PointNetTrajectoryNetwork by computing a density proxy from raw
    LIDAR readings (fraction of beams < threshold) and minimum obstacle
    distance. This gives the network explicit awareness of the obstacle density
    regime, allowing density-conditional behavior (e.g., more conservative
    trajectories at high density).

    Architecture:
        LIDAR Branch:    [64 beams] -> instance norm -> per-beam MLP -> max-pool -> 128D
        Goal Branch:     [goal features] -> Dense(64) -> relu -> Dense(64) -> 64D
        Density Branch:  [density_proxy, min_distance] -> Dense(32) -> relu -> 32D
        Fusion:          [goal(64), pointnet(128), density(32)] = 224D
                         -> Dense(256) -> relu -> Dense(128) -> relu -> Dense(2*H)

    Attributes:
        goal_dim: Number of goal-related features (2 for V3)
        num_lidar_beams: Number of LIDAR beams (default 64)
        trajectory_horizon: Number of waypoints to predict (default: 10)
        trajectory_scale: Max distance for waypoints in meters (default: 5.0)
        scale_outputs: Whether to scale tanh outputs to trajectory ranges
        density_threshold: LIDAR distance threshold for "nearby" obstacle (default: 0.8)
        density_hidden_size: Hidden size for density branch (default: 32)
    """
    goal_dim: int = 2
    num_lidar_beams: int = 64
    trajectory_horizon: int = 10
    trajectory_scale: float = 5.0
    scale_outputs: bool = True
    pointnet_hidden_sizes: Tuple[int, ...] = (64, 64)
    pointnet_feature_dim: int = 128
    goal_hidden_sizes: Tuple[int, ...] = (64, 64)
    density_threshold: float = 0.8
    density_hidden_size: int = 32

    @nn.compact
    def __call__(self, observations: jnp.ndarray) -> jnp.ndarray:
        """
        Forward pass through the density-aware PointNet trajectory network.

        Args:
            observations: Observations with shape (batch_size, obs_dim) or (obs_dim,)
                obs[:, :goal_dim] = goal features
                obs[:, goal_dim:] = LIDAR beam distances

        Returns:
            trajectories: Trajectory waypoints with shape (batch_size, 2*H) or (2*H,)
        """
        input_is_batched = observations.ndim == 2
        if not input_is_batched:
            observations = observations[None, :]

        batch_size = observations.shape[0]

        # Split observations
        goal_features = observations[:, :self.goal_dim]
        lidar = observations[:, self.goal_dim:self.goal_dim + self.num_lidar_beams]

        # === Density Branch (from raw LIDAR, before normalization) ===
        density_proxy = jnp.mean(
            (lidar < self.density_threshold).astype(jnp.float32), axis=-1, keepdims=True
        )  # (batch, 1) — fraction of beams detecting nearby obstacles
        min_distance = jnp.min(lidar, axis=-1, keepdims=True)  # (batch, 1)
        density_input = jnp.concatenate([density_proxy, min_distance], axis=-1)
        x_density = nn.Dense(self.density_hidden_size, name='density_0')(density_input)
        x_density = nn.relu(x_density)  # (batch, density_hidden_size)

        # === Instance Normalization on LIDAR ===
        lidar_mean = jnp.mean(lidar, axis=-1, keepdims=True)
        lidar_std = jnp.std(lidar, axis=-1, keepdims=True)
        lidar_norm = (lidar - lidar_mean) / (lidar_std + 1e-6)

        # === LIDAR Branch (PointNet-style) ===
        beam_angles = jnp.linspace(0.0, 2.0 * jnp.pi, self.num_lidar_beams, endpoint=False)
        beam_angles = jnp.broadcast_to(
            beam_angles[None, :], (batch_size, self.num_lidar_beams)
        )
        points = jnp.stack([lidar_norm, beam_angles], axis=-1)  # (batch, num_beams, 2)

        x_points = points
        for i, hidden_size in enumerate(self.pointnet_hidden_sizes):
            x_points = nn.Dense(hidden_size, name=f'pointnet_{i}')(x_points)
            x_points = nn.relu(x_points)
        x_points = nn.Dense(self.pointnet_feature_dim, name='pointnet_out')(x_points)

        x_lidar = jnp.max(x_points, axis=1)  # (batch, pointnet_feature_dim)

        # === Goal Branch ===
        x_goal = goal_features
        for i, hidden_size in enumerate(self.goal_hidden_sizes):
            x_goal = nn.Dense(hidden_size, name=f'goal_{i}')(x_goal)
            x_goal = nn.relu(x_goal)

        # === Fusion: [goal(64), pointnet(128), density(32)] = 224D ===
        fused = jnp.concatenate([x_goal, x_lidar, x_density], axis=-1)

        x = nn.Dense(256, name='fusion_0')(fused)
        x = nn.relu(x)
        x = nn.Dense(128, name='fusion_1')(x)
        x = nn.relu(x)

        # Output trajectory
        trajectory_dim = 2 * self.trajectory_horizon
        trajectory = nn.Dense(trajectory_dim, name='trajectory_out')(x)
        trajectory = nn.tanh(trajectory)

        if self.scale_outputs:
            trajectory = trajectory * self.trajectory_scale

        if not input_is_batched:
            trajectory = trajectory[0]

        return trajectory


def create_density_aware_pointnet_policy(
    key: jax.Array,
    obs_size: int = 66,
    goal_dim: int = 2,
    num_lidar_beams: int = 64,
    trajectory_horizon: int = 10,
    trajectory_scale: float = 5.0,
    pointnet_hidden_sizes: Tuple[int, ...] = (64, 64),
    pointnet_feature_dim: int = 128,
    goal_hidden_sizes: Tuple[int, ...] = (64, 64),
    density_threshold: float = 0.8,
    density_hidden_size: int = 32,
) -> Tuple['DensityAwarePointNetTrajectoryNetwork', dict]:
    """
    Factory function to create and initialize a density-aware PointNet network.

    Args:
        key: JAX random key for parameter initialization
        obs_size: Size of observation space (default: 66 for V3)
        goal_dim: Number of goal features (default: 2 for V3)
        num_lidar_beams: Number of LIDAR beams (default: 64)
        trajectory_horizon: Number of waypoints to predict (default: 10)
        trajectory_scale: Max waypoint distance in meters (default: 5.0)
        pointnet_hidden_sizes: Per-point MLP sizes (default: (64, 64))
        pointnet_feature_dim: PointNet output dim after max-pool (default: 128)
        goal_hidden_sizes: Hidden sizes for goal branch (default: (64, 64))
        density_threshold: LIDAR threshold for nearby obstacles (default: 0.8)
        density_hidden_size: Hidden size for density branch (default: 32)

    Returns:
        network: Initialized DensityAwarePointNetTrajectoryNetwork module
        params: Initialized network parameters (Flax PyTree)

    Example:
        >>> key = jax.random.PRNGKey(0)
        >>> network, params = create_density_aware_pointnet_policy(key)
        >>> obs = jnp.zeros((32, 66))
        >>> trajectories = network.apply(params, obs)
        >>> trajectories.shape
        (32, 20)  # 10 waypoints * 2 coordinates
    """
    network = DensityAwarePointNetTrajectoryNetwork(
        goal_dim=goal_dim,
        num_lidar_beams=num_lidar_beams,
        trajectory_horizon=trajectory_horizon,
        trajectory_scale=trajectory_scale,
        pointnet_hidden_sizes=pointnet_hidden_sizes,
        pointnet_feature_dim=pointnet_feature_dim,
        goal_hidden_sizes=goal_hidden_sizes,
        density_threshold=density_threshold,
        density_hidden_size=density_hidden_size,
    )

    dummy_obs = jnp.zeros((1, obs_size))
    params = network.init(key, dummy_obs)

    return network, params


class CircularCNNTrajectoryNetwork(nn.Module):
    """
    Trajectory prediction network using 1D circular CNN for LIDAR processing.

    Treats the 64 LIDAR beams as a 1D circular signal and applies Conv1D with
    circular padding to detect local obstacle patterns (gaps, corridors, walls).
    Circular padding ensures continuity at the 0/360-degree boundary.

    Architecture:
        LIDAR Branch:  [64 beams] -> circular pad -> Conv1D(32,k=5) -> relu
                       -> Conv1D(64,k=5) -> relu -> Conv1D(64,k=3) -> relu
                       -> global max-pool -> 64D
        Goal Branch:   [goal features] -> Dense(64) -> relu -> Dense(64) -> relu -> 64D
        Fusion:        [goal(64), cnn(64)] = 128D -> Dense(256) -> relu
                       -> Dense(128) -> relu -> Dense(2*H) -> tanh -> scale

    Attributes:
        goal_dim: Number of goal-related features (2 for V3)
        num_lidar_beams: Number of LIDAR beams (default 64)
        trajectory_horizon: Number of waypoints to predict (default: 10)
        trajectory_scale: Max distance for waypoints in meters (default: 5.0)
        scale_outputs: Whether to scale tanh outputs to trajectory ranges
    """
    goal_dim: int = 2
    num_lidar_beams: int = 64
    trajectory_horizon: int = 10
    trajectory_scale: float = 5.0
    scale_outputs: bool = True

    @nn.compact
    def __call__(self, observations: jnp.ndarray) -> jnp.ndarray:
        """
        Forward pass through the Circular CNN trajectory network.

        Args:
            observations: Observations with shape (batch_size, obs_dim) or (obs_dim,)
                obs[:, :goal_dim] = goal features
                obs[:, goal_dim:] = LIDAR beam distances

        Returns:
            trajectories: Trajectory waypoints with shape (batch_size, 2*H) or (2*H,)
        """
        input_is_batched = observations.ndim == 2
        if not input_is_batched:
            observations = observations[None, :]

        # Split observations
        goal_features = observations[:, :self.goal_dim]
        lidar = observations[:, self.goal_dim:self.goal_dim + self.num_lidar_beams]

        # === Goal Branch ===
        x_goal = goal_features
        x_goal = nn.Dense(64, name='goal_0')(x_goal)
        x_goal = nn.relu(x_goal)
        x_goal = nn.Dense(64, name='goal_1')(x_goal)
        x_goal = nn.relu(x_goal)

        # === LIDAR Branch (1D Circular CNN) ===
        lidar_1d = lidar[:, :, None]  # (batch, 64, 1)

        # Circular padding for first conv (kernel_size=5, pad=2 each side)
        lidar_1d = jnp.concatenate(
            [lidar_1d[:, -2:, :], lidar_1d, lidar_1d[:, :2, :]], axis=1
        )
        x_lidar = nn.Conv(features=32, kernel_size=(5,), padding='VALID',
                          name='conv1')(lidar_1d)
        x_lidar = nn.relu(x_lidar)

        # Circular padding for second conv (kernel_size=5, pad=2 each side)
        x_lidar = jnp.concatenate(
            [x_lidar[:, -2:, :], x_lidar, x_lidar[:, :2, :]], axis=1
        )
        x_lidar = nn.Conv(features=64, kernel_size=(5,), padding='VALID',
                          name='conv2')(x_lidar)
        x_lidar = nn.relu(x_lidar)

        # Circular padding for third conv (kernel_size=3, pad=1 each side)
        x_lidar = jnp.concatenate(
            [x_lidar[:, -1:, :], x_lidar, x_lidar[:, :1, :]], axis=1
        )
        x_lidar = nn.Conv(features=64, kernel_size=(3,), padding='VALID',
                          name='conv3')(x_lidar)
        x_lidar = nn.relu(x_lidar)

        # Global max-pool across spatial dimension
        x_lidar = jnp.max(x_lidar, axis=1)  # (batch, 64)

        # === Fusion ===
        fused = jnp.concatenate([x_goal, x_lidar], axis=-1)  # (batch, 128)

        x = nn.Dense(256, name='fusion_0')(fused)
        x = nn.relu(x)
        x = nn.Dense(128, name='fusion_1')(x)
        x = nn.relu(x)

        # Output trajectory
        trajectory_dim = 2 * self.trajectory_horizon
        trajectory = nn.Dense(trajectory_dim, name='trajectory_out')(x)
        trajectory = nn.tanh(trajectory)

        if self.scale_outputs:
            trajectory = trajectory * self.trajectory_scale

        if not input_is_batched:
            trajectory = trajectory[0]

        return trajectory


def create_circular_cnn_trajectory_policy(
    key: jax.Array,
    obs_size: int = 66,
    goal_dim: int = 2,
    num_lidar_beams: int = 64,
    trajectory_horizon: int = 10,
    trajectory_scale: float = 5.0,
) -> Tuple[CircularCNNTrajectoryNetwork, dict]:
    """
    Factory function to create and initialize a Circular CNN trajectory network.

    Args:
        key: JAX random key for parameter initialization
        obs_size: Size of observation space (default: 66 for V3)
        goal_dim: Number of goal features (default: 2 for V3)
        num_lidar_beams: Number of LIDAR beams (default: 64)
        trajectory_horizon: Number of waypoints to predict (default: 10)
        trajectory_scale: Max waypoint distance in meters (default: 5.0)

    Returns:
        network: Initialized CircularCNNTrajectoryNetwork module
        params: Initialized network parameters (Flax PyTree)

    Example:
        >>> key = jax.random.PRNGKey(0)
        >>> network, params = create_circular_cnn_trajectory_policy(key)
        >>> obs = jnp.zeros((32, 66))  # Batch of 32 V3 observations
        >>> trajectories = network.apply(params, obs)
        >>> trajectories.shape
        (32, 20)  # 10 waypoints * 2 coordinates
    """
    network = CircularCNNTrajectoryNetwork(
        goal_dim=goal_dim,
        num_lidar_beams=num_lidar_beams,
        trajectory_horizon=trajectory_horizon,
        trajectory_scale=trajectory_scale,
    )

    # Initialize parameters with dummy input
    dummy_obs = jnp.zeros((1, obs_size))
    params = network.init(key, dummy_obs)

    return network, params


class PointNetAttentionTrajectoryNetwork(nn.Module):
    """
    Trajectory network combining PointNet max-pooling with self-attention.

    PointNet max-pool gives a global, density-invariant view while attention
    captures which specific beams matter most right now (local, dynamic view).

    Architecture:
        Goal:      [goal] -> MLP -> 64D
        Shared:    [inst-norm dist, angle] -> per-beam MLP(64,64) -> 128D per beam
        PointNet:  per-beam features -> global max-pool -> 128D
        Attention: per-beam features -> 4-head self-attn -> query weighted mean -> 128D
        Fusion:    [goal(64), pointnet(128), attention(128)] = 320D -> MLP -> 2*H
    """
    goal_dim: int = 2
    num_lidar_beams: int = 64
    trajectory_horizon: int = 10
    trajectory_scale: float = 5.0
    scale_outputs: bool = True
    pointnet_hidden_sizes: Tuple[int, ...] = (64, 64)
    pointnet_feature_dim: int = 128
    goal_hidden_sizes: Tuple[int, ...] = (64, 64)
    num_attention_heads: int = 4

    @nn.compact
    def __call__(self, observations: jnp.ndarray) -> jnp.ndarray:
        input_is_batched = observations.ndim == 2
        if not input_is_batched:
            observations = observations[None, :]

        batch_size = observations.shape[0]

        # Split observations
        goal_features = observations[:, :self.goal_dim]
        lidar = observations[:, self.goal_dim:self.goal_dim + self.num_lidar_beams]

        # === Instance Normalization on LIDAR ===
        lidar_mean = jnp.mean(lidar, axis=-1, keepdims=True)
        lidar_std = jnp.std(lidar, axis=-1, keepdims=True)
        lidar_norm = (lidar - lidar_mean) / (lidar_std + 1e-6)

        # === Shared Per-Beam MLP (used by both PointNet and Attention branches) ===
        beam_angles = jnp.linspace(0.0, 2.0 * jnp.pi, self.num_lidar_beams, endpoint=False)
        beam_angles = jnp.broadcast_to(beam_angles[None, :], (batch_size, self.num_lidar_beams))
        points = jnp.stack([lidar_norm, beam_angles], axis=-1)  # (batch, num_beams, 2)

        x_points = points
        for i, hidden_size in enumerate(self.pointnet_hidden_sizes):
            x_points = nn.Dense(hidden_size, name=f'pointnet_{i}')(x_points)
            x_points = nn.relu(x_points)
        x_points = nn.Dense(self.pointnet_feature_dim, name='pointnet_out')(x_points)
        # x_points: (batch, num_beams, pointnet_feature_dim)
        # === PointNet Branch: global max-pool ===
        x_pn = jnp.max(x_points, axis=1)  # (batch, 128)
        # === Attention Branch: self-attention + learned-query weighted mean ===
        x_att = nn.SelfAttention(
            num_heads=self.num_attention_heads,
            qkv_features=self.pointnet_feature_dim,
            deterministic=True,
            name='beam_attention',
        )(x_points)  # (batch, num_beams, pointnet_feature_dim)

        # Learned query -> per-beam weight -> weighted mean
        attn_logits = nn.Dense(1, name='query_weights')(x_att)  # (batch, num_beams, 1)
        attn_weights = nn.softmax(attn_logits, axis=1)
        x_att = (x_att * attn_weights).sum(axis=1)  # (batch, pointnet_feature_dim)
        x_att = nn.Dense(self.pointnet_feature_dim, name='attn_proj')(x_att)
        x_att = nn.relu(x_att)  # (batch, 128)
        # === Goal Branch ===
        x_goal = goal_features
        for i, hidden_size in enumerate(self.goal_hidden_sizes):
            x_goal = nn.Dense(hidden_size, name=f'goal_{i}')(x_goal)
            x_goal = nn.relu(x_goal)

        # Fusion: [goal(64), pointnet(128), attention(128)] = 320D
        fused = jnp.concatenate([x_goal, x_pn, x_att], axis=-1)
        x = nn.Dense(256, name='fusion_0')(fused)
        x = nn.relu(x)
        x = nn.Dense(128, name='fusion_1')(x)
        x = nn.relu(x)

        trajectory_dim = 2 * self.trajectory_horizon
        trajectory = nn.Dense(trajectory_dim, name='trajectory_out')(x)
        trajectory = nn.tanh(trajectory)

        if self.scale_outputs:
            trajectory = trajectory * self.trajectory_scale
        if not input_is_batched:
            trajectory = trajectory[0]
        return trajectory


def create_pointnet_attention_trajectory_policy(
    key: jax.Array,
    obs_size: int = 66,
    goal_dim: int = 2,
    num_lidar_beams: int = 64,
    trajectory_horizon: int = 10,
    trajectory_scale: float = 5.0,
    pointnet_hidden_sizes: Tuple[int, ...] = (64, 64),
    pointnet_feature_dim: int = 128,
    goal_hidden_sizes: Tuple[int, ...] = (64, 64),
    num_attention_heads: int = 4,
) -> Tuple[PointNetAttentionTrajectoryNetwork, dict]:
    """Factory function to create a PointNet+Attention trajectory network."""
    network = PointNetAttentionTrajectoryNetwork(
        goal_dim=goal_dim,
        num_lidar_beams=num_lidar_beams,
        trajectory_horizon=trajectory_horizon,
        trajectory_scale=trajectory_scale,
        pointnet_hidden_sizes=pointnet_hidden_sizes,
        pointnet_feature_dim=pointnet_feature_dim,
        goal_hidden_sizes=goal_hidden_sizes,
        num_attention_heads=num_attention_heads,
    )

    dummy_obs = jnp.zeros((1, obs_size))
    params = network.init(key, dummy_obs)

    return network, params


class PointNetControlNetwork(nn.Module):
    """PointNet for velocity prediction (PIL Control mode).
    
    Same LIDAR processing as PointNetTrajectoryNetwork but outputs
    3D velocity commands (vx, vy, vyaw) instead of trajectory waypoints.
    """
    goal_dim: int = 2
    num_lidar_beams: int = 64
    action_size: int = 3
    pointnet_hidden_sizes: Tuple[int, ...] = (64, 64)
    pointnet_feature_dim: int = 128
    goal_hidden_sizes: Tuple[int, ...] = (64, 64)
    fusion_hidden_sizes: Tuple[int, ...] = (256, 128)
    hidden_layer_sizes: Tuple[int, ...] = (256, 128)  # For bc_trainer compat

    @nn.compact
    def __call__(self, observations):
        input_is_batched = observations.ndim == 2
        if not input_is_batched:
            observations = observations[None, :]

        goal = observations[:, :self.goal_dim]
        lidar = observations[:, self.goal_dim:self.goal_dim + self.num_lidar_beams]

        # Instance normalization on LIDAR
        lidar_mean = jnp.mean(lidar, axis=-1, keepdims=True)
        lidar_std = jnp.std(lidar, axis=-1, keepdims=True) + 1e-6
        lidar_norm = (lidar - lidar_mean) / lidar_std

        # Per-beam features with beam angles
        angles = jnp.linspace(0, 2 * jnp.pi, self.num_lidar_beams)
        angles = jnp.broadcast_to(angles, lidar.shape)
        beam_features = jnp.stack([lidar_norm, angles], axis=-1)

        # Shared per-beam MLP
        x = beam_features
        for i, h in enumerate(self.pointnet_hidden_sizes):
            x = nn.Dense(h, name=f'pointnet_{i}')(x)
            x = nn.relu(x)
        x = nn.Dense(self.pointnet_feature_dim, name='pointnet_out')(x)
        x = nn.relu(x)

        # Global max-pool
        pointnet_features = jnp.max(x, axis=-2)

        # Goal branch
        g = goal
        for i, h in enumerate(self.goal_hidden_sizes):
            g = nn.Dense(h, name=f'goal_{i}')(g)
            g = nn.relu(g)

        # Fusion
        fused = jnp.concatenate([g, pointnet_features], axis=-1)
        x = fused
        for i, h in enumerate(self.fusion_hidden_sizes):
            x = nn.Dense(h, name=f'fusion_{i}')(x)
            x = nn.relu(x)

        # Output 3D velocity
        actions = nn.Dense(self.action_size, name='action_out')(x)
        actions = nn.tanh(actions)

        if not input_is_batched:
            actions = actions[0]
        return actions


class HistogramTrajectoryNetwork(nn.Module):
    """NOVEL: LIDAR Histogram Network for density-invariant trajectory prediction.
    
    Instead of processing raw LIDAR beams, converts them to a distance histogram.
    The histogram is density-invariant: at any density, it represents the 
    distribution of obstacle distances in a fixed-size format.
    
    At density 0.04: histogram is mostly in far bins (few obstacles nearby)
    At density 0.16: histogram shifts toward near bins (more obstacles)
    But the network learns to handle the DISTRIBUTION, not specific beam patterns.
    """
    goal_dim: int = 2
    num_lidar_beams: int = 64
    num_bins: int = 10
    trajectory_horizon: int = 10
    trajectory_scale: float = 5.0
    scale_outputs: bool = True
    hidden_sizes: Tuple[int, ...] = (256, 128)

    @nn.compact
    def __call__(self, observations):
        input_is_batched = observations.ndim == 2
        if not input_is_batched:
            observations = observations[None, :]

        goal = observations[:, :self.goal_dim]
        lidar = observations[:, self.goal_dim:self.goal_dim + self.num_lidar_beams]

        # Convert LIDAR to histogram
        # Soft histogram using Gaussian basis functions (differentiable)
        bin_centers = jnp.linspace(0, 1, self.num_bins)  # (num_bins,)
        bin_width = 1.0 / self.num_bins
        # For each beam, compute its contribution to each bin
        # lidar: (batch, 64), bin_centers: (10,) → distances: (batch, 64, 10)
        distances = jnp.abs(lidar[:, :, None] - bin_centers[None, None, :])
        # Gaussian kernel for soft binning
        weights = jnp.exp(-0.5 * (distances / (bin_width * 0.5)) ** 2)
        # Normalize per beam to sum to 1
        weights = weights / (jnp.sum(weights, axis=-1, keepdims=True) + 1e-8)
        # Sum across beams → histogram: (batch, num_bins)
        histogram = jnp.sum(weights, axis=1)
        # Normalize histogram to sum to 1
        histogram = histogram / (jnp.sum(histogram, axis=-1, keepdims=True) + 1e-8)

        # Also compute summary statistics (min, mean, std of LIDAR)
        lidar_min = jnp.min(lidar, axis=-1, keepdims=True)
        lidar_mean = jnp.mean(lidar, axis=-1, keepdims=True)
        lidar_std = jnp.std(lidar, axis=-1, keepdims=True)
        stats = jnp.concatenate([lidar_min, lidar_mean, lidar_std], axis=-1)

        # Goal branch
        g = goal
        g = nn.Dense(64, name='goal_0')(g)
        g = nn.relu(g)
        g = nn.Dense(64, name='goal_1')(g)
        g = nn.relu(g)

        # Fuse goal + histogram + stats
        # histogram: (batch, 10), stats: (batch, 3), goal: (batch, 64) = 77D
        fused = jnp.concatenate([g, histogram, stats], axis=-1)
        
        x = fused
        for i, h in enumerate(self.hidden_sizes):
            x = nn.Dense(h, name=f'fusion_{i}')(x)
            x = nn.relu(x)
        
        trajectory_dim = 2 * self.trajectory_horizon
        trajectory = nn.Dense(trajectory_dim, name='trajectory_out')(x)
        if self.scale_outputs:
            trajectory = nn.tanh(trajectory) * self.trajectory_scale

        if not input_is_batched:
            trajectory = trajectory[0]
        return trajectory


class GoalConditionedPointNetTrajectoryNetwork(nn.Module):
    """Goal-Conditioned PointNet: inject goal direction into per-beam processing.

    Standard PointNet processes each beam independently of the goal, then fuses
    goal features only after max-pooling. This variant injects goal features into
    every beam's input, so the per-beam MLP learns goal-relevant obstacle features.

    Per-beam input: [lidar_norm, beam_angle, goal_x, goal_y] (4D instead of 2D)
    """
    goal_dim: int = 2
    num_lidar_beams: int = 64
    trajectory_horizon: int = 10
    trajectory_scale: float = 5.0
    scale_outputs: bool = True
    pointnet_hidden_sizes: Tuple[int, ...] = (64, 64)
    pointnet_feature_dim: int = 256
    goal_hidden_sizes: Tuple[int, ...] = (64, 64)
    fusion_hidden_sizes: Tuple[int, ...] = (256, 128)

    @nn.compact
    def __call__(self, observations: jnp.ndarray) -> jnp.ndarray:
        input_is_batched = observations.ndim == 2
        if not input_is_batched:
            observations = observations[None, :]

        batch_size = observations.shape[0]
        goal_features = observations[:, :self.goal_dim]
        lidar = observations[:, self.goal_dim:self.goal_dim + self.num_lidar_beams]

        lidar_mean = jnp.mean(lidar, axis=-1, keepdims=True)
        lidar_std = jnp.std(lidar, axis=-1, keepdims=True)
        lidar_norm = (lidar - lidar_mean) / (lidar_std + 1e-6)

        beam_angles = jnp.linspace(0.0, 2.0 * jnp.pi, self.num_lidar_beams, endpoint=False)
        beam_angles = jnp.broadcast_to(beam_angles[None, :], (batch_size, self.num_lidar_beams))

        goal_broadcast = jnp.broadcast_to(
            goal_features[:, None, :], (batch_size, self.num_lidar_beams, self.goal_dim)
        )

        points = jnp.concatenate([
            jnp.stack([lidar_norm, beam_angles], axis=-1),
            goal_broadcast,
        ], axis=-1)

        x_points = points
        for i, hidden_size in enumerate(self.pointnet_hidden_sizes):
            x_points = nn.Dense(hidden_size, name=f'pointnet_{i}')(x_points)
            x_points = nn.relu(x_points)
        x_points = nn.Dense(self.pointnet_feature_dim, name='pointnet_out')(x_points)

        x_lidar = jnp.max(x_points, axis=1)

        x_goal = goal_features
        for i, hidden_size in enumerate(self.goal_hidden_sizes):
            x_goal = nn.Dense(hidden_size, name=f'goal_{i}')(x_goal)
            x_goal = nn.relu(x_goal)

        fused = jnp.concatenate([x_goal, x_lidar], axis=-1)
        x = fused
        for i, hidden_size in enumerate(self.fusion_hidden_sizes):
            x = nn.Dense(hidden_size, name=f'fusion_{i}')(x)
            x = nn.relu(x)

        trajectory_dim = 2 * self.trajectory_horizon
        out = nn.Dense(trajectory_dim, name='trajectory_out')(x)
        out = nn.tanh(out)
        if self.scale_outputs:
            out = out * self.trajectory_scale

        if not input_is_batched:
            out = out[0]
        return out


class MultiResolutionPointNetTrajectoryNetwork(nn.Module):
    """Multi-Resolution PointNet: hierarchical max-pooling at multiple angular scales.

    Inspiration: PointNet++ processes point clouds at multiple spatial scales.
    Here we apply the same idea to circular LIDAR scans — max-pool at 3 scales:
      1. Global (all 64 beams): density-invariant holistic view
      2. Quadrant (4 groups of 16 beams): directional obstacle awareness
      3. Sector (8 groups of 8 beams): fine angular resolution

    Each scale captures different information:
      - Global max-pool: "is there ANY obstacle nearby?" (density-invariant)
      - Quadrant max-pool: "which DIRECTION has obstacles?" (directional)
      - Sector max-pool: "WHERE exactly are obstacles?" (angular precision)

    Architecture:
        LIDAR:   [64 beams] -> instance norm -> per-beam MLP(64,64) -> 128D per beam
        Global:  max-pool(all 64) -> 128D
        Quadrant: max-pool(4 groups of 16) -> 4*128D = 512D
        Sector:  max-pool(8 groups of 8) -> 8*128D = 1024D
        Total LIDAR: 128 + 512 + 1024 = 1664D -> project to 256D
        Goal:    [2D] -> MLP(64,64) -> 64D
        Fusion:  [goal(64) + lidar(256)] = 320D -> MLP(256,128) -> 2*H
    """
    goal_dim: int = 2
    num_lidar_beams: int = 64
    trajectory_horizon: int = 10
    trajectory_scale: float = 5.0
    scale_outputs: bool = True
    pointnet_hidden_sizes: Tuple[int, ...] = (64, 64)
    pointnet_feature_dim: int = 128
    projection_dim: int = 256
    goal_hidden_sizes: Tuple[int, ...] = (64, 64)
    fusion_hidden_sizes: Tuple[int, ...] = (256, 128)
    group_sizes: Tuple[int, ...] = (16, 8)

    @nn.compact
    def __call__(self, observations: jnp.ndarray) -> jnp.ndarray:
        input_is_batched = observations.ndim == 2
        if not input_is_batched:
            observations = observations[None, :]

        batch_size = observations.shape[0]
        goal_features = observations[:, :self.goal_dim]
        lidar = observations[:, self.goal_dim:self.goal_dim + self.num_lidar_beams]

        # Instance normalization
        lidar_mean = jnp.mean(lidar, axis=-1, keepdims=True)
        lidar_std = jnp.std(lidar, axis=-1, keepdims=True)
        lidar_norm = (lidar - lidar_mean) / (lidar_std + 1e-6)

        # Shared per-beam MLP
        beam_angles = jnp.linspace(0.0, 2.0 * jnp.pi, self.num_lidar_beams, endpoint=False)
        beam_angles = jnp.broadcast_to(beam_angles[None, :], (batch_size, self.num_lidar_beams))
        points = jnp.stack([lidar_norm, beam_angles], axis=-1)

        x_points = points
        for i, hidden_size in enumerate(self.pointnet_hidden_sizes):
            x_points = nn.Dense(hidden_size, name=f'pointnet_{i}')(x_points)
            x_points = nn.relu(x_points)
        x_points = nn.Dense(self.pointnet_feature_dim, name='pointnet_out')(x_points)

        # Scale 1: Global max-pool
        global_feat = jnp.max(x_points, axis=1)

        # Scale 2+: Group max-pools at multiple resolutions
        group_features = [global_feat]
        for gi, gs in enumerate(self.group_sizes):
            num_groups = self.num_lidar_beams // gs
            grouped = x_points.reshape(batch_size, num_groups, gs, self.pointnet_feature_dim)
            group_maxpool = jnp.max(grouped, axis=2)
            group_features.append(group_maxpool.reshape(batch_size, -1))

        # Concatenate all scales and project
        multi_scale = jnp.concatenate(group_features, axis=-1)
        x_lidar = nn.Dense(self.projection_dim, name='scale_projection')(multi_scale)
        x_lidar = nn.relu(x_lidar)

        # Goal branch
        x_goal = goal_features
        for i, hidden_size in enumerate(self.goal_hidden_sizes):
            x_goal = nn.Dense(hidden_size, name=f'goal_{i}')(x_goal)
            x_goal = nn.relu(x_goal)

        # Fusion
        fused = jnp.concatenate([x_goal, x_lidar], axis=-1)
        x = fused
        for i, hidden_size in enumerate(self.fusion_hidden_sizes):
            x = nn.Dense(hidden_size, name=f'fusion_{i}')(x)
            x = nn.relu(x)

        trajectory_dim = 2 * self.trajectory_horizon
        trajectory = nn.Dense(trajectory_dim, name='trajectory_out')(x)
        trajectory = nn.tanh(trajectory)
        if self.scale_outputs:
            trajectory = trajectory * self.trajectory_scale

        if not input_is_batched:
            trajectory = trajectory[0]
        return trajectory


class SpectralNormDense(nn.Module):
    """Dense layer with spectral normalization (Miyato et al., 2018).
    
    Constrains the spectral norm of the weight matrix to 1, bounding
    the layer's Lipschitz constant. This makes the network output
    change smoothly with input changes, improving generalization
    across different obstacle densities.
    """
    features: int
    use_bias: bool = True
    
    @nn.compact
    def __call__(self, x):
        kernel = self.param('kernel', nn.initializers.lecun_normal(), 
                           (x.shape[-1], self.features))
        
        # Power iteration to estimate spectral norm (1 step)
        u = self.variable('spectral_norm', 'u', 
                          lambda: jax.random.normal(jax.random.PRNGKey(0), (self.features,)))
        u_val = u.value
        v = jnp.dot(kernel.T, u_val)
        v = v / (jnp.linalg.norm(v) + 1e-8)
        u_new = jnp.dot(kernel, v)
        u_new = u_new / (jnp.linalg.norm(u_new) + 1e-8)
        
        if not self.is_initializing():
            u.value = u_new
        
        sigma = jnp.dot(u_new, jnp.dot(kernel, v))
        kernel_normalized = kernel / (sigma + 1e-8)
        
        output = jnp.dot(x, kernel_normalized)
        if self.use_bias:
            bias = self.param('bias', nn.initializers.zeros, (self.features,))
            output = output + bias
        return output


class FourierLIDARTrajectoryNetwork(nn.Module):
    """NOVEL: Random Fourier Features on LIDAR for density-invariant navigation.
    
    Projects raw LIDAR distances through random Fourier features (sin/cos)
    before processing with MLP. This helps the network learn sharp
    decision boundaries in LIDAR space without overfitting to specific
    distance patterns.
    """
    goal_dim: int = 2
    num_lidar_beams: int = 64
    num_fourier_features: int = 128
    fourier_scale: float = 1.0
    trajectory_horizon: int = 10
    trajectory_scale: float = 5.0
    scale_outputs: bool = True
    hidden_sizes: Tuple[int, ...] = (256, 128)

    @nn.compact
    def __call__(self, observations):
        input_is_batched = observations.ndim == 2
        if not input_is_batched:
            observations = observations[None, :]

        goal = observations[:, :self.goal_dim]
        lidar = observations[:, self.goal_dim:self.goal_dim + self.num_lidar_beams]

        # Random Fourier Features: project LIDAR into higher-dim space
        # B is a fixed random matrix (not learned)
        B = self.param('fourier_B', 
                       lambda key, shape: jax.random.normal(key, shape) * self.fourier_scale,
                       (self.num_lidar_beams, self.num_fourier_features))
        projected = jnp.dot(lidar, B)  # (batch, num_fourier_features)
        fourier_features = jnp.concatenate([jnp.sin(projected), jnp.cos(projected)], axis=-1)
        # fourier_features: (batch, 2 * num_fourier_features) = (batch, 256)

        # Goal branch
        g = goal
        g = nn.Dense(64, name='goal_0')(g)
        g = nn.relu(g)
        g = nn.Dense(64, name='goal_1')(g)
        g = nn.relu(g)

        # Fuse goal + fourier features
        fused = jnp.concatenate([g, fourier_features], axis=-1)
        
        x = fused
        for i, h in enumerate(self.hidden_sizes):
            x = nn.Dense(h, name=f'fusion_{i}')(x)
            x = nn.relu(x)
        
        trajectory_dim = 2 * self.trajectory_horizon
        trajectory = nn.Dense(trajectory_dim, name='trajectory_out')(x)
        if self.scale_outputs:
            trajectory = nn.tanh(trajectory) * self.trajectory_scale

        if not input_is_batched:
            trajectory = trajectory[0]
        return trajectory
