"""
Actor Networks (Policy) for Offline RL algorithms.

Implements:
- DeterministicActor: pi(s) -> a for TD3+BC (deterministic policy)
- GaussianActor: pi(s) -> N(mu, sigma) for IQL/CQL (stochastic policy)

Both support velocity (3D) and trajectory (20D) action spaces.
"""

from typing import Tuple, Optional
from flax import linen as nn
import jax
import jax.numpy as jnp


class DeterministicActor(nn.Module):
    """
    Deterministic policy: pi(s) -> a.

    Uses tanh squashing for bounded actions.
    Supports action scaling to match expert velocity ranges.

    Attributes:
        hidden_layer_sizes: Tuple of hidden layer sizes (default: (256, 256))
        action_size: Dimension of action space (default: 3 for velocity)
        scale_outputs: Whether to scale tanh outputs to action ranges
        action_scales: Scaling factors for each action dimension
        action_offsets: Offset to add after scaling
        use_layer_norm: Whether to apply LayerNorm before activations for stability
    """
    hidden_layer_sizes: Tuple[int, ...] = (256, 256)
    action_size: int = 3
    scale_outputs: bool = True
    action_scales: Tuple[float, ...] = (0.75, 0.6, 1.2)  # [vx, vy, vyaw]
    action_offsets: Tuple[float, ...] = (0.75, 0.0, 0.0)  # [vx, vy, vyaw]
    use_layer_norm: bool = False

    @nn.compact
    def __call__(self, observations: jnp.ndarray) -> jnp.ndarray:
        """
        Compute deterministic action for observations.

        Args:
            observations: Batch of observations with shape (batch_size, obs_dim)

        Returns:
            actions: Batch of actions with shape (batch_size, action_dim)
        """
        x = observations

        # Hidden layers with optional LayerNorm and Swish activation
        for size in self.hidden_layer_sizes:
            x = nn.Dense(size)(x)
            if self.use_layer_norm:
                x = nn.LayerNorm()(x)  # LayerNorm before activation per NeurIPS 2023 paper
            x = nn.swish(x)

        # Output layer with Tanh activation for bounded actions
        actions = nn.Dense(self.action_size)(x)
        actions = nn.tanh(actions)  # Bound to [-1, 1]

        # Optional scaling to match expert action ranges
        if self.scale_outputs:
            scales = jnp.array(self.action_scales)
            offsets = jnp.array(self.action_offsets)
            actions = actions * scales + offsets

        return actions


class GaussianActor(nn.Module):
    """
    Stochastic Gaussian policy: pi(s) -> N(mu, sigma).

    Outputs mean and log_std for reparameterized sampling.
    Used for algorithms that benefit from entropy regularization.

    Attributes:
        hidden_layer_sizes: Tuple of hidden layer sizes (default: (256, 256))
        action_size: Dimension of action space (default: 3)
        log_std_min: Minimum log standard deviation (default: -20)
        log_std_max: Maximum log standard deviation (default: 2)
        state_dependent_std: If True, learn std as function of state;
                            else use separate learnable parameters
        use_layer_norm: Whether to apply LayerNorm before activations for stability
    """
    hidden_layer_sizes: Tuple[int, ...] = (256, 256)
    action_size: int = 3
    log_std_min: float = -5.0  # was -20: floor of -20 -> std~2e-9 -> AWR/NLL loss
                               # explodes at init for unlucky seeds -> actor blows
                               # up -> policy collapses. -5 -> std floor ~0.0067.
    log_std_max: float = 2.0
    state_dependent_std: bool = True
    use_layer_norm: bool = False

    @nn.compact
    def __call__(
        self,
        observations: jnp.ndarray
    ) -> Tuple[jnp.ndarray, jnp.ndarray]:
        """
        Compute mean and log_std for Gaussian policy.

        Args:
            observations: Batch of observations with shape (batch_size, obs_dim)

        Returns:
            mean: Action mean with shape (batch_size, action_dim)
            log_std: Log standard deviation with shape (batch_size, action_dim)
        """
        x = observations

        # Hidden layers with optional LayerNorm and Swish activation
        for size in self.hidden_layer_sizes:
            x = nn.Dense(size)(x)
            if self.use_layer_norm:
                x = nn.LayerNorm()(x)  # LayerNorm before activation per NeurIPS 2023 paper
            x = nn.swish(x)

        # Mean output with tanh squashing
        mean = nn.Dense(self.action_size)(x)
        mean = nn.tanh(mean)

        # Log standard deviation
        if self.state_dependent_std:
            log_std = nn.Dense(self.action_size)(x)
        else:
            # Learnable parameters independent of state
            log_std = self.param(
                'log_std',
                nn.initializers.zeros,
                (self.action_size,)
            )
            log_std = jnp.broadcast_to(log_std, mean.shape)

        # Clip log_std to prevent numerical issues
        log_std = jnp.clip(log_std, self.log_std_min, self.log_std_max)

        return mean, log_std

    def sample(
        self,
        observations: jnp.ndarray,
        rng: jax.Array
    ) -> Tuple[jnp.ndarray, jnp.ndarray]:
        """
        Sample action from Gaussian distribution using reparameterization.

        Args:
            observations: Batch of observations with shape (batch_size, obs_dim)
            rng: JAX random key for sampling

        Returns:
            actions: Sampled actions with shape (batch_size, action_dim)
            log_probs: Log probabilities with shape (batch_size,)
        """
        mean, log_std = self(observations)
        std = jnp.exp(log_std)

        # Reparameterized sample: action = mean + std * noise
        noise = jax.random.normal(rng, mean.shape)
        actions = mean + std * noise

        # Compute log probability (Gaussian)
        # log p(a) = -0.5 * sum((a - mu)^2 / sigma^2 + 2*log(sigma) + log(2*pi))
        log_probs = -0.5 * jnp.sum(
            jnp.square((actions - mean) / std) + 2 * log_std + jnp.log(2 * jnp.pi),
            axis=-1
        )

        return actions, log_probs

    def sample_with_tanh(
        self,
        observations: jnp.ndarray,
        rng: jax.Array,
        action_scales: Optional[Tuple[float, ...]] = None,
        action_offsets: Optional[Tuple[float, ...]] = None,
    ) -> Tuple[jnp.ndarray, jnp.ndarray]:
        """
        Sample action with tanh squashing and optional scaling.

        This is the full SAC-style sampling with log probability correction
        for the tanh transformation.

        Args:
            observations: Batch of observations with shape (batch_size, obs_dim)
            rng: JAX random key for sampling
            action_scales: Optional scaling factors for bounded actions
            action_offsets: Optional offsets for asymmetric action ranges

        Returns:
            actions: Sampled and squashed actions with shape (batch_size, action_dim)
            log_probs: Log probabilities with tanh correction with shape (batch_size,)
        """
        mean, log_std = self(observations)
        std = jnp.exp(log_std)

        # Reparameterized sample in unbounded space
        noise = jax.random.normal(rng, mean.shape)
        unbounded_actions = mean + std * noise

        # Tanh squashing
        actions = nn.tanh(unbounded_actions)

        # Log probability with tanh correction
        # log p(tanh(u)) = log p(u) - sum(log(1 - tanh(u)^2))
        log_probs = -0.5 * jnp.sum(
            jnp.square((unbounded_actions - mean) / std) + 2 * log_std + jnp.log(2 * jnp.pi),
            axis=-1
        )
        # Tanh correction (numerically stable)
        log_probs -= jnp.sum(
            jnp.log(1 - jnp.square(actions) + 1e-6),
            axis=-1
        )

        # Optional scaling to match action ranges
        if action_scales is not None:
            scales = jnp.array(action_scales)
            offsets = jnp.array(action_offsets) if action_offsets is not None else jnp.zeros_like(scales)
            actions = actions * scales + offsets

        return actions, log_probs


class LIDARAttentionGaussianActor(nn.Module):
    """
    Stochastic Gaussian actor with LIDAR attention feature extraction.

    Uses LIDARAttentionFeatureExtractor as backbone, then produces
    mean and log_std for a Gaussian policy over velocity actions.

    Attributes:
        goal_dim: Number of goal-related features
        num_lidar_beams: Number of LIDAR beams
        goal_hidden_sizes: Hidden sizes for goal branch
        lidar_hidden_size: Hidden size for LIDAR branch
        num_attention_heads: Number of attention heads
        fusion_hidden_sizes: Hidden sizes for fusion MLP
        action_size: Dimension of action space (default: 3)
        log_std_min: Minimum log standard deviation
        log_std_max: Maximum log standard deviation
        state_dependent_std: If True, learn std as function of state
    """
    goal_dim: int = 5
    num_lidar_beams: int = 64
    goal_hidden_sizes: Tuple[int, ...] = (64, 64)
    lidar_hidden_size: int = 64
    num_attention_heads: int = 4
    fusion_hidden_sizes: Tuple[int, ...] = (256, 256)
    action_size: int = 3
    log_std_min: float = -5.0  # was -20 (see GaussianActor): prevents near-zero
                               # variance -> AWR loss explosion -> actor collapse.
    log_std_max: float = 2.0
    state_dependent_std: bool = True
    normalize_pooling: bool = False
    action_history_dim: int = 0  # K*3 for K previous commands; 0 = disabled

    @nn.compact
    def __call__(
        self,
        observations: jnp.ndarray
    ) -> Tuple[jnp.ndarray, jnp.ndarray]:
        """
        Compute mean and log_std for Gaussian policy using attended features.

        Args:
            observations: Observations with shape (batch_size, obs_dim) or (obs_dim,)

        Returns:
            mean: Action mean with shape (batch_size, action_dim) or (action_dim,)
            log_std: Log standard deviation with same shape as mean
        """
        from navigation.networks.student_policy_network import LIDARAttentionFeatureExtractor

        # Handle both batched and unbatched inputs
        input_is_batched = observations.ndim == 2
        if not input_is_batched:
            observations = observations[None, :]

        fused = LIDARAttentionFeatureExtractor(
            goal_dim=self.goal_dim,
            num_lidar_beams=self.num_lidar_beams,
            goal_hidden_sizes=self.goal_hidden_sizes,
            lidar_hidden_size=self.lidar_hidden_size,
            num_attention_heads=self.num_attention_heads,
            normalize_pooling=self.normalize_pooling,
            action_history_dim=self.action_history_dim,
            name='feature_extractor'
        )(observations)

        # Fusion MLP
        x = fused
        for i, size in enumerate(self.fusion_hidden_sizes):
            x = nn.Dense(size, name=f'fusion_{i}')(x)
            x = nn.swish(x)

        # Mean output with tanh squashing
        mean = nn.Dense(self.action_size, name='mean')(x)
        mean = nn.tanh(mean)

        # Log standard deviation
        if self.state_dependent_std:
            log_std = nn.Dense(self.action_size, name='log_std')(x)
        else:
            log_std = self.param('log_std', nn.initializers.zeros, (self.action_size,))
            log_std = jnp.broadcast_to(log_std, mean.shape)

        log_std = jnp.clip(log_std, self.log_std_min, self.log_std_max)

        if not input_is_batched:
            mean = mean.squeeze(0)
            log_std = log_std.squeeze(0)

        return mean, log_std

    def sample(
        self,
        observations: jnp.ndarray,
        rng: jax.Array
    ) -> Tuple[jnp.ndarray, jnp.ndarray]:
        """Sample action from Gaussian distribution using reparameterization."""
        mean, log_std = self(observations)
        std = jnp.exp(log_std)
        noise = jax.random.normal(rng, mean.shape)
        actions = mean + std * noise
        log_probs = -0.5 * jnp.sum(
            jnp.square((actions - mean) / std) + 2 * log_std + jnp.log(2 * jnp.pi),
            axis=-1
        )
        return actions, log_probs

    def sample_with_tanh(
        self,
        observations: jnp.ndarray,
        rng: jax.Array,
        action_scales: Optional[Tuple[float, ...]] = None,
        action_offsets: Optional[Tuple[float, ...]] = None,
    ) -> Tuple[jnp.ndarray, jnp.ndarray]:
        """Sample action with tanh squashing and optional scaling."""
        mean, log_std = self(observations)
        std = jnp.exp(log_std)
        noise = jax.random.normal(rng, mean.shape)
        unbounded_actions = mean + std * noise
        actions = nn.tanh(unbounded_actions)
        log_probs = -0.5 * jnp.sum(
            jnp.square((unbounded_actions - mean) / std) + 2 * log_std + jnp.log(2 * jnp.pi),
            axis=-1
        )
        log_probs -= jnp.sum(jnp.log(1 - jnp.square(actions) + 1e-6), axis=-1)
        if action_scales is not None:
            scales = jnp.array(action_scales)
            offsets = jnp.array(action_offsets) if action_offsets is not None else jnp.zeros_like(scales)
            actions = actions * scales + offsets
        return actions, log_probs


def create_actor(
    key: jax.Array,
    obs_size: int,
    action_size: int = 3,
    hidden_sizes: Tuple[int, ...] = (256, 256),
    stochastic: bool = False,
    scale_outputs: bool = True,
    action_scales: Tuple[float, ...] = (0.75, 0.6, 1.2),
    action_offsets: Tuple[float, ...] = (0.75, 0.0, 0.0),
    use_layer_norm: bool = False,
) -> Tuple[nn.Module, dict]:
    """
    Factory function to create and initialize actor network.

    Args:
        key: JAX random key for parameter initialization
        obs_size: Size of observation space
        action_size: Size of action space (default: 3 for velocity)
        hidden_sizes: Tuple of hidden layer sizes
        stochastic: If True, create GaussianActor; else DeterministicActor
        scale_outputs: Whether to scale outputs (deterministic actor only)
        action_scales: Scaling factors for actions
        action_offsets: Offset for asymmetric action ranges
        use_layer_norm: If True, add LayerNorm before activations for stability

    Returns:
        network: Initialized actor network module
        params: Initialized network parameters (Flax PyTree)

    Example:
        >>> key = jax.random.PRNGKey(0)
        >>> network, params = create_actor(key, obs_size=70, action_size=3)
        >>> obs = jnp.zeros((32, 70))
        >>> actions = network.apply(params, obs)
        >>> actions.shape
        (32, 3)
    """
    if stochastic:
        network = GaussianActor(
            hidden_layer_sizes=hidden_sizes,
            action_size=action_size,
            use_layer_norm=use_layer_norm,
        )
    else:
        network = DeterministicActor(
            hidden_layer_sizes=hidden_sizes,
            action_size=action_size,
            scale_outputs=scale_outputs,
            action_scales=action_scales,
            action_offsets=action_offsets,
            use_layer_norm=use_layer_norm,
        )

    # Initialize parameters with dummy input
    dummy_obs = jnp.zeros((1, obs_size))
    params = network.init(key, dummy_obs)

    return network, params


def create_trajectory_actor(
    key: jax.Array,
    obs_size: int = 70,
    trajectory_horizon: int = 10,
    hidden_sizes: Tuple[int, ...] = (256, 256),
    trajectory_scale: float = 5.0,
    use_layer_norm: bool = False,
) -> Tuple[DeterministicActor, dict]:
    """
    Create actor for trajectory prediction (20D output for 10 waypoints).

    Args:
        key: JAX random key for parameter initialization
        obs_size: Size of observation space (default: 70 for forest)
        trajectory_horizon: Number of waypoints (default: 10)
        hidden_sizes: Tuple of hidden layer sizes
        trajectory_scale: Max waypoint distance in meters
        use_layer_norm: If True, add LayerNorm before activations for stability

    Returns:
        network: Initialized DeterministicActor for trajectory prediction
        params: Initialized network parameters

    Example:
        >>> key = jax.random.PRNGKey(0)
        >>> network, params = create_trajectory_actor(key)
        >>> obs = jnp.zeros((32, 70))
        >>> trajectories = network.apply(params, obs)
        >>> trajectories.shape
        (32, 20)  # 10 waypoints * 2 coordinates
    """
    action_size = 2 * trajectory_horizon
    # For trajectory, all dimensions scale the same way
    action_scales = tuple([trajectory_scale] * action_size)
    action_offsets = tuple([0.0] * action_size)

    network = DeterministicActor(
        hidden_layer_sizes=hidden_sizes,
        action_size=action_size,
        scale_outputs=True,
        action_scales=action_scales,
        action_offsets=action_offsets,
        use_layer_norm=use_layer_norm,
    )

    # Initialize parameters with dummy input
    dummy_obs = jnp.zeros((1, obs_size))
    params = network.init(key, dummy_obs)

    return network, params
