"""
Value Networks for Offline RL algorithms (IQL).

Implements:
- ValueNetwork: V(s) -> scalar for IQL's expectile regression

Architecture follows the existing QNetwork pattern:
- MLP with Swish activation
- Configurable hidden layer sizes
- JIT-compatible forward pass
"""

from typing import Tuple
from flax import linen as nn
import jax
import jax.numpy as jnp


class ValueNetwork(nn.Module):
    """
    Value network: V(s) -> scalar.

    Takes only state (no action) and outputs a value estimate.
    Used in IQL for expectile regression.

    Attributes:
        hidden_layer_sizes: Tuple of hidden layer sizes (default: (256, 256, 256))
        use_layer_norm: Whether to apply LayerNorm before activations for stability
    """
    hidden_layer_sizes: Tuple[int, ...] = (256, 256, 256)
    use_layer_norm: bool = False

    @nn.compact
    def __call__(self, observations: jnp.ndarray) -> jnp.ndarray:
        """
        Compute V-value for observations.

        Args:
            observations: Batch of observations with shape (batch_size, obs_dim)

        Returns:
            v_values: V-values with shape (batch_size,)
        """
        x = observations

        # Hidden layers with optional LayerNorm and Swish activation
        for size in self.hidden_layer_sizes:
            x = nn.Dense(size)(x)
            if self.use_layer_norm:
                x = nn.LayerNorm()(x)  # LayerNorm before activation per NeurIPS 2023 paper
            x = nn.swish(x)

        # Output scalar V-value
        v_value = nn.Dense(1)(x)
        return jnp.squeeze(v_value, axis=-1)


class LIDARAttentionValueNetwork(nn.Module):
    """
    Value network with LIDAR attention: V(s) -> scalar.

    Uses LIDARAttentionFeatureExtractor on observations, then passes
    attended features through MLP to produce state value.

    Attributes:
        goal_dim: Number of goal-related features
        num_lidar_beams: Number of LIDAR beams
        goal_hidden_sizes: Hidden sizes for goal branch
        lidar_hidden_size: Hidden size for LIDAR branch
        num_attention_heads: Number of attention heads
        fusion_hidden_sizes: Hidden sizes for post-fusion MLP
    """
    goal_dim: int = 5
    num_lidar_beams: int = 64
    goal_hidden_sizes: Tuple[int, ...] = (64, 64)
    lidar_hidden_size: int = 64
    num_attention_heads: int = 4
    fusion_hidden_sizes: Tuple[int, ...] = (256, 256, 256)
    normalize_pooling: bool = False
    action_history_dim: int = 0  # K*3 for K previous commands; 0 = disabled

    @nn.compact
    def __call__(self, observations: jnp.ndarray) -> jnp.ndarray:
        """
        Compute V-value using attended features.

        Args:
            observations: Batch of observations (batch_size, obs_dim)

        Returns:
            v_values: V-values with shape (batch_size,)
        """
        from navigation.networks.student_policy_network import LIDARAttentionFeatureExtractor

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

        x = fused
        for i, size in enumerate(self.fusion_hidden_sizes):
            x = nn.Dense(size, name=f'fusion_{i}')(x)
            x = nn.swish(x)

        v_value = nn.Dense(1, name='v_out')(x)
        return jnp.squeeze(v_value, axis=-1)


def create_value_network(
    key: jax.Array,
    obs_size: int,
    hidden_sizes: Tuple[int, ...] = (256, 256, 256),
    use_layer_norm: bool = False,
) -> Tuple[nn.Module, dict]:
    """
    Factory function to create and initialize value network.

    Args:
        key: JAX random key for parameter initialization
        obs_size: Size of observation space
        hidden_sizes: Tuple of hidden layer sizes
        use_layer_norm: If True, add LayerNorm before activations for stability

    Returns:
        network: Initialized V-network module
        params: Initialized network parameters (Flax PyTree)

    Example:
        >>> key = jax.random.PRNGKey(0)
        >>> network, params = create_value_network(key, obs_size=70)
        >>> obs = jnp.zeros((32, 70))
        >>> v = network.apply(params, obs)
        >>> v.shape
        (32,)
    """
    network = ValueNetwork(
        hidden_layer_sizes=hidden_sizes,
        use_layer_norm=use_layer_norm
    )

    # Initialize parameters with dummy input
    dummy_obs = jnp.zeros((1, obs_size))
    params = network.init(key, dummy_obs)

    return network, params
