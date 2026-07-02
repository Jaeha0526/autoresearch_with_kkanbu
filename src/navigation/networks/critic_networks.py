"""
Q-Networks (Critic) for Offline RL algorithms.

Implements:
- QNetwork: Single Q(s, a) -> scalar for basic Q-learning
- DoubleQNetwork: Twin Q-networks for CQL, TD3+BC (min-Q trick)

Architecture follows the existing StudentPolicyNetwork pattern:
- MLP with Swish activation
- Configurable hidden layer sizes
- JIT-compatible forward pass
"""

from typing import Tuple
from flax import linen as nn
import jax
import jax.numpy as jnp


class QNetwork(nn.Module):
    """
    Single Q-network: Q(s, a) -> scalar.

    Concatenates state and action, passes through MLP to produce Q-value.

    Attributes:
        hidden_layer_sizes: Tuple of hidden layer sizes (default: (256, 256, 256))
        use_layer_norm: Whether to apply LayerNorm before activations for stability
    """
    hidden_layer_sizes: Tuple[int, ...] = (256, 256, 256)
    use_layer_norm: bool = False

    @nn.compact
    def __call__(self, observations: jnp.ndarray, actions: jnp.ndarray) -> jnp.ndarray:
        """
        Compute Q-value for (observation, action) pairs.

        Args:
            observations: Batch of observations with shape (batch_size, obs_dim)
            actions: Batch of actions with shape (batch_size, action_dim)

        Returns:
            q_values: Q-values with shape (batch_size,)
        """
        # Concatenate state and action
        x = jnp.concatenate([observations, actions], axis=-1)

        # Hidden layers with optional LayerNorm and Swish activation
        for size in self.hidden_layer_sizes:
            x = nn.Dense(size)(x)
            if self.use_layer_norm:
                x = nn.LayerNorm()(x)  # LayerNorm before activation per NeurIPS 2023 paper
            x = nn.swish(x)

        # Output scalar Q-value
        q_value = nn.Dense(1)(x)
        return jnp.squeeze(q_value, axis=-1)


class DoubleQNetwork(nn.Module):
    """
    Double Q-network for CQL and TD3+BC.

    Two independent Q-networks sharing the same architecture.
    Returns (Q1, Q2) tuple for min/clipped double-Q learning.

    Attributes:
        hidden_layer_sizes: Tuple of hidden layer sizes (default: (256, 256, 256))
        use_layer_norm: Whether to apply LayerNorm before activations for stability
    """
    hidden_layer_sizes: Tuple[int, ...] = (256, 256, 256)
    use_layer_norm: bool = False

    def setup(self):
        """Initialize two independent Q-networks."""
        self.q1 = QNetwork(
            hidden_layer_sizes=self.hidden_layer_sizes,
            use_layer_norm=self.use_layer_norm
        )
        self.q2 = QNetwork(
            hidden_layer_sizes=self.hidden_layer_sizes,
            use_layer_norm=self.use_layer_norm
        )

    def __call__(
        self,
        observations: jnp.ndarray,
        actions: jnp.ndarray
    ) -> Tuple[jnp.ndarray, jnp.ndarray]:
        """
        Compute Q-values from both networks.

        Args:
            observations: Batch of observations with shape (batch_size, obs_dim)
            actions: Batch of actions with shape (batch_size, action_dim)

        Returns:
            q1_values: Q-values from first network with shape (batch_size,)
            q2_values: Q-values from second network with shape (batch_size,)
        """
        q1 = self.q1(observations, actions)
        q2 = self.q2(observations, actions)
        return q1, q2

    def q1_forward(
        self,
        observations: jnp.ndarray,
        actions: jnp.ndarray
    ) -> jnp.ndarray:
        """Forward pass through Q1 only (useful for policy updates)."""
        return self.q1(observations, actions)

    def min_q(
        self,
        observations: jnp.ndarray,
        actions: jnp.ndarray
    ) -> jnp.ndarray:
        """Return minimum of Q1 and Q2 (conservative estimate)."""
        q1, q2 = self(observations, actions)
        return jnp.minimum(q1, q2)


class LIDARAttentionQNetwork(nn.Module):
    """
    Q-network with LIDAR attention: Q(s, a) -> scalar.

    Uses LIDARAttentionFeatureExtractor on observations, then concatenates
    with actions and passes through MLP to produce Q-value.

    Attributes:
        goal_dim: Number of goal-related features
        num_lidar_beams: Number of LIDAR beams
        goal_hidden_sizes: Hidden sizes for goal branch
        lidar_hidden_size: Hidden size for LIDAR branch
        num_attention_heads: Number of attention heads
        fusion_hidden_sizes: Hidden sizes for post-fusion MLP
        normalize_pooling: Whether to normalize attention pooling (weighted mean vs sum)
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
    def __call__(self, observations: jnp.ndarray, actions: jnp.ndarray) -> jnp.ndarray:
        """
        Compute Q-value using attended features.

        Args:
            observations: Batch of observations (batch_size, obs_dim)
            actions: Batch of actions (batch_size, action_dim)

        Returns:
            q_values: Q-values with shape (batch_size,)
        """
        from navigation.networks.student_policy_network import LIDARAttentionFeatureExtractor

        obs_fused = LIDARAttentionFeatureExtractor(
            goal_dim=self.goal_dim,
            num_lidar_beams=self.num_lidar_beams,
            goal_hidden_sizes=self.goal_hidden_sizes,
            lidar_hidden_size=self.lidar_hidden_size,
            num_attention_heads=self.num_attention_heads,
            normalize_pooling=self.normalize_pooling,
            action_history_dim=self.action_history_dim,
            name='feature_extractor'
        )(observations)
        fused = jnp.concatenate([obs_fused, actions], axis=-1)

        x = fused
        for i, size in enumerate(self.fusion_hidden_sizes):
            x = nn.Dense(size, name=f'fusion_{i}')(x)
            x = nn.swish(x)

        q_value = nn.Dense(1, name='q_out')(x)
        return jnp.squeeze(q_value, axis=-1)


class LIDARAttentionDoubleQNetwork(nn.Module):
    """
    Double Q-network with LIDAR attention for IQL/CQL.

    Two independent attention Q-networks for min-Q trick.
    """
    goal_dim: int = 5
    num_lidar_beams: int = 64
    goal_hidden_sizes: Tuple[int, ...] = (64, 64)
    lidar_hidden_size: int = 64
    num_attention_heads: int = 4
    fusion_hidden_sizes: Tuple[int, ...] = (256, 256, 256)
    normalize_pooling: bool = False
    action_history_dim: int = 0  # K*3 for K previous commands; 0 = disabled

    def setup(self):
        self.q1 = LIDARAttentionQNetwork(
            goal_dim=self.goal_dim,
            num_lidar_beams=self.num_lidar_beams,
            goal_hidden_sizes=self.goal_hidden_sizes,
            lidar_hidden_size=self.lidar_hidden_size,
            num_attention_heads=self.num_attention_heads,
            fusion_hidden_sizes=self.fusion_hidden_sizes,
            normalize_pooling=self.normalize_pooling,
            action_history_dim=self.action_history_dim,
        )
        self.q2 = LIDARAttentionQNetwork(
            goal_dim=self.goal_dim,
            num_lidar_beams=self.num_lidar_beams,
            goal_hidden_sizes=self.goal_hidden_sizes,
            lidar_hidden_size=self.lidar_hidden_size,
            num_attention_heads=self.num_attention_heads,
            fusion_hidden_sizes=self.fusion_hidden_sizes,
            normalize_pooling=self.normalize_pooling,
            action_history_dim=self.action_history_dim,
        )

    def __call__(
        self,
        observations: jnp.ndarray,
        actions: jnp.ndarray
    ) -> Tuple[jnp.ndarray, jnp.ndarray]:
        q1 = self.q1(observations, actions)
        q2 = self.q2(observations, actions)
        return q1, q2

    def q1_forward(self, observations: jnp.ndarray, actions: jnp.ndarray) -> jnp.ndarray:
        return self.q1(observations, actions)

    def min_q(self, observations: jnp.ndarray, actions: jnp.ndarray) -> jnp.ndarray:
        q1, q2 = self(observations, actions)
        return jnp.minimum(q1, q2)


def create_critic(
    key: jax.Array,
    obs_size: int,
    action_size: int,
    hidden_sizes: Tuple[int, ...] = (256, 256, 256),
    double_q: bool = True,
    use_layer_norm: bool = False,
) -> Tuple[nn.Module, dict]:
    """
    Factory function to create and initialize critic network.

    Args:
        key: JAX random key for parameter initialization
        obs_size: Size of observation space
        action_size: Size of action space
        hidden_sizes: Tuple of hidden layer sizes
        double_q: If True, create DoubleQNetwork; else single QNetwork
        use_layer_norm: If True, add LayerNorm before activations for stability

    Returns:
        network: Initialized Q-network module
        params: Initialized network parameters (Flax PyTree)

    Example:
        >>> key = jax.random.PRNGKey(0)
        >>> network, params = create_critic(key, obs_size=70, action_size=3)
        >>> obs = jnp.zeros((32, 70))
        >>> actions = jnp.zeros((32, 3))
        >>> q1, q2 = network.apply(params, obs, actions)
        >>> q1.shape
        (32,)
    """
    if double_q:
        network = DoubleQNetwork(
            hidden_layer_sizes=hidden_sizes,
            use_layer_norm=use_layer_norm
        )
    else:
        network = QNetwork(
            hidden_layer_sizes=hidden_sizes,
            use_layer_norm=use_layer_norm
        )

    # Initialize parameters with dummy input
    dummy_obs = jnp.zeros((1, obs_size))
    dummy_actions = jnp.zeros((1, action_size))
    params = network.init(key, dummy_obs, dummy_actions)

    return network, params


def get_num_parameters(params: dict) -> int:
    """
    Count the total number of parameters in the network.

    Args:
        params: Flax parameters PyTree

    Returns:
        Total number of trainable parameters
    """
    return sum(p.size for p in jax.tree_util.tree_leaves(params))
