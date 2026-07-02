"""
Conservative Q-Learning (CQL) Trainer for Offline RL.

CQL extends standard Q-learning with a conservative penalty that pushes down
Q-values for out-of-distribution (OOD) actions and pushes up Q-values for
in-dataset actions. This prevents the optimistic overestimation that causes
offline RL to diverge.

Key insight: The CQL penalty = logsumexp(Q(s, a_random)) - E[Q(s, a_data)]
regularizes Q-values to be conservative for unseen actions.

Losses:
- Q loss: MSE(Q(s,a), r + gamma * V(s')) + cql_alpha * cql_penalty
- V loss: L_tau(Q(s,a) - V(s)) where L_tau is expectile loss (same as IQL)
- Policy loss: AWR-style weighted regression (same as IQL)

Key hyperparameters:
- cql_alpha: Weight of the conservative penalty (higher = more conservative)
- cql_num_samples: Number of random actions per state for penalty estimation
- expectile (tau): Controls conservatism in value learning (same as IQL)
- temperature (beta): Inverse temperature for policy extraction (same as IQL)

Reference: Kumar et al., "Conservative Q-Learning for Offline Reinforcement
           Learning" (NeurIPS 2020)
"""

from typing import Any, Dict, Tuple, Optional
from functools import partial

import jax
import jax.numpy as jnp
import optax
from flax.training import train_state

from navigation.training.offline_rl.trainers.base_offline_rl_trainer import (
    BaseOfflineRLTrainer,
    soft_update,
)
from navigation.networks.critic_networks import create_critic, LIDARAttentionDoubleQNetwork
from navigation.networks.value_networks import create_value_network, LIDARAttentionValueNetwork
from navigation.networks.actor_networks import create_actor, LIDARAttentionGaussianActor


class CQLTrainer(BaseOfflineRLTrainer):
    """
    CQL trainer - Conservative offline RL.

    Networks (same as IQL):
    - Q(s, a): Double Q-network
    - V(s): Value network (learned via expectile regression)
    - pi(s): Stochastic policy (AWR-style extraction)

    Key difference from IQL: the Q-loss includes a conservative penalty
    that penalizes high Q-values for OOD actions sampled uniformly from
    the action space.
    """

    def __init__(
        self,
        # CQL-specific hyperparameters
        cql_alpha: float = 1.0,
        cql_num_samples: int = 10,
        # IQL-inherited hyperparameters
        expectile: float = 0.7,
        temperature: float = 3.0,
        # AWR tuning parameters
        awr_clip_min: float = 0.0,
        awr_clip_max: float = 5.0,
        awr_max_weight: float = 20.0,
        awr_normalize_weights: bool = True,
        # Network architecture
        critic_hidden_sizes: Tuple[int, ...] = (256, 256, 256),
        value_hidden_sizes: Tuple[int, ...] = (256, 256, 256),
        actor_hidden_sizes: Tuple[int, ...] = (256, 256),
        # LayerNorm for training stability
        use_layer_norm: bool = False,
        # LIDAR attention architecture
        use_attention: bool = False,
        lidar_hidden_size: int = 64,
        num_attention_heads: int = 4,
        # Base trainer args
        **kwargs
    ):
        """
        Initialize CQL trainer.

        Args:
            cql_alpha: Weight of conservative penalty (higher = more conservative)
            cql_num_samples: Number of random actions to sample per state for penalty
            expectile: Expectile tau for value learning (0.5-0.99, higher = more aggressive)
            temperature: Inverse temperature beta for policy extraction
            awr_clip_min: Minimum value for clipped advantage
            awr_clip_max: Maximum value for clipped advantage
            awr_max_weight: Maximum AWR weight to prevent instability
            awr_normalize_weights: Whether to normalize AWR weights by mean
            critic_hidden_sizes: Hidden layer sizes for Q-networks
            value_hidden_sizes: Hidden layer sizes for V-network
            actor_hidden_sizes: Hidden layer sizes for policy network
            use_layer_norm: Add LayerNorm before activations for stability
            use_attention: Use LIDAR attention feature extraction in all networks
            lidar_hidden_size: Hidden size for LIDAR attention branch
            num_attention_heads: Number of attention heads
            **kwargs: Arguments passed to BaseOfflineRLTrainer
        """
        self.cql_alpha = cql_alpha
        self.cql_num_samples = cql_num_samples
        self.expectile = expectile
        self.temperature = temperature
        self.awr_clip_min = awr_clip_min
        self.awr_clip_max = awr_clip_max
        self.awr_max_weight = awr_max_weight
        self.awr_normalize_weights = awr_normalize_weights
        self.critic_hidden_sizes = critic_hidden_sizes
        self.value_hidden_sizes = value_hidden_sizes
        self.actor_hidden_sizes = actor_hidden_sizes
        self.use_layer_norm = use_layer_norm
        self.use_attention = use_attention
        self.lidar_hidden_size = lidar_hidden_size
        self.num_attention_heads = num_attention_heads

        super().__init__(**kwargs)

    @property
    def _algorithm_name(self) -> str:
        return "cql"

    def _get_algorithm_config(self) -> Dict[str, Any]:
        """Return CQL-specific config for training summary."""
        return {
            'cql_alpha': self.cql_alpha,
            'cql_num_samples': self.cql_num_samples,
            'expectile': self.expectile,
            'temperature': self.temperature,
            'awr_clip_min': self.awr_clip_min,
            'awr_clip_max': self.awr_clip_max,
            'awr_max_weight': self.awr_max_weight,
            'awr_normalize_weights': self.awr_normalize_weights,
            'critic_hidden_sizes': self.critic_hidden_sizes,
            'value_hidden_sizes': self.value_hidden_sizes,
            'actor_hidden_sizes': self.actor_hidden_sizes,
            'use_layer_norm': self.use_layer_norm,
            'use_attention': self.use_attention,
            'lidar_hidden_size': self.lidar_hidden_size,
            'num_attention_heads': self.num_attention_heads,
        }

    def _init_networks(self):
        """Initialize Q, V, and policy networks (same architecture as IQL)."""
        print("\n" + "=" * 60)
        print("Initializing CQL Networks")
        print("=" * 60)

        # Split RNG keys
        self.rng, q_key, v_key, pi_key = jax.random.split(self.rng, 4)

        ln_str = " + LayerNorm" if self.use_layer_norm else ""
        attn_str = " + LIDARAttention" if self.use_attention else ""

        if self.use_attention:
            # Infer the attention obs split from the detected obs_format, NOT obs_dim
            # (a V5 k=1 obs is 69D and collides with legacy V2's 69D; and 75D had no
            # branch here at all). This also wires the action-history block (k*3 dims)
            # so the attention nets consume it.
            from navigation.networks.student_policy_network import infer_attention_obs_layout
            goal_dim, num_lidar_beams, action_history_dim = infer_attention_obs_layout(
                self.obs_dim, obs_format=self.obs_format
            )
            self.action_history_dim = action_history_dim  # persisted in checkpoint best_info
            print(f"  LIDAR Attention: goal_dim={goal_dim}, lidar_hidden={self.lidar_hidden_size}, "
                  f"heads={self.num_attention_heads}, action_history_dim={action_history_dim} (k={action_history_dim // 3})")

            attn_kwargs = dict(
                goal_dim=goal_dim,
                num_lidar_beams=num_lidar_beams,
                goal_hidden_sizes=(64, 64),
                lidar_hidden_size=self.lidar_hidden_size,
                num_attention_heads=self.num_attention_heads,
                action_history_dim=action_history_dim,
            )

            # Create attention Q-network (double Q)
            self.q_network = LIDARAttentionDoubleQNetwork(
                fusion_hidden_sizes=self.critic_hidden_sizes,
                **attn_kwargs,
            )
            dummy_obs = jnp.zeros((1, self.obs_dim))
            dummy_act = jnp.zeros((1, self.action_dim))
            q_params = self.q_network.init(q_key, dummy_obs, dummy_act)
            print(f"Q-network: {self.critic_hidden_sizes} (double){attn_str}")

            # Create attention V-network
            self.v_network = LIDARAttentionValueNetwork(
                fusion_hidden_sizes=self.value_hidden_sizes,
                **attn_kwargs,
            )
            v_params = self.v_network.init(v_key, dummy_obs)
            print(f"V-network: {self.value_hidden_sizes}{attn_str}")

            # Create attention policy network (stochastic)
            self.policy_network = LIDARAttentionGaussianActor(
                fusion_hidden_sizes=self.actor_hidden_sizes,
                action_size=self.action_dim,
                **attn_kwargs,
            )
            policy_params = self.policy_network.init(pi_key, dummy_obs)
            print(f"Policy network: {self.actor_hidden_sizes} (stochastic){attn_str}")

        else:
            # Create Q-network (double Q)
            self.q_network, q_params = create_critic(
                key=q_key,
                obs_size=self.obs_dim,
                action_size=self.action_dim,
                hidden_sizes=self.critic_hidden_sizes,
                double_q=True,
                use_layer_norm=self.use_layer_norm,
            )
            print(f"Q-network: {self.critic_hidden_sizes} (double){ln_str}")

            # Create V-network
            self.v_network, v_params = create_value_network(
                key=v_key,
                obs_size=self.obs_dim,
                hidden_sizes=self.value_hidden_sizes,
                use_layer_norm=self.use_layer_norm,
            )
            print(f"V-network: {self.value_hidden_sizes}{ln_str}")

            # Create policy network (stochastic for AWR)
            self.policy_network, policy_params = create_actor(
                key=pi_key,
                obs_size=self.obs_dim,
                action_size=self.action_dim,
                hidden_sizes=self.actor_hidden_sizes,
                stochastic=True,
                use_layer_norm=self.use_layer_norm,
            )
            print(f"Policy network: {self.actor_hidden_sizes} (stochastic){ln_str}")

        # Create optimizers
        if self.critic_weight_decay > 0:
            q_optimizer = optax.adamw(self.learning_rate, weight_decay=self.critic_weight_decay)
            v_optimizer = optax.adamw(self.learning_rate, weight_decay=self.critic_weight_decay)
            print(f"  Critic weight decay: {self.critic_weight_decay}")
        else:
            q_optimizer = optax.adam(self.learning_rate)
            v_optimizer = optax.adam(self.learning_rate)
        policy_optimizer = optax.adam(self.learning_rate)

        # Create train states
        self.q_state = train_state.TrainState.create(
            apply_fn=self.q_network.apply,
            params=q_params,
            tx=q_optimizer,
        )
        self.v_state = train_state.TrainState.create(
            apply_fn=self.v_network.apply,
            params=v_params,
            tx=v_optimizer,
        )
        self.policy_state = train_state.TrainState.create(
            apply_fn=self.policy_network.apply,
            params=policy_params,
            tx=policy_optimizer,
        )

        # Target Q-network
        self.target_q_params = q_params

        print(f"\nCQL hyperparameters:")
        print(f"  CQL alpha: {self.cql_alpha}")
        print(f"  CQL num_samples: {self.cql_num_samples}")
        print(f"  Expectile (tau): {self.expectile}")
        print(f"  Temperature (beta): {self.temperature}")
        print(f"  Conservative penalty pushes down OOD Q-values")

    def _update_optimizer_lr(self, new_lr: float):
        """Update all optimizers with new learning rate."""
        new_schedule = optax.constant_schedule(new_lr)

        for state_name in ['q_state', 'v_state', 'policy_state']:
            state = getattr(self, state_name)
            if state_name in ['q_state', 'v_state'] and self.critic_weight_decay > 0:
                new_optimizer = optax.adamw(new_schedule, weight_decay=self.critic_weight_decay)
            else:
                new_optimizer = optax.adam(new_schedule)
            new_opt_state = new_optimizer.init(state.params)
            setattr(self, state_name, train_state.TrainState(
                step=state.step,
                apply_fn=state.apply_fn,
                params=state.params,
                tx=new_optimizer,
                opt_state=new_opt_state,
            ))

    def _train_step(self, batch: Dict[str, jnp.ndarray]) -> Dict[str, float]:
        """Execute one CQL training step."""
        self.rng, step_key = jax.random.split(self.rng)

        (
            self.q_state,
            self.v_state,
            self.policy_state,
            self.target_q_params,
            metrics
        ) = _cql_train_step(
            q_state=self.q_state,
            v_state=self.v_state,
            policy_state=self.policy_state,
            target_q_params=self.target_q_params,
            batch=batch,
            rng=step_key,
            expectile=self.expectile,
            temperature=self.temperature,
            discount=self.discount,
            target_update_rate=self.target_update_rate,
            cql_alpha=self.cql_alpha,
            cql_num_samples=self.cql_num_samples,
            awr_clip_min=self.awr_clip_min,
            awr_clip_max=self.awr_clip_max,
            awr_max_weight=self.awr_max_weight,
            awr_normalize_weights=self.awr_normalize_weights,
            q_network=self.q_network,
            v_network=self.v_network,
            policy_network=self.policy_network,
        )

        return {k: float(v) for k, v in metrics.items()}

    def _evaluate(self, data: Dict[str, jnp.ndarray]) -> Dict[str, float]:
        """Evaluate on validation data. Uses batched processing to avoid GPU OOM."""
        n = data['observations'].shape[0]
        eval_batch_size = 8192

        if n <= eval_batch_size:
            return self._evaluate_batch(data)

        # Accumulate metrics across batches
        total_q_loss = 0.0
        total_v_loss = 0.0
        total_policy_loss = 0.0
        total_q_sum = 0.0
        total_v_sum = 0.0
        total_adv_sum = 0.0
        total_count = 0

        for start in range(0, n, eval_batch_size):
            end = min(start + eval_batch_size, n)
            batch = {k: v[start:end] for k, v in data.items()}
            batch_n = end - start

            q1, q2 = self.q_network.apply(
                self.q_state.params, batch['observations'], batch['actions'])
            q_values = jnp.minimum(q1, q2)

            v_values = self.v_network.apply(self.v_state.params, batch['observations'])
            next_v = self.v_network.apply(self.v_state.params, batch['next_observations'])
            targets = batch['rewards'] + self.discount * (1 - batch['dones']) * next_v

            total_q_loss += float(jnp.sum((q1 - targets) ** 2 + (q2 - targets) ** 2))

            diff = q_values - v_values
            total_v_loss += float(jnp.sum(jnp.where(
                diff > 0,
                self.expectile * diff ** 2,
                (1 - self.expectile) * diff ** 2
            )))

            mean, log_std = self.policy_network.apply(
                self.policy_state.params, batch['observations'])
            std = jnp.exp(log_std)
            log_probs = -0.5 * jnp.sum(
                jnp.square((batch['actions'] - mean) / std) + 2 * log_std + jnp.log(2 * jnp.pi),
                axis=-1
            )
            total_policy_loss += float(-jnp.sum(log_probs))

            total_q_sum += float(jnp.sum(q_values))
            total_v_sum += float(jnp.sum(v_values))
            total_adv_sum += float(jnp.sum(q_values - v_values))
            total_count += batch_n

        q_loss = total_q_loss / total_count
        v_loss = total_v_loss / total_count
        policy_loss = total_policy_loss / total_count

        return {
            'val_loss': float(q_loss + v_loss),
            'q_loss': float(q_loss),
            'v_loss': float(v_loss),
            'policy_loss': float(policy_loss),
            'q_mean': float(total_q_sum / total_count),
            'v_mean': float(total_v_sum / total_count),
            'advantage_mean': float(total_adv_sum / total_count),
        }

    def _evaluate_batch(self, data: Dict[str, jnp.ndarray]) -> Dict[str, float]:
        """Evaluate a single batch (fits in GPU memory)."""
        q1, q2 = self.q_network.apply(
            self.q_state.params, data['observations'], data['actions'])
        q_values = jnp.minimum(q1, q2)

        v_values = self.v_network.apply(self.v_state.params, data['observations'])

        next_v = self.v_network.apply(self.v_state.params, data['next_observations'])
        targets = data['rewards'] + self.discount * (1 - data['dones']) * next_v

        q_loss = jnp.mean((q1 - targets) ** 2 + (q2 - targets) ** 2)

        diff = q_values - v_values
        v_loss = jnp.mean(jnp.where(
            diff > 0,
            self.expectile * diff ** 2,
            (1 - self.expectile) * diff ** 2
        ))

        advantage = q_values - v_values

        mean, log_std = self.policy_network.apply(
            self.policy_state.params, data['observations'])
        std = jnp.exp(log_std)
        log_probs = -0.5 * jnp.sum(
            jnp.square((data['actions'] - mean) / std) + 2 * log_std + jnp.log(2 * jnp.pi),
            axis=-1
        )
        policy_loss = -jnp.mean(log_probs)

        return {
            'val_loss': float(q_loss + v_loss),
            'q_loss': float(q_loss),
            'v_loss': float(v_loss),
            'policy_loss': float(policy_loss),
            'q_mean': float(jnp.mean(q_values)),
            'v_mean': float(jnp.mean(v_values)),
            'advantage_mean': float(jnp.mean(advantage)),
        }

    def _get_checkpoint_data(self) -> Dict:
        """Return data to save in checkpoint."""
        config = {
            'cql_alpha': self.cql_alpha,
            'cql_num_samples': self.cql_num_samples,
            'expectile': self.expectile,
            'temperature': self.temperature,
            'critic_hidden_sizes': self.critic_hidden_sizes,
            'value_hidden_sizes': self.value_hidden_sizes,
            'actor_hidden_sizes': self.actor_hidden_sizes,
            'use_layer_norm': self.use_layer_norm,
            'architecture_type': 'lidar_attention' if self.use_attention else 'mlp',
        }
        if self.use_attention:
            config['lidar_hidden_size'] = self.lidar_hidden_size
            config['num_attention_heads'] = self.num_attention_heads
            config['goal_hidden_sizes'] = [64, 64]
            config['fusion_hidden_sizes'] = list(self.actor_hidden_sizes)
        data = {
            'q_params': self.q_state.params,
            'v_params': self.v_state.params,
            'policy_params': self.policy_state.params,
            'target_q_params': self.target_q_params,
            'config': config,
        }
        if self.normalize_actions:
            data['action_mean'] = self.action_mean
            data['action_std'] = self.action_std
        return data

    def _load_checkpoint_data(self, data: Dict):
        """Load from checkpoint data."""
        self.q_state = self.q_state.replace(params=data['q_params'])
        self.v_state = self.v_state.replace(params=data['v_params'])
        self.policy_state = self.policy_state.replace(params=data['policy_params'])
        self.target_q_params = data['target_q_params']


@partial(jax.jit, static_argnums=(11, 15, 16, 17, 18))  # cql_num_samples(11), awr_normalize(15), networks(16,17,18)
def _cql_train_step(
    q_state: train_state.TrainState,
    v_state: train_state.TrainState,
    policy_state: train_state.TrainState,
    target_q_params: dict,
    batch: Dict[str, jnp.ndarray],
    rng: jax.Array,
    expectile: float,
    temperature: float,
    discount: float,
    target_update_rate: float,
    cql_alpha: float,
    cql_num_samples: int,
    awr_clip_min: float,
    awr_clip_max: float,
    awr_max_weight: float,
    awr_normalize_weights: bool,
    q_network,
    v_network,
    policy_network,
) -> Tuple:
    """
    JIT-compiled CQL training step.

    Updates:
    1. V-network via expectile regression on Q (same as IQL)
    2. Q-network via TD learning + CQL conservative penalty
    3. Policy via AWR (advantage-weighted regression, same as IQL)
    4. Target Q via soft update
    """
    obs = batch['observations']
    actions = batch['actions']
    rewards = batch['rewards']
    next_obs = batch['next_observations']
    dones = batch['dones']

    rng, policy_key, cql_key = jax.random.split(rng, 3)
    batch_size = obs.shape[0]
    action_dim = actions.shape[1]

    # ========== 1. Update V-network (Expectile Regression) ==========
    # Identical to IQL: V learns to approximate max_a Q(s,a) via expectile regression
    def v_loss_fn(v_params):
        q1, q2 = q_network.apply(q_state.params, obs, actions)
        q_values = jax.lax.stop_gradient(jnp.minimum(q1, q2))

        v_values = v_network.apply(v_params, obs)

        diff = q_values - v_values
        loss = jnp.mean(jnp.where(
            diff > 0,
            expectile * diff ** 2,
            (1 - expectile) * diff ** 2
        ))

        return loss, {'v_loss': loss, 'v_mean': jnp.mean(v_values)}

    v_grads, v_info = jax.grad(v_loss_fn, has_aux=True)(v_state.params)
    v_state = v_state.apply_gradients(grads=v_grads)

    # ========== 2. Update Q-network (TD Learning + CQL Penalty) ==========
    def q_loss_fn(q_params):
        # Current Q-values for dataset actions
        q1, q2 = q_network.apply(q_params, obs, actions)

        # TD targets using V (same as IQL)
        next_v = v_network.apply(v_state.params, next_obs)
        targets = rewards + discount * (1 - dones) * next_v
        targets = jnp.clip(targets, -500.0, 500.0)

        # Standard TD loss
        td_loss = jnp.mean((q1 - targets) ** 2 + (q2 - targets) ** 2)

        # ---- CQL Conservative Penalty ----
        # Sample random actions uniformly from [-1, 1] for each state
        # Shape: (batch_size, cql_num_samples, action_dim)
        random_actions = jax.random.uniform(
            cql_key,
            shape=(batch_size, cql_num_samples, action_dim),
            minval=-1.0,
            maxval=1.0,
        )

        # Compute Q-values for random actions
        # Reshape for batch evaluation: (batch_size * cql_num_samples, obs_dim/action_dim)
        obs_repeated = jnp.repeat(obs, cql_num_samples, axis=0)  # (B*N, obs_dim)
        random_actions_flat = random_actions.reshape(-1, action_dim)  # (B*N, action_dim)

        rand_q1, rand_q2 = q_network.apply(q_params, obs_repeated, random_actions_flat)
        # Reshape back: (batch_size, cql_num_samples)
        rand_q1 = rand_q1.reshape(batch_size, cql_num_samples)
        rand_q2 = rand_q2.reshape(batch_size, cql_num_samples)

        # CQL penalty: logsumexp(Q(s, a_random)) - Q(s, a_data)
        # logsumexp over the random action samples for each state
        cql_penalty_q1 = jnp.mean(
            jax.scipy.special.logsumexp(rand_q1, axis=1) - q1
        )
        cql_penalty_q2 = jnp.mean(
            jax.scipy.special.logsumexp(rand_q2, axis=1) - q2
        )
        cql_penalty = cql_penalty_q1 + cql_penalty_q2

        # Total Q-loss = TD loss + alpha * CQL penalty
        q_loss = td_loss + cql_alpha * cql_penalty

        return q_loss, {
            'q_loss': q_loss,
            'td_loss': td_loss,
            'cql_penalty': cql_penalty,
            'q_mean': jnp.mean(jnp.minimum(q1, q2)),
        }

    q_grads, q_info = jax.grad(q_loss_fn, has_aux=True)(q_state.params)
    q_state = q_state.apply_gradients(grads=q_grads)

    # ========== 3. Update Policy (AWR - same as IQL) ==========
    def policy_loss_fn(policy_params):
        q1, q2 = q_network.apply(q_state.params, obs, actions)
        q_values = jax.lax.stop_gradient(jnp.minimum(q1, q2))
        v_values = jax.lax.stop_gradient(v_network.apply(v_state.params, obs))
        advantage = q_values - v_values

        advantage_clipped = jnp.clip(advantage, awr_clip_min, awr_clip_max)
        weights = jnp.exp(temperature * advantage_clipped)
        weights = jnp.clip(weights, 0.0, awr_max_weight)

        weights = jax.lax.cond(
            awr_normalize_weights,
            lambda w: w / (jnp.mean(w) + 1e-8),
            lambda w: w,
            weights
        )

        mean, log_std = policy_network.apply(policy_params, obs)
        std = jnp.exp(log_std)
        log_probs = -0.5 * jnp.sum(
            jnp.square((actions - mean) / std) + 2 * log_std + jnp.log(2 * jnp.pi),
            axis=-1
        )

        policy_loss = -jnp.mean(weights * log_probs)

        return policy_loss, {
            'policy_loss': policy_loss,
            'advantage_mean': jnp.mean(advantage),
            'weights_mean': jnp.mean(weights),
        }

    policy_grads, policy_info = jax.grad(policy_loss_fn, has_aux=True)(policy_state.params)
    policy_state = policy_state.apply_gradients(grads=policy_grads)

    # ========== 4. Soft update target Q-network ==========
    new_target_q_params = soft_update(q_state.params, target_q_params, target_update_rate)

    # Combine metrics
    metrics = {
        'q_loss': q_info['q_loss'],
        'td_loss': q_info['td_loss'],
        'cql_penalty': q_info['cql_penalty'],
        'v_loss': v_info['v_loss'],
        'policy_loss': policy_info['policy_loss'],
        'q_mean': q_info['q_mean'],
        'v_mean': v_info['v_mean'],
        'advantage_mean': policy_info['advantage_mean'],
        'weights_mean': policy_info['weights_mean'],
        'total_loss': q_info['q_loss'] + v_info['v_loss'] + policy_info['policy_loss'],
    }

    return q_state, v_state, policy_state, new_target_q_params, metrics
