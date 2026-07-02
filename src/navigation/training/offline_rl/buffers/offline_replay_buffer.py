"""
Offline Replay Buffer for loading HDF5 demonstration datasets.

Supports two data formats:
1. Velocity mode: HDF5 with 'observations' and 'actions' (3D velocities)
2. Trajectory mode: HDF5 with 'observations' and 'trajectories' (20D waypoints)
   - Velocities are derived from trajectory waypoints
   - Trajectories are stored for reward shaping

Adds support for:
- Rewards (computed from observations, optionally shaped by trajectories)
- Next observations (computed from episode structure)
- Done flags (terminal transitions at episode boundaries)
- Train/validation split
"""

from typing import Dict, Optional, Callable, Tuple
import h5py
import jax
import jax.numpy as jnp
import numpy as np


def derive_velocities_from_trajectory(
    trajectories: np.ndarray,
    waypoint_index: int = 0,
    dt: float = 0.5,
    max_speed: float = 1.0,
    max_yaw_rate: float = 1.0,
    yaw_gain: float = 2.0,
) -> np.ndarray:
    """
    Derive velocity commands from trajectory waypoints.

    Given trajectory waypoints in robot-relative frame, compute the velocity
    that would move the robot toward the target waypoint.

    Args:
        trajectories: (N, 2*H) array of waypoints [x1, y1, x2, y2, ..., xH, yH]
        waypoint_index: Which waypoint to target (0 = first, 1 = second, etc.)
        dt: Time step to waypoint (seconds)
        max_speed: Maximum linear speed (m/s)
        max_yaw_rate: Maximum angular velocity (rad/s)
        yaw_gain: Gain for yaw rate computation

    Returns:
        velocities: (N, 3) array of [vx, vy, vyaw]
    """
    n_samples = len(trajectories)

    # Extract target waypoint (in robot-relative frame: +x forward, +y left)
    idx = waypoint_index * 2
    dx = trajectories[:, idx]      # x component (forward)
    dy = trajectories[:, idx + 1]  # y component (left)

    # Distance to waypoint
    distance = np.sqrt(dx**2 + dy**2)

    # Angle to waypoint (in robot frame)
    angle = np.arctan2(dy, dx)

    # Compute speed: move toward waypoint, capped at max_speed
    # Speed is proportional to distance, assuming we want to reach in dt seconds
    speed = np.clip(distance / dt, 0.0, max_speed)

    # Velocity components in robot frame
    # vx = forward velocity, vy = lateral velocity
    vx = speed * np.cos(angle)
    vy = speed * np.sin(angle)

    # Yaw rate: proportional to angle to waypoint
    vyaw = np.clip(angle * yaw_gain, -max_yaw_rate, max_yaw_rate)

    # Stack into velocity array
    velocities = np.stack([vx, vy, vyaw], axis=1).astype(np.float32)

    return velocities


class OfflineReplayBuffer:
    """
    Offline replay buffer that loads from HDF5 and samples transitions.

    Key differences from online buffer:
    - No add() method - data is fixed
    - Precomputes next_observations and dones from episode structure
    - Supports reward computation from observations
    - Train/validation split for early stopping
    - Trajectory mode: derives velocities from waypoints, stores trajectories

    Attributes:
        train_data: Training transitions (s, a, r, s', done)
        val_data: Validation transitions for early stopping
        obs_dim: Dimension of observation space
        action_dim: Dimension of action space (always 3 for velocity output)
        trajectory_mode: Whether loaded from trajectory HDF5
    """

    def __init__(
        self,
        dataset_path: str,
        reward_fn: Optional[Callable] = None,
        validation_split: float = 0.1,
        seed: int = 0,
        # Trajectory mode parameters
        waypoint_index: int = 0,
        velocity_dt: float = 0.5,
        max_speed: float = 1.0,
        max_yaw_rate: float = 1.0,
    ):
        """
        Load dataset and prepare transitions.

        Args:
            dataset_path: Path to HDF5 file with demonstrations
            reward_fn: Function (obs, action, next_obs, done, trajectories) -> reward
                       If None, uses sparse goal-reaching reward
            validation_split: Fraction of data for validation (default: 0.1)
            seed: Random seed for train/val split
            waypoint_index: Which waypoint to use for velocity derivation (trajectory mode)
            velocity_dt: Time step for velocity derivation (trajectory mode)
            max_speed: Maximum speed for derived velocities (trajectory mode)
            max_yaw_rate: Maximum yaw rate for derived velocities (trajectory mode)
        """
        self.dataset_path = dataset_path
        self.reward_fn = reward_fn
        self.validation_split = validation_split
        self.seed = seed
        self.rng = np.random.RandomState(seed)

        # Trajectory mode parameters
        self.waypoint_index = waypoint_index
        self.velocity_dt = velocity_dt
        self.max_speed = max_speed
        self.max_yaw_rate = max_yaw_rate

        # Will be set during loading
        self.trajectory_mode = False
        self.trajectories = None  # Stored for reward shaping

        # Load and prepare data
        self._load_dataset()

    def _load_dataset(self):
        """Load HDF5 and construct (s, a, r, s', done) tuples."""
        print(f"Loading offline RL dataset from: {self.dataset_path}")

        with h5py.File(self.dataset_path, 'r') as f:
            observations = np.array(f['observations'])

            # Detect mode: trajectory or velocity
            if 'trajectories' in f:
                self.trajectory_mode = True
                trajectories = np.array(f['trajectories'])
                print(f"  Mode: TRAJECTORY (deriving velocities from waypoints)")
                print(f"  Trajectories: {trajectories.shape}")

                # Derive velocities from trajectories
                actions = derive_velocities_from_trajectory(
                    trajectories,
                    waypoint_index=self.waypoint_index,
                    dt=self.velocity_dt,
                    max_speed=self.max_speed,
                    max_yaw_rate=self.max_yaw_rate,
                )
                print(f"  Derived velocities: {actions.shape}")
                print(f"    vx range: [{actions[:, 0].min():.2f}, {actions[:, 0].max():.2f}]")
                print(f"    vy range: [{actions[:, 1].min():.2f}, {actions[:, 1].max():.2f}]")
                print(f"    vyaw range: [{actions[:, 2].min():.2f}, {actions[:, 2].max():.2f}]")
            else:
                self.trajectory_mode = False
                actions = np.array(f['actions'])
                trajectories = None
                print(f"  Mode: VELOCITY (using actions directly)")
                print(f"  Actions: {actions.shape}")

            # Episode structure
            if 'episode_starts' in f:
                episode_starts = np.array(f['episode_starts'])
            else:
                # If no episode structure, treat as single episode
                episode_starts = np.array([0, len(observations)])

        self.obs_dim = observations.shape[1]
        self.action_dim = actions.shape[1]  # Always 3 for velocity

        print(f"  Observations: {observations.shape}")
        print(f"  Episodes: {len(episode_starts) - 1}")

        # Construct transitions (s, a, s', done)
        n_transitions = len(observations) - (len(episode_starts) - 1)
        print(f"  Total transitions: {n_transitions}")

        # Build transition arrays
        obs_list = []
        action_list = []
        next_obs_list = []
        done_list = []
        traj_list = [] if self.trajectory_mode else None

        for ep_idx in range(len(episode_starts) - 1):
            start = episode_starts[ep_idx]
            end = episode_starts[ep_idx + 1]

            # All transitions except the last one in episode
            for i in range(start, end - 1):
                obs_list.append(observations[i])
                action_list.append(actions[i])
                next_obs_list.append(observations[i + 1])
                # Done only at last transition of episode
                done_list.append(i == end - 2)

                if self.trajectory_mode:
                    traj_list.append(trajectories[i])

        # Convert to arrays
        all_obs = np.array(obs_list, dtype=np.float32)
        all_actions = np.array(action_list, dtype=np.float32)
        all_next_obs = np.array(next_obs_list, dtype=np.float32)
        all_dones = np.array(done_list, dtype=np.float32)
        all_trajectories = np.array(traj_list, dtype=np.float32) if self.trajectory_mode else None

        # Store trajectories for reward computation
        self.trajectories = all_trajectories

        # Compute rewards
        if self.reward_fn is not None:
            if self.trajectory_mode:
                all_rewards = self.reward_fn(
                    all_obs, all_actions, all_next_obs, all_dones, all_trajectories
                )
            else:
                all_rewards = self.reward_fn(all_obs, all_actions, all_next_obs, all_dones)
        else:
            # Default: sparse goal-reaching reward from observation
            all_rewards = self._default_reward(all_obs, all_actions, all_next_obs, all_dones)

        all_rewards = np.array(all_rewards, dtype=np.float32)

        print(f"  Reward range: [{all_rewards.min():.2f}, {all_rewards.max():.2f}]")
        print(f"  Reward mean: {all_rewards.mean():.4f}")

        # Shuffle and split
        n_total = len(all_obs)
        indices = self.rng.permutation(n_total)
        n_val = int(n_total * self.validation_split)
        n_train = n_total - n_val

        train_indices = indices[:n_train]
        val_indices = indices[n_train:]

        # Store as JAX arrays
        self.train_data = {
            'observations': jnp.array(all_obs[train_indices]),
            'actions': jnp.array(all_actions[train_indices]),
            'rewards': jnp.array(all_rewards[train_indices]),
            'next_observations': jnp.array(all_next_obs[train_indices]),
            'dones': jnp.array(all_dones[train_indices]),
        }

        self.val_data = {
            'observations': jnp.array(all_obs[val_indices]),
            'actions': jnp.array(all_actions[val_indices]),
            'rewards': jnp.array(all_rewards[val_indices]),
            'next_observations': jnp.array(all_next_obs[val_indices]),
            'dones': jnp.array(all_dones[val_indices]),
        }

        # Store trajectories for train/val if in trajectory mode
        if self.trajectory_mode:
            self.train_data['trajectories'] = jnp.array(all_trajectories[train_indices])
            self.val_data['trajectories'] = jnp.array(all_trajectories[val_indices])

        print(f"  Train transitions: {n_train}")
        print(f"  Validation transitions: {n_val}")

    def _default_reward(
        self,
        observations: np.ndarray,
        actions: np.ndarray,
        next_observations: np.ndarray,
        dones: np.ndarray,
    ) -> np.ndarray:
        """
        Default sparse goal-reaching reward.

        Assumes observation format:
        - goal_direction: [0:2] unit vector toward goal
        - normalized_distance: [2] distance to goal / room_diagonal

        Reward: +10 when reaching goal (distance < threshold), else 0
        """
        # Extract normalized distance from observation
        # For forest env (70D): indices 0-1 are goal_dir, 2 is normalized_dist
        normalized_distances = observations[:, 2]

        # Convert normalized distance to approximate meters
        # Assuming room_diagonal ~ 14m (10x10 room)
        room_diagonal = 14.0
        distances = normalized_distances * room_diagonal

        # Sparse reward at goal
        goal_threshold = 0.5  # meters
        rewards = np.where(distances < goal_threshold, 10.0, 0.0)

        return rewards

    def sample(
        self,
        batch_size: int,
        rng: jax.Array
    ) -> Dict[str, jnp.ndarray]:
        """
        Sample random batch of transitions from training data.

        Args:
            batch_size: Number of transitions to sample
            rng: JAX random key

        Returns:
            batch: Dictionary with keys:
                - observations: (batch_size, obs_dim)
                - actions: (batch_size, action_dim)
                - rewards: (batch_size,)
                - next_observations: (batch_size, obs_dim)
                - dones: (batch_size,)
                - trajectories: (batch_size, traj_dim) [if trajectory mode]
        """
        n_train = len(self.train_data['observations'])
        indices = jax.random.randint(rng, (batch_size,), 0, n_train)

        batch = {
            'observations': self.train_data['observations'][indices],
            'actions': self.train_data['actions'][indices],
            'rewards': self.train_data['rewards'][indices],
            'next_observations': self.train_data['next_observations'][indices],
            'dones': self.train_data['dones'][indices],
        }

        if self.trajectory_mode:
            batch['trajectories'] = self.train_data['trajectories'][indices]

        return batch

    def sample_validation(
        self,
        batch_size: int,
        rng: jax.Array
    ) -> Dict[str, jnp.ndarray]:
        """Sample random batch from validation data."""
        n_val = len(self.val_data['observations'])
        indices = jax.random.randint(rng, (batch_size,), 0, n_val)

        batch = {
            'observations': self.val_data['observations'][indices],
            'actions': self.val_data['actions'][indices],
            'rewards': self.val_data['rewards'][indices],
            'next_observations': self.val_data['next_observations'][indices],
            'dones': self.val_data['dones'][indices],
        }

        if self.trajectory_mode:
            batch['trajectories'] = self.val_data['trajectories'][indices]

        return batch

    def get_all_train_data(self) -> Dict[str, jnp.ndarray]:
        """Return all training data."""
        return self.train_data

    def get_all_val_data(self) -> Dict[str, jnp.ndarray]:
        """Return all validation data."""
        return self.val_data

    @property
    def train_size(self) -> int:
        """Number of transitions in training set."""
        return len(self.train_data['observations'])

    @property
    def val_size(self) -> int:
        """Number of transitions in validation set."""
        return len(self.val_data['observations'])

    def get_stats(self) -> Dict:
        """Get dataset statistics for normalization."""
        return {
            'obs_mean': jnp.mean(self.train_data['observations'], axis=0),
            'obs_std': jnp.std(self.train_data['observations'], axis=0) + 1e-8,
            'action_mean': jnp.mean(self.train_data['actions'], axis=0),
            'action_std': jnp.std(self.train_data['actions'], axis=0) + 1e-8,
            'reward_mean': jnp.mean(self.train_data['rewards']),
            'reward_std': jnp.std(self.train_data['rewards']) + 1e-8,
        }
