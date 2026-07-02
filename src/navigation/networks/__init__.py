# Neural network architectures for navigation

from .locomotion_policy_network import LocomotionPolicyNetwork
from .student_policy_network import (
    StudentPolicyNetwork, create_student_policy, get_num_parameters,
    PointNetTrajectoryNetwork, create_pointnet_trajectory_policy,
    DensityAwarePointNetTrajectoryNetwork, create_density_aware_pointnet_policy,
    CircularCNNTrajectoryNetwork, create_circular_cnn_trajectory_policy,
    PointNetAttentionTrajectoryNetwork, create_pointnet_attention_trajectory_policy,
)

# Offline RL networks (TD3+BC)
from .critic_networks import QNetwork, DoubleQNetwork, create_critic
from .actor_networks import DeterministicActor, GaussianActor, create_actor

__all__ = [
    "LocomotionPolicyNetwork",
    "StudentPolicyNetwork",
    "create_student_policy",
    "get_num_parameters",
    # Offline RL networks
    "QNetwork",
    "DoubleQNetwork",
    "create_critic",
    "DeterministicActor",
    "GaussianActor",
    "create_actor",
    # PointNet trajectory network
    "PointNetTrajectoryNetwork",
    "create_pointnet_trajectory_policy",
    # Density-aware PointNet trajectory network
    "DensityAwarePointNetTrajectoryNetwork",
    "create_density_aware_pointnet_policy",
    # Circular CNN trajectory network
    "CircularCNNTrajectoryNetwork",
    "create_circular_cnn_trajectory_policy",
    # PointNet + Attention trajectory network
    "PointNetAttentionTrajectoryNetwork",
    "create_pointnet_attention_trajectory_policy",
]
