"""
Offline Reinforcement Learning for Navigation - IQL.

IQL (Implicit Q-Learning) learns policies from expert demonstrations
without environment interaction. Uses expectile regression to avoid
querying out-of-distribution actions.

Usage:
    python train_offline_rl.py iql data/demos.hdf5 --reward-type path_following
"""

from .trainers.iql_trainer import IQLTrainer
from .trainers.base_offline_rl_trainer import BaseOfflineRLTrainer

__all__ = [
    "IQLTrainer",
    "BaseOfflineRLTrainer",
]
