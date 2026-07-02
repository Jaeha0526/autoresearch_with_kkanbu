"""Validation config with reduced parallel environments for testing."""
from .improved_angular_tracking_config import *

# Override to use fewer environments for validation
# Must satisfy: batch_size * num_minibatches = num_envs
RL_CONFIG.num_envs = 512  # Reduced from 8192 (same as navigation)
RL_CONFIG.batch_size = 16  # batch_size * 32 minibatches = 512
