"""
Generalizability Tests for PIL Trajectory MLP MAF0 + Action History K=3 (V3, 75D).

Same as pil_trajectory_maf0 but with 3-step action history appended to
observations (66D -> 75D). The policy sees its last 3 velocity commands to break
oscillatory indecision at high obstacle densities.

Usage:
    python src/navigation/main.py evaluate \
        configs/Go1NavigationForestEnvV3/generalizability/pil_trajectory_maf0_actionhist3/eval_generalizability.py
"""
from configs.Go1NavigationForestEnvV3.generalizability.pil_trajectory_maf0.eval_generalizability import (
    ENV_NAME,
    get_base_env_config,
    EVAL_CONFIG as BASE_EVAL_CONFIG,
)
from ml_collections import config_dict

ENV_CONFIG = get_base_env_config()

# Copy base MAF0 MLP config and override for action history model
EVAL_CONFIG = BASE_EVAL_CONFIG.copy_and_resolve_references()

# Action history model checkpoint
EVAL_CONFIG.navigation_checkpoint = "experiment_for_paper/round4-V3-env/pil_trajectory_maf0_actionhist3/training/checkpoints/best"

# Enable action history in trajectory config
EVAL_CONFIG.trajectory_config.action_history_k = 3

# Output directory
EVAL_CONFIG.results_dir = "experiment_for_paper/round4-V3-env/generalizability/pil_trajectory_maf0_actionhist3"
