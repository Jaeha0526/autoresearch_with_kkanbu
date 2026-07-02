"""
Generalizability Tests for PIL Trajectory LIDAR Attention MAF0 + Action History K=3 (V3, 75D).

Same as pil_trajectory_attention_maf0 but with 3-step action history appended to
observations (66D -> 75D). The policy sees its last 3 velocity commands to break
oscillatory indecision at high obstacle densities.

Tests the model's generalizability across:
1. Room sizes: 10x10, 20x20, 30x30 (baseline), 40x40, 50x50
2. Obstacle densities: 0.01, 0.02, 0.04 (baseline), 0.08, 0.16
3. Obstacle shapes: circle (baseline), rectangle, ellipse, mixed
4. Obstacle sizes: 0.1, 0.3 (baseline), 0.5, 1.0 meter radius

Usage:
    python src/navigation/main.py evaluate \
        configs/Go1NavigationForestEnvV3/generalizability/pil_trajectory_attention_maf0_actionhist3/eval_generalizability.py
"""
from configs.Go1NavigationForestEnvV3.generalizability.pil_trajectory_attention_maf0.eval_generalizability import (
    ENV_NAME,
    get_base_env_config,
    EVAL_CONFIG as BASE_EVAL_CONFIG,
)
from ml_collections import config_dict

ENV_CONFIG = get_base_env_config()

# Copy base MAF0 config and override for action history model
EVAL_CONFIG = BASE_EVAL_CONFIG.copy_and_resolve_references()

# Action history model checkpoint
EVAL_CONFIG.navigation_checkpoint = "experiment_for_paper/round4-V3-env/pil_trajectory_attention_maf0_actionhist3/training/checkpoints/best"

# Enable action history in trajectory config
EVAL_CONFIG.trajectory_config.action_history_k = 3

# Output directory
EVAL_CONFIG.results_dir = "experiment_for_paper/round4-V3-env/generalizability/pil_trajectory_attention_maf0_actionhist3"
