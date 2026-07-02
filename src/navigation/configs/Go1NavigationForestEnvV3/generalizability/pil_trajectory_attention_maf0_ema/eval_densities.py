"""
Obstacle Density Generalizability Test - LIDAR Attention MAF0 + EMA Smoothing (V3).

Same as pil_trajectory_attention_maf0 but with EMA command smoothing (alpha=0.15)
to reduce oscillatory indecision at high obstacle densities.

Tests: 0.01, 0.02, 0.08, 0.16 intensity

Usage:
    python src/navigation/main.py evaluate \
        configs/Go1NavigationForestEnvV3/generalizability/pil_trajectory_attention_maf0_ema/eval_densities.py
"""
from configs.Go1NavigationForestEnvV3.generalizability.pil_trajectory_attention_maf0.eval_generalizability import (
    ENV_NAME,
    get_base_env_config,
    EVAL_CONFIG as BASE_EVAL_CONFIG,
)
from ml_collections import config_dict

ENV_CONFIG = get_base_env_config()

EVAL_CONFIG = BASE_EVAL_CONFIG.copy_and_resolve_references()
EVAL_CONFIG.results_dir = "experiment_for_paper/round4-V3-env/generalizability/pil_trajectory_attention_maf0_ema/density"
EVAL_CONFIG.intensities = [0.01, 0.02, 0.08, 0.16]
EVAL_CONFIG.room_sizes = []
EVAL_CONFIG.shape_configs = []

# Enable EMA command smoothing
EVAL_CONFIG.command_smoothing.enabled = True
EVAL_CONFIG.command_smoothing.alpha = 0.15
EVAL_CONFIG.command_smoothing.smooth_vyaw = True
