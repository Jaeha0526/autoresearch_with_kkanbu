"""
Baseline Evaluation for PIL Trajectory LIDAR Attention (training-distribution defaults).

Runs a single evaluation with the default config:
  30x30 room, 0.04 density, circle shape, 0.3m radius

This avoids redundant baseline evaluations in the individual sweep configs.

Usage:
    python src/navigation/main.py evaluate \
        configs/Go1NavigationForestEnvV3/generalizability/pil_trajectory_attention/eval_baseline.py
"""
from configs.Go1NavigationForestEnvV3.generalizability.pil_trajectory_attention.eval_generalizability import (
    ENV_NAME,
    get_base_env_config,
    EVAL_CONFIG as BASE_EVAL_CONFIG,
)
from ml_collections import config_dict

ENV_CONFIG = get_base_env_config()

# Copy base config - no sweep iterables, just the default config
EVAL_CONFIG = BASE_EVAL_CONFIG.copy_and_resolve_references()
EVAL_CONFIG.results_dir = "experiment_for_paper/round4-V3-env/generalizability/pil_trajectory_attention/baseline"
EVAL_CONFIG.intensities = []
EVAL_CONFIG.room_sizes = []
EVAL_CONFIG.shape_configs = []
