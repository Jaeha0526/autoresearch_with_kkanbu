"""
Baseline Evaluation for PIL Trajectory MAF0 (training-distribution defaults).

Runs a single evaluation with the default config:
  30x30 room, 0.04 density, circle shape, 0.3m radius

Usage:
    python src/navigation/main.py evaluate \
        configs/Go1NavigationForestEnvV3/generalizability/pil_trajectory_maf0/eval_baseline.py
"""
from configs.Go1NavigationForestEnvV3.generalizability.pil_trajectory_maf0.eval_generalizability import (
    ENV_NAME,
    get_base_env_config,
    EVAL_CONFIG as BASE_EVAL_CONFIG,
    _algo_config,
)
from ml_collections import config_dict

ENV_CONFIG = get_base_env_config()

# Copy base config - no sweep iterables, just the default config
EVAL_CONFIG = BASE_EVAL_CONFIG.copy_and_resolve_references()
EVAL_CONFIG.results_dir = f"experiment_for_paper/round4-V3-env/generalizability/{_algo_config['results_subdir']}/baseline"
EVAL_CONFIG.intensities = []
EVAL_CONFIG.room_sizes = []
EVAL_CONFIG.shape_configs = []
