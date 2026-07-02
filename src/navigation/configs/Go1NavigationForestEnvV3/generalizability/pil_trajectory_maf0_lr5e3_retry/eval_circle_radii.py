"""
Obstacle Size (Circle Radius) Generalizability Test for PIL Trajectory MAF0 LR=5e-3 retry seed=123 (V3).

Tests: 0.1, 0.5, 1.0 meter radius (baseline 0.3m excluded)

Usage:
    python src/navigation/main.py evaluate \
        configs/Go1NavigationForestEnvV3/generalizability/pil_trajectory_maf0_lr5e3_retry/eval_circle_radii.py
"""
from configs.Go1NavigationForestEnvV3.generalizability.pil_trajectory_maf0_lr5e3_retry.eval_generalizability import (
    ENV_NAME,
    get_base_env_config,
    EVAL_CONFIG as BASE_EVAL_CONFIG,
    _algo_config,
)
from ml_collections import config_dict

ENV_CONFIG = get_base_env_config()

EVAL_CONFIG = BASE_EVAL_CONFIG.copy_and_resolve_references()
EVAL_CONFIG.results_dir = f"experiment_for_paper/round4-V3-env/generalizability/{_algo_config['results_subdir']}/obstacle_size"
EVAL_CONFIG.circle_radii = [0.1, 0.5, 1.0]
EVAL_CONFIG.room_sizes = []
EVAL_CONFIG.shape_configs = []
EVAL_CONFIG.intensities = []
