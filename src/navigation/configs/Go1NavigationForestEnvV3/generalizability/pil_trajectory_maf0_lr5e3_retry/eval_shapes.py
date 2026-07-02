"""
Obstacle Shape Generalizability Test for PIL Trajectory MAF0 LR=5e-3 retry seed=123 (V3).

Tests: rectangle, ellipse, mixed (circle baseline in eval_baseline.py)

Usage:
    python src/navigation/main.py evaluate \
        configs/Go1NavigationForestEnvV3/generalizability/pil_trajectory_maf0_lr5e3_retry/eval_shapes.py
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
EVAL_CONFIG.results_dir = f"experiment_for_paper/round4-V3-env/generalizability/{_algo_config['results_subdir']}/shape"
EVAL_CONFIG.shape_configs = [
    {"name": "shape_rectangle", "circle_prob": 0.0, "rectangle_prob": 1.0, "ellipse_prob": 0.0},
    {"name": "shape_ellipse", "circle_prob": 0.0, "rectangle_prob": 0.0, "ellipse_prob": 1.0},
    {"name": "shape_mixed", "circle_prob": 0.33, "rectangle_prob": 0.34, "ellipse_prob": 0.33},
]
EVAL_CONFIG.room_sizes = []
EVAL_CONFIG.intensities = []
