"""
Obstacle Shape Generalizability Test - PIL Control Attention MAF0 + Action History K=3 (V3).

Tests: rectangle, ellipse, mixed (circle baseline in eval_baseline.py)

Usage:
    python src/navigation/main.py evaluate \
        configs/Go1NavigationForestEnvV3/generalizability/pil_control_attention_maf0_actionhist3/eval_shapes.py
"""
from configs.Go1NavigationForestEnvV3.generalizability.pil_control_attention_maf0_actionhist3.eval_generalizability import (
    ENV_NAME,
    get_base_env_config,
    EVAL_CONFIG as BASE_EVAL_CONFIG,
)
from ml_collections import config_dict

ENV_CONFIG = get_base_env_config()

# Copy base config and set shape_configs
EVAL_CONFIG = BASE_EVAL_CONFIG.copy_and_resolve_references()
EVAL_CONFIG.results_dir = "experiment_for_paper/round5/generalizability/pil_control_attention_maf0_actionhist3/shape"
EVAL_CONFIG.shape_configs = [
    {"name": "shape_rectangle", "circle_prob": 0.0, "rectangle_prob": 1.0, "ellipse_prob": 0.0},
    {"name": "shape_ellipse", "circle_prob": 0.0, "rectangle_prob": 0.0, "ellipse_prob": 1.0},
    {"name": "shape_mixed", "circle_prob": 0.33, "rectangle_prob": 0.34, "ellipse_prob": 0.33},
]
EVAL_CONFIG.room_sizes = []
EVAL_CONFIG.intensities = []
