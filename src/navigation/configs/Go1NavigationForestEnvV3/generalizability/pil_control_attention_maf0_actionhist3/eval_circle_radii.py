"""
Obstacle Size (Circle Radius) Generalizability Test - PIL Control Attention MAF0 + Action History K=3 (V3).

Tests: 0.1, 0.5, 1.0 meter radius (0.3m baseline in eval_baseline.py)

Usage:
    python src/navigation/main.py evaluate \
        configs/Go1NavigationForestEnvV3/generalizability/pil_control_attention_maf0_actionhist3/eval_circle_radii.py
"""
from configs.Go1NavigationForestEnvV3.generalizability.pil_control_attention_maf0_actionhist3.eval_generalizability import (
    ENV_NAME,
    get_base_env_config,
    EVAL_CONFIG as BASE_EVAL_CONFIG,
)
from ml_collections import config_dict

ENV_CONFIG = get_base_env_config()

# Copy base config and set circle_radii
EVAL_CONFIG = BASE_EVAL_CONFIG.copy_and_resolve_references()
EVAL_CONFIG.results_dir = "experiment_for_paper/round5/generalizability/pil_control_attention_maf0_actionhist3/obstacle_size"
EVAL_CONFIG.circle_radii = [0.1, 0.5, 1.0]
EVAL_CONFIG.room_sizes = []
EVAL_CONFIG.shape_configs = []
EVAL_CONFIG.intensities = []
