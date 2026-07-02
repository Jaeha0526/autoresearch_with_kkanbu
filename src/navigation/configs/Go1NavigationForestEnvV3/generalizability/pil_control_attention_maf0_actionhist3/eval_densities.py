"""
Obstacle Density Generalizability Test - PIL Control Attention MAF0 + Action History K=3 (V3).

Tests: 0.01, 0.02, 0.08, 0.16 intensity (0.04 baseline in eval_baseline.py)

Usage:
    python src/navigation/main.py evaluate \
        configs/Go1NavigationForestEnvV3/generalizability/pil_control_attention_maf0_actionhist3/eval_densities.py
"""
from configs.Go1NavigationForestEnvV3.generalizability.pil_control_attention_maf0_actionhist3.eval_generalizability import (
    ENV_NAME,
    get_base_env_config,
    EVAL_CONFIG as BASE_EVAL_CONFIG,
)
from ml_collections import config_dict

ENV_CONFIG = get_base_env_config()

# Copy base config and set densities
EVAL_CONFIG = BASE_EVAL_CONFIG.copy_and_resolve_references()
# Note: do NOT include "/density" here — main.py prepends "density/" to each test_name.
EVAL_CONFIG.results_dir = "experiment_for_paper/round5/generalizability/pil_control_attention_maf0_actionhist3"
EVAL_CONFIG.intensities = [0.01, 0.02, 0.08, 0.16]
EVAL_CONFIG.room_sizes = []
EVAL_CONFIG.shape_configs = []
