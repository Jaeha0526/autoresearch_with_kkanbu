"""
Room Size Generalizability Test - PIL Control Attention MAF0 + Action History K=3 (V3).

Tests: 10x10, 20x20, 40x40, 50x50 (30x30 baseline in eval_baseline.py)

Usage:
    python src/navigation/main.py evaluate \
        configs/Go1NavigationForestEnvV3/generalizability/pil_control_attention_maf0_actionhist3/eval_room_sizes.py
"""
from configs.Go1NavigationForestEnvV3.generalizability.pil_control_attention_maf0_actionhist3.eval_generalizability import (
    ENV_NAME,
    get_base_env_config,
    EVAL_CONFIG as BASE_EVAL_CONFIG,
)
from ml_collections import config_dict

ENV_CONFIG = get_base_env_config()

# Copy base config and set room_sizes
EVAL_CONFIG = BASE_EVAL_CONFIG.copy_and_resolve_references()
EVAL_CONFIG.results_dir = "experiment_for_paper/round5/generalizability/pil_control_attention_maf0_actionhist3"
EVAL_CONFIG.room_sizes = [
    {"name": "room_size/room_10x10", "room_xdim": 10, "room_ydim": 10},
    {"name": "room_size/room_20x20", "room_xdim": 20, "room_ydim": 20},
    {"name": "room_size/room_40x40", "room_xdim": 40, "room_ydim": 40},
    {"name": "room_size/room_50x50", "room_xdim": 50, "room_ydim": 50},
]
EVAL_CONFIG.intensities = []
EVAL_CONFIG.shape_configs = []
