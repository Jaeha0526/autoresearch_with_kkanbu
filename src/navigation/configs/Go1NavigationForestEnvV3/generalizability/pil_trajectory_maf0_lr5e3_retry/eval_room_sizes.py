"""
Room Size Generalizability Test for PIL Trajectory MAF0 LR=5e-3 retry seed=123 (V3).

Tests: 10x10, 20x20, 40x40, 50x50 (30x30 baseline in eval_baseline.py)

Usage:
    python src/navigation/main.py evaluate \
        configs/Go1NavigationForestEnvV3/generalizability/pil_trajectory_maf0_lr5e3_retry/eval_room_sizes.py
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
EVAL_CONFIG.results_dir = f"experiment_for_paper/round4-V3-env/generalizability/{_algo_config['results_subdir']}"
EVAL_CONFIG.room_sizes = [
    {"name": "room_size/room_10x10", "room_xdim": 10, "room_ydim": 10},
    {"name": "room_size/room_20x20", "room_xdim": 20, "room_ydim": 20},
    {"name": "room_size/room_40x40", "room_xdim": 40, "room_ydim": 40},
    {"name": "room_size/room_50x50", "room_xdim": 50, "room_ydim": 50},
]
EVAL_CONFIG.intensities = []
EVAL_CONFIG.shape_configs = []
