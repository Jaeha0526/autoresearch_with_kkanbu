"""Eval config for PIL Control hyperparameter experiments (LR + architecture).

Used by run_evaluation.sh scripts which sed-replace PLACEHOLDER_CHECKPOINT
with the actual checkpoint path for each trained model.

Simplified generalizability tests:
- Room sizes: 10x10, 30x30 (baseline), 50x50
- Densities: 0.04 (baseline), 0.08, 0.16
"""
from configs.Go1NavigationForestEnvV3.generalizability.eval_generalizability import (
    ENV_NAME,
    get_base_env_config,
    EVAL_CONFIG as BASE_EVAL_CONFIG,
)

ENV_CONFIG = get_base_env_config()
EVAL_CONFIG = BASE_EVAL_CONFIG.copy_and_resolve_references()

# Checkpoint - replaced per-model by run_evaluation.sh
EVAL_CONFIG.navigation_checkpoint = "PLACEHOLDER_CHECKPOINT"

# PIL control mode
EVAL_CONFIG.pil_mode = True
EVAL_CONFIG.iql_mode = False

# Staging results dir - results copied to per-model output dir by run_evaluation.sh
EVAL_CONFIG.results_dir = "data/navigation/imitation/evaluation/forest/pil_control/_eval_staging"

# Simplified generalizability tests:
# Room sizes: 10x10, 30x30 (baseline), 50x50
EVAL_CONFIG.room_sizes = [
    {"name": "room_size/room_10x10", "room_xdim": 10, "room_ydim": 10},
    {"name": "room_size/room_30x30", "room_xdim": 30, "room_ydim": 30},
    {"name": "room_size/room_50x50", "room_xdim": 50, "room_ydim": 50},
]

# Densities: 0.04 (baseline), 0.08, 0.16
EVAL_CONFIG.intensities = [0.04, 0.08, 0.16]

# No shape or obstacle size tests
EVAL_CONFIG.shape_configs = []
