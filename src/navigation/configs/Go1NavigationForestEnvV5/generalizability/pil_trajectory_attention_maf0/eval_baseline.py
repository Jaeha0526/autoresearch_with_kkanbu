"""Baseline (δ=0.04) density eval — PIL Trajectory Attention MAF0 (V5)."""
from configs.Go1NavigationForestEnvV5.generalizability.pil_trajectory_attention_maf0.eval_generalizability import (
    ENV_NAME,
    get_base_env_config,
    EVAL_CONFIG as BASE_EVAL_CONFIG,
)


ENV_CONFIG = get_base_env_config()

EVAL_CONFIG = BASE_EVAL_CONFIG.copy_and_resolve_references()
EVAL_CONFIG.intensities = [0.04]
EVAL_CONFIG.room_sizes = []
EVAL_CONFIG.shape_configs = []
