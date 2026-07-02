"""
Generalizability config for PIL Control LIDAR Attention MAF0 (V5, FIXED action history).

Forks the broken-V5 PIL-Control Attention eval config; only the navigation
checkpoint + results_dir are changed to point at the fixed-actionhist artifacts
(see V5_BC_DATASET_BUG.md). The original broken-V5 config is preserved.
"""
from configs.Go1NavigationForestEnvV5.generalizability.pil_control_attention_maf0.eval_generalizability import (
    ENV_NAME,
    get_base_env_config,
    EVAL_CONFIG as BASE_EVAL_CONFIG,
)


ENV_CONFIG = get_base_env_config()

EVAL_CONFIG = BASE_EVAL_CONFIG.copy_and_resolve_references()

# Fixed-V5 PIL-Control Attention checkpoint (job 63496100)
EVAL_CONFIG.navigation_checkpoint = (
    "experiment_for_paper/round5-V5-env/pil_control_attention_maf0_fixed_actionhist/"
    "training/bc_training_20260505_132906/checkpoints/best"
)
EVAL_CONFIG.results_dir = (
    "experiment_for_paper/round5-V5-env/generalizability/pil_control_attention_maf0_fixed_actionhist"
)
