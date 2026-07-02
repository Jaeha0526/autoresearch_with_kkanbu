"""PIL Trajectory Attention MAF0 (V5, FIXED action history) generalizability config."""
from configs.Go1NavigationForestEnvV5.generalizability.pil_trajectory_attention_maf0.eval_generalizability import (
    ENV_NAME, get_base_env_config, EVAL_CONFIG as BASE_EVAL_CONFIG,
)


ENV_CONFIG = get_base_env_config()
EVAL_CONFIG = BASE_EVAL_CONFIG.copy_and_resolve_references()
EVAL_CONFIG.navigation_checkpoint = (
    "experiment_for_paper/round5-V5-env/pil_trajectory_attention_maf0_fixed_actionhist/"
    "training/bc_trajectory_training_20260505_141704/checkpoints/best"
)
EVAL_CONFIG.results_dir = (
    "experiment_for_paper/round5-V5-env/generalizability/pil_trajectory_attention_maf0_fixed_actionhist"
)
