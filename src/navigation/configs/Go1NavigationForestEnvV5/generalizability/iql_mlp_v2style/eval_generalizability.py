"""
V5 IQL MLP eval with V2-STYLE wrapper scaling (raw_action_mode=False).

This is a probe to test whether the V5 IQL MLP underperformance (~12% at
training density) is caused by the V5-style raw_action_mode=True (wrapper
passes network output through unchanged → effective speed ~0.85 m/s) vs the
V2-style raw_action_mode=False (wrapper × max_velocity → effective speed
~1.27 m/s, the convention V2 IQL eval used).

If V2-style scoring is significantly higher, the issue was the eval-time
action scale, not the model. If similar low scores, the model itself is
brittle in V5.

Inherits from `iql_mlp/eval_generalizability.py` and only overrides
raw_action_mode + results_dir.
"""
from configs.Go1NavigationForestEnvV5.generalizability.iql_mlp.eval_generalizability import (
    ENV_NAME, get_base_env_config, EVAL_CONFIG as BASE_EVAL_CONFIG,
)


ENV_CONFIG = get_base_env_config()

EVAL_CONFIG = BASE_EVAL_CONFIG.copy_and_resolve_references()

# V2-style wrapper scaling: wrapper × max_velocity before locomotion.
# Note: V5's action_history slot in obs[66:75] will then be SCALED at runtime
# (~1.27 instead of training's ~0.85), creating distribution shift in those
# dims. Whether MLP IQL is more robust to this distribution shift than to
# the slow-speed regime under raw_action_mode=True is what this probe answers.
EVAL_CONFIG.raw_action_mode = False

# Separate results_dir to avoid clobbering the raw_action_mode=True results
EVAL_CONFIG.results_dir = (
    "experiment_for_paper/round5-V5-env/generalizability/iql_mlp_v2style"
)
