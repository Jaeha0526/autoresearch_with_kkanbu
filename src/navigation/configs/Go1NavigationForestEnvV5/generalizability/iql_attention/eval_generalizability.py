"""
Generalizability config for IQL + LIDAR Attention (V5, 75D).

V5-env evaluation of the IQL-Attention recipe trained on
astar_demos_30x30_v5_maf0_trajectories_iql.hdf5 (75D obs from V5 collection,
20D A*-planned trajectories used for path-following reward).

Apples-to-apples fork of the V2 round3 IQL-Attention recipe, with only the env
(V2 -> V5), dataset/checkpoint paths, and obs format updated for V5.

Eval-pipeline notes (V5_BC_DATASET_BUG.md, IQL section):
- pil_mode=False, iql_mode=True: the network outputs already-physical
  velocities (m/s), so the evaluator skips re-scaling; HierarchicalNavigationWrapper
  is also placed in raw_action_mode (via the patched evaluator that ORs
  pil_mode | iql_mode).
- action_history_k=0: V5 produces 75D obs natively with action history at
  obs[66:75], so the evaluator must NOT re-augment (would yield 84D obs).
- policy_type='velocity': IQL outputs 3D velocity directly (no Pure Pursuit).

Usage:
    python src/navigation/main.py evaluate \\
        configs/Go1NavigationForestEnvV5/generalizability/iql_attention/eval_generalizability.py
"""
from configs.Go1NavigationForestEnvV5.generalizability._base_env_config import (
    ENV_NAME,
    get_base_env_config,
)
from ml_collections import config_dict


ENV_CONFIG = get_base_env_config()

EVAL_CONFIG = config_dict.create(
    # IQL Attention V5 checkpoint (job 63506984, completed 2026-05-06 12:06:35)
    navigation_checkpoint=(
        "experiment_for_paper/round5-V5-env/offline_rl_attention/training/"
        "iql_20260506_083201/checkpoints/best"
    ),
    locomotion_checkpoint=(
        "example_data/locomotion/Go1JoystickFlatTerrain_20251013_204628/"
        "training/checkpoints/000100270080"
    ),

    # Algorithm mode: IQL outputs raw m/s velocity, skip wrapper scaling
    pil_mode=False,
    iql_mode=True,

    # Velocity policy.
    # action_history_k=0 because V5 env produces 75D obs natively (action
    # history baked in at positions 66:75). The evaluator must NOT re-augment.
    policy_type="velocity",
    action_history_k=0,

    # Command smoothing (off; matches round3 V2 IQL config)
    command_smoothing=config_dict.create(
        enabled=False,
        alpha=0.15,
        smooth_vx=False,
        smooth_vy=False,
        smooth_vyaw=True,
    ),

    strategy="pure_rl",

    # Eval settings (match V5 PIL eval cadence)
    num_envs=10,
    num_episodes_per_env=10,
    episode_length=3000,
    seed=2024,
    batch_size=None,

    room_xdim=30,
    room_ydim=30,

    intensities=[],
    intensity=None,
    circle_radii=[],
    circle_radius=None,

    shape_config=config_dict.create(
        circle_prob=1.0,
        rectangle_prob=0.0,
        ellipse_prob=0.0,
        circle_radius=0.3,
        rectangle_width=0.3,
        rectangle_length=0.3,
        ellipse_semi_major=0.3,
        ellipse_semi_minor=0.4,
    ),

    results_dir=(
        "experiment_for_paper/round5-V5-env/generalizability/iql_attention"
    ),
    save_plots=True,
    plot_waypoints=False,
    num_trajectories_to_plot=12,

    compute_all_metrics=True,
    distance_bins=[0, 5, 10, 15, 20, 25, 30, 35, 40, 45],
    verbose=True,

    room_sizes=[],
    shape_configs=[],
)
