"""
Generalizability config for IQL MLP (V5, 75D), retrained with V2's working knobs.

This config evaluates the V5 IQL MLP checkpoint trained with V2-IQL-MLP's
exact stabilizing hyperparams (γ=0.95, critic_weight_decay=1e-4, num_steps=1M),
which fixed the divergence seen with the default iql_optimal_config.yaml
settings (γ=0.99, no weight decay) — see V5_BC_DATASET_BUG.md / IQL section.

Network: vanilla MLP (no attention). Sees full 75D obs → [256,256] actor.

Usage:
    python src/navigation/main.py evaluate \\
        configs/Go1NavigationForestEnvV5/generalizability/iql_mlp/eval_generalizability.py
"""
from configs.Go1NavigationForestEnvV5.generalizability._base_env_config import (
    ENV_NAME,
    get_base_env_config,
)
from ml_collections import config_dict


ENV_CONFIG = get_base_env_config()

EVAL_CONFIG = config_dict.create(
    # IQL MLP V5 (V2 knobs) checkpoint - job 63514675, completed 2026-05-06 22:31:33
    navigation_checkpoint=(
        "experiment_for_paper/round5-V5-env/offline_rl_v2knobs/training/"
        "iql_20260506_203557/checkpoints/best"
    ),
    locomotion_checkpoint=(
        "example_data/locomotion/Go1JoystickFlatTerrain_20251013_204628/"
        "training/checkpoints/000100270080"
    ),

    pil_mode=False,
    iql_mode=True,

    policy_type="velocity",
    action_history_k=0,

    command_smoothing=config_dict.create(
        enabled=False,
        alpha=0.15,
        smooth_vx=False,
        smooth_vy=False,
        smooth_vyaw=True,
    ),

    strategy="pure_rl",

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
        "experiment_for_paper/round5-V5-env/generalizability/iql_mlp_v2knobs"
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
