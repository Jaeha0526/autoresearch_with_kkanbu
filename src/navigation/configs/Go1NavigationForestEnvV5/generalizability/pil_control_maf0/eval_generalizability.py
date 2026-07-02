"""
Generalizability config for PIL Control MLP MAF0 (V5, 75D).

V5-env evaluation of the MLP PIL Control recipe (no LIDAR attention; same
512-256-128 MLP applied directly to the 75D obs). Data and locomotion paths
are the V5 analogs of round5/pil_control_maf0_actionhist3 (V3).

Usage:
    python src/navigation/main.py evaluate \\
        configs/Go1NavigationForestEnvV5/generalizability/pil_control_maf0/eval_generalizability.py
"""
from configs.Go1NavigationForestEnvV5.generalizability._base_env_config import (
    ENV_NAME,
    get_base_env_config,
)
from ml_collections import config_dict


ENV_CONFIG = get_base_env_config()

EVAL_CONFIG = config_dict.create(
    # PIL Control MLP V5 checkpoint (job 63491956 — resubmit after 63491901)
    navigation_checkpoint=(
        "experiment_for_paper/round5-V5-env/pil_control_maf0/"
        "training/bc_training_20260505_083021/checkpoints/best"
    ),
    locomotion_checkpoint=(
        "example_data/locomotion/Go1JoystickFlatTerrain_20251013_204628/"
        "training/checkpoints/000100270080"
    ),

    pil_mode=True,
    iql_mode=False,

    # NOTE: action_history_k=0 because V5 env produces 75D obs natively (with
    # action history baked in). Setting >0 makes the evaluator double-append.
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
        "experiment_for_paper/round5-V5-env/generalizability/pil_control_maf0"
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
