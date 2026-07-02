"""
Generalizability config for PIL Trajectory LIDAR Attention MAF0 (V5, 75D).

V5-env evaluation of the PIL Trajectory Attention recipe trained on
astar_demos_30x30_v5_maf0_trajectories_h10.hdf5 (75D obs natively + 20D
waypoints, h=10, dt=0.5).

Trajectory policy: 20D waypoint output -> Pure Pursuit -> 3D velocity. Mirrors
round4-V3-env/pil_trajectory_attention_maf0_actionhist3, with only env (V3 -> V5)
and dataset/checkpoint paths changed.

Usage:
    python src/navigation/main.py evaluate \\
        configs/Go1NavigationForestEnvV5/generalizability/pil_trajectory_attention_maf0/eval_generalizability.py
"""
from configs.Go1NavigationForestEnvV5.generalizability._base_env_config import (
    ENV_NAME,
    get_base_env_config,
)
from ml_collections import config_dict


ENV_CONFIG = get_base_env_config()

EVAL_CONFIG = config_dict.create(
    # PIL Trajectory Attention V5 checkpoint (job 63491902 — STILL TRAINING; replace timestamp once done)
    navigation_checkpoint=(
        "experiment_for_paper/round5-V5-env/pil_trajectory_attention_maf0/"
        "training/checkpoints/best"  # TBD: update to bc_training_<TS>/checkpoints/best when training finishes
    ),
    locomotion_checkpoint=(
        "example_data/locomotion/Go1JoystickFlatTerrain_20251013_204628/"
        "training/checkpoints/000100270080"
    ),

    pil_mode=True,
    iql_mode=False,

    # Trajectory policy with Pure Pursuit
    policy_type="trajectory",
    trajectory_config=config_dict.create(
        trajectory_horizon=10,
        trajectory_scale=5.0,
        lookahead_index=5,
        max_speed=0.75,
        max_yaw_rate=0.75,
        goal_threshold=0.5,
        min_alignment_factor=0.0,  # match V3 PIL-Trajectory + collection MAF=0.0
        # action_history_k=0 because V5 env produces 75D obs natively (with action
        # history baked in). Setting >0 would make the evaluator double-append.
        action_history_k=0,
    ),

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
        "experiment_for_paper/round5-V5-env/generalizability/pil_trajectory_attention_maf0"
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
