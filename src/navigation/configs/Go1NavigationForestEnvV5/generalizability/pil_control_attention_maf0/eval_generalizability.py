"""
Generalizability config for PIL Control LIDAR Attention MAF0 (V5, 75D).

V5-env evaluation of the PIL Control Attention recipe trained on
astar_demos_30x30_v5_maf0_with_positions.hdf5 (75D obs natively from V5
collection: 2D goal + 64D LIDAR + 9D action history).

Velocity policy (3D output) with LIDAR self-attention and 9D action-history
branch. Apples-to-apples fork of the V3 round5/pil_control_attention_maf0_actionhist3
recipe, with only the env (V3 -> V5) and dataset/checkpoint paths changed.

Usage:
    python src/navigation/main.py evaluate \\
        configs/Go1NavigationForestEnvV5/generalizability/pil_control_attention_maf0/eval_generalizability.py
"""
from configs.Go1NavigationForestEnvV5.generalizability._base_env_config import (
    ENV_NAME,
    get_base_env_config,
)
from ml_collections import config_dict


ENV_CONFIG = get_base_env_config()

EVAL_CONFIG = config_dict.create(
    # PIL Control Attention V5 checkpoint (job 63491900)
    navigation_checkpoint=(
        "experiment_for_paper/round5-V5-env/pil_control_attention_maf0/"
        "training/bc_training_20260505_081332/checkpoints/best"
    ),
    locomotion_checkpoint=(
        "example_data/locomotion/Go1JoystickFlatTerrain_20251013_204628/"
        "training/checkpoints/000100270080"
    ),

    # Algorithm mode
    pil_mode=True,
    iql_mode=False,

    # Velocity policy.
    # NOTE: action_history_k=0 because V5 env produces 75D obs natively (with
    # action history baked in at positions 66:75). Setting >0 would make the
    # evaluator double-append a 9D cmd_history at runtime, producing 84D obs
    # that breaks the 75D normalizer/model. (V3 set action_history_k=3 because
    # its env returns only 66D and needed runtime augmentation.)
    policy_type="velocity",
    action_history_k=0,

    # Command smoothing (off by default; matches V3 PIL-Control config)
    command_smoothing=config_dict.create(
        enabled=False,
        alpha=0.15,
        smooth_vx=False,
        smooth_vy=False,
        smooth_vyaw=True,
    ),

    strategy="pure_rl",

    # Eval settings (match V3 PIL-Control config)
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
        "experiment_for_paper/round5-V5-env/generalizability/pil_control_attention_maf0"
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
