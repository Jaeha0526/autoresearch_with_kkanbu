"""
Generalizability Tests for PIL Control MLP + Action History K=3 (V3, 75D, MAF=0.3 expert).

Cell ② of the round5 2x2 ablation:
  (MAF=0.3 | MAF=0.0) x (no hist | Hist K=3)
Direct velocity prediction (3D output) with the standard MLP architecture,
the standard MAF=0.3 expert (unimodal — always-forward), and 3-step action history.
Hyperparameters identical to every other round5 PIL Control variant so deltas
are attributable to the dataset alone.

Tests the model's generalizability across:
1. Room sizes: 10x10, 20x20, 30x30 (baseline), 40x40, 50x50
2. Obstacle densities: 0.01, 0.02, 0.04 (baseline), 0.08, 0.16
3. Obstacle shapes: circle (baseline), rectangle, ellipse, mixed
4. Obstacle sizes: 0.1, 0.3 (baseline), 0.5, 1.0 meter radius

Usage:
    python src/navigation/main.py evaluate \
        configs/Go1NavigationForestEnvV3/generalizability/pil_control_actionhist3/eval_generalizability.py
"""
from ml_collections import config_dict

# Environment name - V3 minimal 66D environment
ENV_NAME = "Go1NavigationForestEnvV3"

# Base environment config (identical to other round5 PIL Control variants)
def get_base_env_config():
    return config_dict.create(
        ctrl_dt=0.02,
        sim_dt=0.004,
        episode_length=3000,
        Kp=35.0,
        Kd=0.5,
        action_repeat=1,
        action_scale=0.5,
        history_len=1,
        soft_joint_pos_limit_factor=0.95,
        noise_config=config_dict.create(
            level=1.0,
            scales=config_dict.create(
                joint_pos=0.03,
                joint_vel=1.5,
                gyro=0.2,
                gravity=0.05,
                linvel=0.1,
            ),
        ),
        reward_config=config_dict.create(
            scales=config_dict.create(
                goal_reached=250,
                goal_progress=50,
                goal_distance=-0.01,
                collision=-10,
                boundary=-0.5,
                fall=-50,
            ),
            tracking_sigma=0.25,
            max_foot_height=0.1,
        ),
        pert_config=config_dict.create(
            enable=False,
            velocity_kick=[0.0, 3.0],
            kick_durations=[0.05, 0.2],
            kick_wait_times=[1.0, 3.0],
        ),
        command_config=config_dict.create(
            max_velocity=[1.5, 0.8, 1.2],
        ),
        room_config=config_dict.create(
            xml_path="src/navigation/xmls/scene_mjx_feetonly_flat_terrain.xml",
            room_xdim=30,
            room_ydim=30,
            wall_buffer=1.0
        ),
        goal_config=config_dict.create(
            goal_radius=0.5,
            max_goal_distance=None,
            min_goal_distance=1,
            max_goal_candidates=100,
        ),
        spawn_config=config_dict.create(
            method="uniform",
            distance_bias=0.0,
            max_spawn_candidates=100,
            max_rejection_attempts=100,
        ),
        obstacle_config=config_dict.create(
            intensity=1/25,  # 0.04 trees/m²
            boundary_safety_margin=0.5,
            max_obstacles=300,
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
        ),
        lidar_config=config_dict.create(
            num_beams=64,
            max_range=10,
        ),
        planner_config=config_dict.create(
            grid_resolution=0.2,
            max_iterations=100000,
        ),
        normalization_config=config_dict.create(
            reference_distance=30 * 2 ** 0.5,  # V3 reference distance (room diagonal)
        ),
        strategy="pure_rl",
        robot_radius=0.3,
        reference_distance=30 * 2 ** 0.5,
    )


ENV_CONFIG = get_base_env_config()

# Evaluation config for PIL Control MLP + Action History K=3
EVAL_CONFIG = config_dict.create(
    # PIL Control MLP + Hist3 checkpoint
    navigation_checkpoint="experiment_for_paper/round5/pil_control_actionhist3/training/bc_training_20260408_162524/checkpoints/best",
    locomotion_checkpoint="example_data/locomotion/Go1JoystickFlatTerrain_20251013_204628/training/checkpoints/000100270080",

    # Algorithm mode flags
    pil_mode=True,
    iql_mode=False,

    # Velocity policy (NOT trajectory)
    policy_type="velocity",

    # Action history at top level (velocity policies don't have trajectory_config)
    action_history_k=3,

    # Command smoothing (EMA) - disabled (parity with other variants)
    command_smoothing=config_dict.create(
        enabled=False,
        alpha=0.15,
        smooth_vx=False,
        smooth_vy=False,
        smooth_vyaw=True,
    ),

    # Evaluation settings
    num_envs=10,
    num_episodes_per_env=10,
    episode_length=3000,
    seed=2024,
    batch_size=None,

    # Default room settings
    room_xdim=30,
    room_ydim=30,

    # Legacy iterables (keep empty)
    intensities=[],
    intensity=None,
    circle_radii=[],
    circle_radius=None,

    # Shape config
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

    # Output
    results_dir="experiment_for_paper/round5/generalizability/pil_control_actionhist3",
    save_plots=True,
    plot_waypoints=False,
    num_trajectories_to_plot=12,

    # Metrics settings
    compute_all_metrics=True,
    distance_bins=[0, 5, 10, 15, 20, 25, 30, 35, 40, 45],

    # Display settings
    verbose=True,

    # Iterable test parameters (empty by default)
    room_sizes=[],
    shape_configs=[],
)
