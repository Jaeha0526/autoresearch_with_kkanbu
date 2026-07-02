"""
Generalizability Tests for PIL Trajectory LIDAR Attention MAF0 (V3 Environment, 66D).

Same as pil_trajectory_attention but trained on data with min_alignment_factor=0.0
(allows in-place rotation). Evaluation also uses min_alignment_factor=0.0 in pure pursuit.

Tests the model's generalizability across:
1. Room sizes: 10x10, 20x20, 30x30 (baseline), 40x40, 50x50
2. Obstacle densities: 0.01, 0.02, 0.04 (baseline), 0.08, 0.16
3. Obstacle shapes: circle (baseline), rectangle, ellipse, mixed
4. Obstacle sizes: 0.1, 0.3 (baseline), 0.5, 1.0 meter radius

Usage:
    python src/navigation/main.py evaluate \
        configs/Go1NavigationForestEnvV3/generalizability/pil_trajectory_attention_maf0/eval_generalizability.py
"""
from ml_collections import config_dict

# Environment name - V3 minimal 66D environment
ENV_NAME = "Go1NavigationForestEnvV3"

# Base environment config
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
        reference_distance=30 * 2 ** 0.5,  # meters - fixed reference for scale-invariant normalization
    )


ENV_CONFIG = get_base_env_config()

# Evaluation config for LIDAR Attention model (MAF0)
EVAL_CONFIG = config_dict.create(
    # LIDAR Attention MAF0 model checkpoint
    navigation_checkpoint="experiment_for_paper/round4-V3-env/pil_trajectory_attention_maf0/training/checkpoints/best",
    locomotion_checkpoint="example_data/locomotion/Go1JoystickFlatTerrain_20251013_204628/training/checkpoints/000100270080",

    # Algorithm mode flags
    pil_mode=True,
    iql_mode=False,

    # Trajectory policy config
    policy_type="trajectory",
    trajectory_config=config_dict.create(
        trajectory_horizon=10,
        trajectory_scale=5.0,
        lookahead_index=5,
        max_speed=0.75,
        max_yaw_rate=0.75,
        goal_threshold=0.5,
        min_alignment_factor=0.0,  # Allow in-place rotation (matches training data)
    ),

    # Command smoothing (EMA) to reduce oscillatory indecision at high density.
    # See alternative/oscillation_problem_and_solutions.md for analysis.
    command_smoothing=config_dict.create(
        enabled=False,    # Set True to activate EMA smoothing
        alpha=0.15,       # Smoothing factor: small = heavy smoothing, 1.0 = no smoothing
        smooth_vx=False,  # Whether to smooth forward velocity
        smooth_vy=False,  # Whether to smooth lateral velocity
        smooth_vyaw=True, # Whether to smooth yaw rate (primary target)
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

    # Output - save to attention maf0 directory
    results_dir="experiment_for_paper/round4-V3-env/generalizability/pil_trajectory_attention_maf0",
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
