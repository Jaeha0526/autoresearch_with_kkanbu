"""
Evaluation config for Offline RL (IQL) checkpoints trained on offline-rl-round1 branch.

Uses Go1NavigationForestEnvRoomNorm which has room-based observation normalization,
compatible with checkpoints trained on the offline-rl-round1 branch.

IMPORTANT: IQL is trained on raw expert actions, so the network output IS the action
directly - no max_velocity scaling needed (unlike PIL which needs scaling).
"""
from ml_collections import config_dict
from datetime import datetime

# Environment name - use room-norm version for offline-rl-round1 compatibility
ENV_NAME = "Go1NavigationForestEnvV3"
ALGORITHM_NAME = "offline_rl_iql_room_norm"
CHECKPOINT_PATH = "experiment_for_paper/round3/results/offline_rl/training/iql_20251222_210139/checkpoints/best"
EPISODE_LENGTH = 10000
ROOM_XDIM = 30
ROOM_YDIM = 30
diagonal_distance = (ROOM_XDIM**2 + ROOM_YDIM**2) ** 0.5
DISTANCE_BINS = [5 * i for i in range(0, round(diagonal_distance // 5) + 1)]
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
SUB_DIR = f"evaluation_{timestamp}_{ROOM_XDIM}x{ROOM_YDIM}_room_norm"

ENV_CONFIG = config_dict.create(
    ctrl_dt=0.02,
    sim_dt=0.004,
    episode_length=EPISODE_LENGTH,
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
        room_xdim=ROOM_XDIM,
        room_ydim=ROOM_YDIM,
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
    # Room-norm obstacle config (simple format, matches offline-rl-round1)
    obstacle_config=config_dict.create(
        intensity=1/25,
        radius=0.3,
        shape="circle",
        boundary_safety_margin=0.5,
        max_obstacles=300,
    ),
    lidar_config=config_dict.create(
        num_beams=64,
        max_range=10,
    ),
    robot_radius=0.3,
    # reference_distance is required by parent class Go1NavigationEnv but not used by room-norm
    reference_distance=30 * 2 ** 0.5,
)

# Default evaluation configuration for main evaluator
EVAL_CONFIG = config_dict.create(
    # Checkpoints
    navigation_checkpoint=CHECKPOINT_PATH,
    locomotion_checkpoint="example_data/locomotion/Go1JoystickFlatTerrain_20251013_204628/training/checkpoints/000100270080",

    # IQL mode - outputs raw actions, NO max_velocity scaling needed
    # (unlike PIL which uses pil_mode=True for action scaling)
    iql_mode=True,
    pil_mode=False,

    # Evaluation settings
    num_envs=10,
    num_episodes_per_env=10,  # 10 envs x 50 = 500 total episodes
    episode_length=EPISODE_LENGTH,
    seed=2024,  # Same seed as PIL control for consistent comparison
    batch_size=None,

    # Room settings
    room_xdim=ROOM_XDIM,
    room_ydim=ROOM_YDIM,

    # Obstacle settings (for iteration over multiple configs)
    intensities=[],  # e.g., [0.02, 0.04, 0.08] to iterate over densities
    intensity=None,  # Set by main.py during iteration

    circle_radii=[],  # e.g., [0.2, 0.3, 0.5] to iterate over obstacle sizes
    circle_radius=None,  # Set by main.py during iteration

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

    # Output settings
    results_dir=f"experiment_for_paper/round3/results/offline_rl/evaluation/{ALGORITHM_NAME}/{SUB_DIR}",
    save_plots=True,
    plot_waypoints=False,
    num_trajectories_to_plot=12,

    # Metrics settings
    compute_all_metrics=True,
    distance_bins=DISTANCE_BINS,

    # Display settings
    verbose=True,
)
