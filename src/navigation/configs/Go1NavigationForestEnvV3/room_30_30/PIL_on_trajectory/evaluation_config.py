"""
Evaluation config for PIL_on_trajectory (Trajectory Prediction) from experiment_for_paper/round1.

Uses Go1NavigationForestEnvRoomNorm which has room-based observation normalization,
compatible with checkpoints trained on the offline-rl-round1 branch.
"""
from ml_collections import config_dict

# Environment name - use room-norm version for offline-rl-round1 compatibility
ENV_NAME = "Go1NavigationForestEnvV3"
ALGORITHM_NAME = "PIL_on_trajectory"
CHECKPOINT_PATH = "experiment_for_paper/round3/results/PIL_on_trajectory/training/bc_trajectory_training_20251217_010216/checkpoints/best"
EPISODE_LENGTH = 5000
ROOM_XDIM = 30
ROOM_YDIM = 30
diagonal_distance = (ROOM_XDIM**2 + ROOM_YDIM**2) ** 0.5
DISTANCE_BINS = [5 * i for i in range(0, round(diagonal_distance // 5) + 1)]

ENV_CONFIG = config_dict.create(
    ctrl_dt=0.02, # Go1Navigation.dt equals this
    sim_dt=0.004,
    episode_length=3000,
    Kp=35.0,
    Kd=0.5,
    action_repeat=1,
    action_scale=0.5, # for locomotion policy
    history_len=1,
    soft_joint_pos_limit_factor=0.95,
    noise_config=config_dict.create(
        level=1.0,  # Set to 0.0 to disable noise.
        scales=config_dict.create(
            joint_pos=0.03,
            joint_vel=1.5,
            gyro=0.2,
            gravity=0.05,
            linvel=0.1,
        ),
    ),
    strategy="pure_rl", # Note: PIL uses pure_rl base env (no privileged info)
    reward_config=config_dict.create(
        scales=config_dict.create(
            goal_reached=250,
            goal_progress=50, # reward for moving toward goal
            waypoint_progress=0, # reward for moving toward next waypoint
            goal_distance=-0.01, # penalty scale for distance (already negative from _cost_goal_distance)
            collision=-10,
            boundary=-0.5,         # stay away from obstacles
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
        max_velocity=[1.5, 0.8, 1.2], # [vx, vy, vyaw] max values (used in joystick.py)
    ),
    room_config=config_dict.create(
        xml_path="src/navigation/xmls/scene_mjx_feetonly_flat_terrain.xml",
        room_xdim=30,
        room_ydim=30,
        wall_buffer=1.0 # minimum distance from walls for spawn/goal
    ),
    goal_config=config_dict.create(
        goal_radius=0.5, # the robot has reached goal when their distance is less than this threshold
        max_goal_distance=None, # No limit for evaluation
        min_goal_distance=1, # minimum distance to avoid trivial goals
        max_goal_candidates=100,  # safety limit
    ),
    spawn_config=config_dict.create(
        method="uniform",  # "uniform" or "distance_biased"
        distance_bias=0.0,  # 0=uniform, 1=linear bias, 2=quadratic bias, etc.
        max_spawn_candidates=100,  # safety limit for rejection sampling
    ),
    # Room-norm obstacle config (simple format, matches offline-rl-round1)
    obstacle_config=config_dict.create(
        intensity=0.04,  # 0.04 trees/m^2
        radius=0.3,
        shape="circle",
        boundary_safety_margin=0.5,
        max_obstacles=300,
    ),
    lidar_config = config_dict.create(
        num_beams=64,
        max_range=10, # m
    ),
    planner_config = config_dict.create(
        grid_resolution=0.2, # m
        max_iterations=50000,
    ),
    robot_radius=0.3, # m
    reference_distance=30 * 2 ** 0.5, # meters - fixed reference for scale-invariant normalization
)

# Default evaluation configuration for main evaluator
EVAL_CONFIG = config_dict.create(
    # Checkpoints (using main evaluator format)
    navigation_checkpoint=CHECKPOINT_PATH,
    locomotion_checkpoint="example_data/locomotion/Go1JoystickFlatTerrain_20251013_204628/training/checkpoints/000100270080",

    # Policy configuration
    policy_type="trajectory",  # "velocity" or "trajectory"
    trajectory_config=config_dict.create(
        trajectory_horizon=10,  # Number of waypoints
        trajectory_scale=5.0,   # Trajectory scale in meters
        lookahead_index=5,      # Which waypoint to track (0-indexed)
        max_speed=0.75,         # Pure pursuit max speed (m/s)
        max_yaw_rate=0.75,      # Pure pursuit max yaw rate (rad/s)
        goal_threshold=0.5,     # Goal threshold for pure pursuit (m)
    ),

    # PIL mode - uses action scaling for PIL/BC checkpoints
    pil_mode=True,

    # Evaluation settings
    num_envs=10,
    num_episodes_per_env=10,
    episode_length=EPISODE_LENGTH,
    seed=2024,
    batch_size=None,

    # Room settings
    room_xdim=ROOM_XDIM,
    room_ydim=ROOM_YDIM,

    # Obstacle settings (use defaults)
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

    # Output settings
    results_dir=f"experiment_for_paper/round3/results/{ALGORITHM_NAME}/evaluation",
    save_plots=True,
    plot_waypoints=False, # PIL doesn't use A* waypoints  
    num_trajectories_to_plot=12,

    # Metrics settings
    compute_all_metrics=True,
    distance_bins=DISTANCE_BINS,

    # Display settings
    verbose=True,
)