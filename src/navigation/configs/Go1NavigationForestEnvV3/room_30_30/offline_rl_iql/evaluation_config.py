"""Evaluation config for Offline RL (IQL) from experiment_for_paper/round1."""
from ml_collections import config_dict
from datetime import datetime

# Environment name for navigation evaluation
ENV_NAME = "Go1NavigationForestEnvV3"  # The registered navigation environment name
ALGORITHM_NAME = "offline_rl_iql"
# TODO: Update this path to actual trained IQL checkpoint once training is complete
CHECKPOINT_PATH = "experiment_for_paper/round3/results/offline_rl/training/iql_20251222_210139/checkpoints/best"
EPISODE_LENGTH = 3000 # FIXME? IQL README recommends 6000 max steps for better results
ROOM_XDIM = 30
ROOM_YDIM = 30
diagonal_distance = (ROOM_XDIM**2 + ROOM_YDIM**2) ** 0.5
DISTANCE_BINS = [5 * i for i in range(0, round(diagonal_distance // 5) + 1)]
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")  
SUB_DIR = f"evaluation_{timestamp}_{ROOM_XDIM}x{ROOM_YDIM}_and_{EPISODE_LENGTH}_steps"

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
    strategy="pure_rl", # IQL uses pure_rl base env (no privileged info)
    reward_config=config_dict.create(
        scales=config_dict.create(
            goal_reached=250,
            goal_progress=50, # reward for moving toward goal
            waypoint_progress=0, # reward for moving toward next waypoint (IQL doesn't use A* waypoints)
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
        max_goal_distance=30 ** 0.5, # maximum distance for curriculum learning (None = no limit)
        min_goal_distance=1, # minimum distance to avoid trivial goals
        max_goal_candidates=100,  # safety limit
    ),
    spawn_config=config_dict.create(
        method="uniform",  # "uniform" or "distance_biased"
        distance_bias=0.0,  # 0=uniform, 1=linear bias, 2=quadratic bias, etc.
        max_spawn_candidates=100,  # safety limit for rejection sampling
    ),
    obstacle_config = config_dict.create(
        intensity=1/25, # number of trees per square meter
        boundary_safety_margin=0.5,
        max_obstacles=600,
        shape_config=config_dict.create(
            circle_prob=1,
            rectangle_prob=0,
            ellipse_prob=0,
            circle_radius=0.3,
            rectangle_width=0.3,
            rectangle_length=0.3,
            ellipse_semi_major=0.3,
            ellipse_semi_minor=0.4,
        ),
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

    # Evaluation settings
    num_envs=10,
    num_episodes_per_env=10,
    episode_length=EPISODE_LENGTH,
    seed=2024, # IQL README recommends seed 311 for evaluation (42 is for training)
    batch_size=None,  # If None, process all episodes at once (current behavior). Set to int for batched processing.

    strategy="pure_rl", # IQL uses same strategy as pure_rl (no privileged info)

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
    results_dir=f"experiment_for_paper/round3/results/{ALGORITHM_NAME}/{SUB_DIR}",
    save_plots=True,
    plot_waypoints=False, # IQL doesn't use A* waypoints like PIL
    num_trajectories_to_plot=12,

    # Metrics settings
    compute_all_metrics=True,
    distance_bins=DISTANCE_BINS,

    # Display settings
    verbose=True,
)