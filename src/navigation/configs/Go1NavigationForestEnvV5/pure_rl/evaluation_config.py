"""Contains configs for evaluating a navigation policy."""
from ml_collections import config_dict
from datetime import datetime

# Environment name for navigation evaluation
ENV_NAME = "Go1NavigationForestEnvV5"  # The registered navigation environment name
CHECKPOINT_NAME = f"pure_rl/75D/Go1NavigationForestEnvV5_20260409_075218"
CHECKPOINT_NUMBER = "000298188800"
EPISODE_LENGTH = 3000
ROOM_XDIM = 30
ROOM_YDIM = 30
diagonal_distance = (ROOM_XDIM**2 + ROOM_YDIM**2) ** 0.5
DISTANCE_BINS = [5 * i for i in range(0, round(diagonal_distance // 5) + 1)] # [5 * i for i in range(0, 2)] # 
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")  
SUB_DIR = f"pure_rl_{timestamp}"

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
    strategy="pure_rl", # Options: "pure_rl", "privileged_rl"
    reward_config=config_dict.create(
        scales=config_dict.create(
            goal_reached=250,
            goal_progress=50, # reward for moving toward goal
            waypoint_progress=0, # reward for moving toward next waypoint (disabled for pure RL)
            goal_distance=-0.01, # penalty scale for distance (already negative from _cost_goal_distance)
            collision=-10,
            boundary=-0.5,         # stay away from obstacles
            fall=-50,
            velocity_smoothness=-1.0, # NEW: penalty for velocity oscillations
            # time_penalty=-0.1, # Don't make penalty too high or the robot might decide to fall down to maximize reward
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

        # # Uniform distribution for command amplitude.
        # a=[0.0, 0.0, 0.0],
        # # Probability of not zeroing out new command.
        # b=[0.0, 0.0, 0.0],
    ),
    room_config=config_dict.create(
        # xml_path="xmls/go1_room_environment.xml", # we're not using this because this has physical obstacles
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
        max_obstacles=300,
        shape_config=config_dict.create(
            circle_prob=1,
            rectangle_prob=0,
            ellipse_prob=0,
            circle_radius=0.3,
            # Rectangle and ellipse will have random orientations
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
    action_history_len=3, # NEW: track last 3 actions for smoothness and observations
)


# Default evaluation configuration
EVAL_CONFIG = config_dict.create(
    # Checkpoints
    navigation_checkpoint=f"data/navigation/{CHECKPOINT_NAME}/training/checkpoints/{CHECKPOINT_NUMBER}",
    locomotion_checkpoint="example_data/locomotion/Go1JoystickFlatTerrain_20251013_204628/training/checkpoints/000100270080",
    
    # Policy configuration
    policy_type="velocity",  # "velocity" or "trajectory"

    # Evaluation settings
    num_envs=10,
    num_episodes_per_env=10,
    episode_length=EPISODE_LENGTH,
    seed=2024, # different from training seed
    batch_size=None,  # If None, process all episodes at once (current behavior). Set to int for batched processing.

    strategy="pure_rl",  # "pure_rl" or "privileged_rl"

    # Room settings
    room_xdim=ROOM_XDIM,
    room_ydim=ROOM_YDIM,

    # Obstacle settings
    # [0.16, 0.08, 0.04, 0.02, 0.01]
    # intensities=[2 ** i * 0.01 for i in range(4, -1, -1)], # If shapes = [], use default intensity (0.04)
    intensities=[0.01, 0.02, 0.04, 0.08, 0.12, 0.16],
    # intensities=[0.08, 0.16],
    # intensities=[],  # Disable density evaluations for shape-only runs
    intensity=None,
    
    circle_radii=[0.1, 0.5, 1],
    # circle_radii=[], # [2.5, 5.0], # [0.1 * i for i in range(2, 6)],  # If circle_radii = [], use radius set below
    circle_radius=None,
    shape_config=config_dict.create(
        circle_prob=1.0, # Probability of obstacle being a circle
        rectangle_prob=0.0, # Probability of obstacle being a rectangle
        ellipse_prob=0.0, # Probability of obstacle being an ellipse

        circle_radius=0.3,
        # Rectangle and ellipse will have random orientations
        rectangle_width=0.3,
        rectangle_length=0.3,
        ellipse_semi_major=0.3,
        ellipse_semi_minor=0.4,
    ),

    # Output settings
    results_dir=f"experiment_for_paper/round5-V5-env/generalizability/{SUB_DIR}",
    save_plots=True,
    plot_waypoints=False,
    num_trajectories_to_plot=12,
    # plot_dir=f"data/navigation/{CHECKPOINT_NAME}/{SUB_DIR}/plots",

    # Metrics settings
    compute_all_metrics=True,
    distance_bins=DISTANCE_BINS,

    # Room size evaluation settings
    room_sizes=[
        {"name": "room_size/room_10x10", "room_xdim": 10, "room_ydim": 10},
        {"name": "room_size/room_20x20", "room_xdim": 20, "room_ydim": 20},
        {"name": "room_size/room_30x30", "room_xdim": 30, "room_ydim": 30},
        {"name": "room_size/room_40x40", "room_xdim": 40, "room_ydim": 40},
        {"name": "room_size/room_50x50", "room_xdim": 50, "room_ydim": 50},
    ],
    # room_sizes=[],  # Disable room size evaluations for shape-only runs

    # Shape evaluation settings - ONLY run shape comparisons
    shape_configs=[
        {
            "name": "shape/rectangle", 
            "circle_prob": 0.0, 
            "rectangle_prob": 1.0, 
            "ellipse_prob": 0.0
        },
        {
            "name": "shape/ellipse", 
            "circle_prob": 0.0, 
            "rectangle_prob": 0.0, 
            "ellipse_prob": 1.0
        },
        {
            "name": "shape/mixed", 
            "circle_prob": 1/3, 
            "rectangle_prob": 1/3, 
            "ellipse_prob": 1/3
        },
    ],

    # Display settings
    verbose=True,
)