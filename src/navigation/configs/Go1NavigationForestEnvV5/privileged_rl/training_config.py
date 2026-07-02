import json
from ml_collections import config_dict

ENV_NAME = "Go1NavigationForestEnvV5"

LOG_PATH = "data/navigation"
HPARAM_LOG_PATH = f"{LOG_PATH}/privileged_rl/75D/hparam_tuning"

LOCOMOTION_CHECKPOINT = "example_data/locomotion/Go1JoystickFlatTerrain_20251013_204628/training/checkpoints/000100270080"

# Optional: Restore navigation training from a previous checkpoint
RESTORE_CHECKPOINT_PATH = "data/navigation/privileged_rl/75D/Go1NavigationForestEnvV5_20260409_014955/training/checkpoints/000125798400"
# RESTORE_CHECKPOINT_PATH = None

HPARAM_CONFIG_PATH = "data/navigation/privileged_rl/75D/hparam_tuning/Go1NavigationForestEnvV5_optuna_20260409_052504/best_params.json"
# HPARAM_CONFIG_PATH = None 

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
    strategy="privileged_rl", # Options: "pure_rl", "privileged_rl"
    reward_config=config_dict.create(
        scales=config_dict.create(
            goal_reached=250,
            goal_progress=50, 
            waypoint_progress=10, # reward for moving toward next waypoint
            goal_distance=-0.01, # penalty scale for distance (already negative from _cost_goal_distance)
            collision=-10,
            boundary=-0.5,         # stay away from obstacles
            fall=-50,
            velocity_smoothness=-1, # NEW: penalty for velocity oscillations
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

rl_config = config_dict.create(
    # General RL parameters
    num_timesteps=5e8,
    num_evals=25, # NavigationTrainer._progress_callback() is called once per evaluation phase
    episode_length=ENV_CONFIG.episode_length, # Should match that of the environment config
    normalize_observations=True,
    reward_scaling=0.1,  # Scale rewards to prevent gradient explosion from large spikes (±250, ±50)
    seed=42,
    
    # PPO specific parameters
    num_envs=256,  # Reduced from 512 to save memory
    batch_size=256 * 20, # We want batch_size to be num_envs * unroll_length
    num_minibatches=4,
    num_updates_per_batch=8,
    unroll_length=20,
    
    learning_rate=1e-3,
    entropy_cost=7e-05,
    discounting=0.99,
    gae_lambda=0.98,
    clipping_epsilon=0.2,
    action_repeat=1,
    max_grad_norm=0.5,
    
    network_factory = config_dict.create(
        policy_hidden_layer_sizes=(512, 256, 128),
        value_hidden_layer_sizes=(512, 256, 128),
        policy_obs_key="state",           # Policy uses basic observations (75D: 2D base + 64D LIDAR + 9D action history)
        value_obs_key="privileged_state", # Value function uses privileged waypoint information
    ),
    save_checkpoint_path=None,
)

if HPARAM_CONFIG_PATH is not None:
    print("Loading hyperparameters.")
    with open(HPARAM_CONFIG_PATH, 'r') as file:
        data = json.load(file)
        hparams = data["best_params"]
        hparam_config = data["hparam_config"]
        rl_config.learning_rate = hparams["lr"]
        rl_config.entropy_cost = hparams["entropy"]
        rl_config.unroll_length = hparams["unroll"]
        rl_config.batch_size = rl_config.num_envs * hparams["unroll"]
        rl_config.discounting = hparams["gamma"]
        rl_config.gae_lambda = hparams["lam"]

RL_CONFIG = rl_config