"""R5 batch-0 anchor upgrade: pure_rl δ=0.12 fill.

Clone of evaluation_config.py with the runbook §3A overrides:
  - intensities=[0.12] only, so only the density loop runs (room_sizes=[],
    shape_configs=[], circle_radii=[] all empty — main.py evaluate iterates
    each list independently).
  - results_dir pinned at the pre-existing seed_batch0.py source dir
    (pure_rl_20260409_164236/density/) so seed_batch0.py picks up the new
    intensity_0_12/metrics.json without any path change.
  - Standard condition: circle_radius=0.3, room 30×30, max_obstacles=300,
    seed=2024 — matches the original 5-density run that produced the existing
    intensity_0_{01,02,04,08,16}/metrics.json files in the same dir.
"""
from ml_collections import config_dict

ENV_NAME = "Go1NavigationForestEnvV5"
CHECKPOINT_NAME = "pure_rl/75D/Go1NavigationForestEnvV5_20260409_075218"
CHECKPOINT_NUMBER = "000298188800"
EPISODE_LENGTH = 3000
ROOM_XDIM = 30
ROOM_YDIM = 30
diagonal_distance = (ROOM_XDIM**2 + ROOM_YDIM**2) ** 0.5
DISTANCE_BINS = [5 * i for i in range(0, round(diagonal_distance // 5) + 1)]

ENV_CONFIG = config_dict.create(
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
            joint_pos=0.03, joint_vel=1.5, gyro=0.2, gravity=0.05, linvel=0.1,
        ),
    ),
    strategy="pure_rl",
    reward_config=config_dict.create(
        scales=config_dict.create(
            goal_reached=250, goal_progress=50, waypoint_progress=0,
            goal_distance=-0.01, collision=-10, boundary=-0.5, fall=-50,
            velocity_smoothness=-1.0,
        ),
        tracking_sigma=0.25,
        max_foot_height=0.1,
    ),
    pert_config=config_dict.create(
        enable=False, velocity_kick=[0.0, 3.0],
        kick_durations=[0.05, 0.2], kick_wait_times=[1.0, 3.0],
    ),
    command_config=config_dict.create(max_velocity=[1.5, 0.8, 1.2]),
    room_config=config_dict.create(
        xml_path="src/navigation/xmls/scene_mjx_feetonly_flat_terrain.xml",
        room_xdim=30, room_ydim=30, wall_buffer=1.0,
    ),
    goal_config=config_dict.create(
        goal_radius=0.5, max_goal_distance=30 ** 0.5,
        min_goal_distance=1, max_goal_candidates=100,
    ),
    spawn_config=config_dict.create(
        method="uniform", distance_bias=0.0, max_spawn_candidates=100,
    ),
    obstacle_config=config_dict.create(
        intensity=1/25,
        boundary_safety_margin=0.5,
        max_obstacles=300,
        shape_config=config_dict.create(
            circle_prob=1, rectangle_prob=0, ellipse_prob=0,
            circle_radius=0.3,
            rectangle_width=0.3, rectangle_length=0.3,
            ellipse_semi_major=0.3, ellipse_semi_minor=0.4,
        ),
    ),
    lidar_config=config_dict.create(num_beams=64, max_range=10),
    planner_config=config_dict.create(grid_resolution=0.2, max_iterations=50000),
    robot_radius=0.3,
    reference_distance=30 * 2 ** 0.5,
    action_history_len=3,
)


EVAL_CONFIG = config_dict.create(
    navigation_checkpoint=f"data/navigation/{CHECKPOINT_NAME}/training/checkpoints/{CHECKPOINT_NUMBER}",
    locomotion_checkpoint="example_data/locomotion/Go1JoystickFlatTerrain_20251013_204628/training/checkpoints/000100270080",

    policy_type="velocity",

    num_envs=10,
    num_episodes_per_env=10,
    episode_length=EPISODE_LENGTH,
    seed=2024,
    batch_size=None,

    strategy="pure_rl",

    room_xdim=ROOM_XDIM,
    room_ydim=ROOM_YDIM,

    intensities=[0.12],
    intensity=None,

    circle_radii=[],
    circle_radius=None,
    shape_config=config_dict.create(
        circle_prob=1.0, rectangle_prob=0.0, ellipse_prob=0.0,
        circle_radius=0.3,
        rectangle_width=0.3, rectangle_length=0.3,
        ellipse_semi_major=0.3, ellipse_semi_minor=0.4,
    ),

    results_dir="experiment_for_paper/round5-V5-env/generalizability/pure_rl_20260409_164236",
    save_plots=True,
    plot_waypoints=False,
    num_trajectories_to_plot=12,

    compute_all_metrics=True,
    distance_bins=DISTANCE_BINS,

    room_sizes=[],
    shape_configs=[],

    verbose=True,
)
