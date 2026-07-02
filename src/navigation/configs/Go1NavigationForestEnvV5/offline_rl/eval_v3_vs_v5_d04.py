"""V3-vs-V5 obs ablation — V5 arm of the offline_rl (IQL) cell.

V5 forest env + 75D obs. Reuses the iql_3a IQL checkpoint (seed 42, step_100000)
— no retrain needed (`v3_vs_v5_prereq.md §1` table). Single condition: δ=0.04,
circle_radius 0.3. Matches 3a eval (seed 2024, 100 episodes) so the V5 IQL
number lines up with iql_3a/RESULTS_d04.md (52% reference point).

Clone of `Go1NavigationForestEnvV5/offline_rl/eval_iql_3a_d04.py` (already a
single-condition d04 config) with only the per-cell results_dir changed.
"""
from ml_collections import config_dict
from datetime import datetime

ENV_NAME = "Go1NavigationForestEnvV5"
EPISODE_LENGTH = 3000
ROOM_XDIM = 30
ROOM_YDIM = 30
diagonal_distance = (ROOM_XDIM**2 + ROOM_YDIM**2) ** 0.5
DISTANCE_BINS = [5 * i for i in range(0, round(diagonal_distance // 5) + 1)]
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
SUB_DIR = f"iql_v5_{timestamp}"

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
    navigation_checkpoint="data/navigation/offline_rl/training/iql_3a/iql_20260604_222824/checkpoints/step_100000",
    locomotion_checkpoint="example_data/locomotion/Go1JoystickFlatTerrain_20251013_204628/training/checkpoints/000100270080",

    policy_type="velocity",
    iql_mode=True,
    action_history_k=0,

    num_envs=10,
    num_episodes_per_env=10,
    episode_length=EPISODE_LENGTH,
    seed=2024,
    batch_size=None,

    strategy="pure_rl",

    room_xdim=ROOM_XDIM,
    room_ydim=ROOM_YDIM,

    intensities=[0.04],
    intensity=None,

    circle_radii=[],
    circle_radius=None,
    shape_config=config_dict.create(
        circle_prob=1.0, rectangle_prob=0.0, ellipse_prob=0.0,
        circle_radius=0.3,
        rectangle_width=0.3, rectangle_length=0.3,
        ellipse_semi_major=0.3, ellipse_semi_minor=0.4,
    ),

    results_dir="autoresearch_round5/v3_vs_v5/eval_out/iql_v5",
    save_plots=True,
    plot_waypoints=False,
    num_trajectories_to_plot=12,

    compute_all_metrics=True,
    distance_bins=DISTANCE_BINS,

    room_sizes=[],
    shape_configs=[],

    verbose=True,
)
