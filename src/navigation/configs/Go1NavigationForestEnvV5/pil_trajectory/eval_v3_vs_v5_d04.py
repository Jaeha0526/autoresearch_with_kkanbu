"""V3-vs-V5 obs ablation — V5 arm of the pil_trajectory cell.

V5 forest env + 75D obs. REUSE cell: the pil_traj_diag Phase 3 run already
trained pil_trajectory on `v5_clean_trajectory_v2.hdf5` with the same flags
(`--horizon 10 --num-steps 150000`, default seed=42) the v3_vs_v5 V5 arm
would use, so its checkpoint IS the V5 arm. Avoids burning ~3 GPU-hours on
a JAX-non-determinism-noisy duplicate. See `pil_traj_diag/04_findings.md`
(84.0 % @ δ=0.04) and `pil_traj_diag/03_gate_decision.md` for the training
invocation.

Single condition: δ=0.04, circle_radius 0.3. Matches 3a eval (seed 2024,
100 episodes).

navigation_checkpoint is hardcoded (no FILLED-copy step); eval_cell.sh's
`trajectory_v5` case sets `SEARCH_DIR=""` so it uses this BASE as-is, the
same way `control_v5` reuses bc_3a and `iql_v5` reuses iql_3a.

trajectory_scale=5.0 — MUST match training scale (§12.5 invariant); the
trajectory training config (pil_forest_trajectory_config.py) pins this.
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
SUB_DIR = f"trajectory_v5_{timestamp}"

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
    navigation_checkpoint="data/navigation/training/pil_traj_diag/v5_clean_v2/bc_trajectory_training_20260606_112155/checkpoints/best",
    locomotion_checkpoint="example_data/locomotion/Go1JoystickFlatTerrain_20251013_204628/training/checkpoints/000100270080",

    policy_type="trajectory",
    pil_mode=True,
    trajectory_config=config_dict.create(
        trajectory_horizon=10,
        trajectory_scale=5.0,
        lookahead_index=5,
        max_speed=0.75,
        max_yaw_rate=0.75,
        goal_threshold=0.5,
        min_alignment_factor=0.0,
        action_history_k=0,
    ),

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

    results_dir="autoresearch_round5/v3_vs_v5/eval_out/trajectory_v5",
    save_plots=True,
    plot_waypoints=False,  # env path doesn't emit state.info['waypoints_world']; §8 only needs success/collision/timeout
    num_trajectories_to_plot=12,

    compute_all_metrics=True,
    distance_bins=DISTANCE_BINS,

    room_sizes=[],
    shape_configs=[],

    verbose=True,
)
