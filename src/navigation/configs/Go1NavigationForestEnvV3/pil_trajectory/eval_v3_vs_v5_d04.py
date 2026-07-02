"""V3-vs-V5 obs ablation — V3 arm of the pil_trajectory cell.

V3 forest env + 66D obs (V5 sliced to drop the 9D action-history tail).
Single condition: δ=0.04, circle_radius 0.3. Matches 3a eval (seed 2024,
100 episodes).

Clone of `Go1NavigationForestEnvV5/pil_trajectory/evaluation_config.py` with:
  - ENV_NAME -> Go1NavigationForestEnvV3
  - intensities=[0.04], circle_radii=[] (single density, single shape)
  - navigation_checkpoint -> placeholder for the fresh V3-arm trajectory
    training; eval sbatch seds in the trained timestamp dir.
  - results_dir -> autoresearch_round5/v3_vs_v5/eval_out/trajectory_v3
Trajectory flags (`pil_mode=True`, `policy_type="trajectory"`,
`trajectory_config.trajectory_scale=5.0`) preserved from the V5 template —
CLAUDE.md / §12.5 invariant: eval scale MUST match training scale (5.0).
The trajectory net is fed V3 66D here, so its waypoint output sees a
narrower obs than V5 — that asymmetry IS the treatment (action history is
folded into the trajectory net's input on V5).
"""
from ml_collections import config_dict
from datetime import datetime

ENV_NAME = "Go1NavigationForestEnvV3"
EPISODE_LENGTH = 3000
ROOM_XDIM = 30
ROOM_YDIM = 30
diagonal_distance = (ROOM_XDIM**2 + ROOM_YDIM**2) ** 0.5
DISTANCE_BINS = [5 * i for i in range(0, round(diagonal_distance // 5) + 1)]
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
SUB_DIR = f"trajectory_v3_{timestamp}"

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
)


EVAL_CONFIG = config_dict.create(
    navigation_checkpoint="data/navigation/training/v3_vs_v5/trajectory_v3/bc_training_<TIMESTAMP>/checkpoints/best",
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

    # R5 batch-0 anchor upgrade (runbook §3D): widen to the 5 missing densities.
    # The existing eval_out/trajectory_v3/density/intensity_0_04/metrics.json was
    # produced by this same eval_cell.sh condition (determinism on, seed 2024,
    # radius 0.3), so it is consistent to reuse — do NOT re-run 0.04.
    intensities=[0.01, 0.02, 0.08, 0.12, 0.16],
    intensity=None,

    circle_radii=[],
    circle_radius=None,
    shape_config=config_dict.create(
        circle_prob=1.0, rectangle_prob=0.0, ellipse_prob=0.0,
        circle_radius=0.3,
        rectangle_width=0.3, rectangle_length=0.3,
        ellipse_semi_major=0.3, ellipse_semi_minor=0.4,
    ),

    results_dir="autoresearch_round5/v3_vs_v5/eval_out/trajectory_v3",
    save_plots=True,
    plot_waypoints=False,  # env path doesn't emit state.info['waypoints_world']; §8 only needs success/collision/timeout
    num_trajectories_to_plot=12,

    compute_all_metrics=True,
    distance_bins=DISTANCE_BINS,

    room_sizes=[],
    shape_configs=[],

    verbose=True,
)
