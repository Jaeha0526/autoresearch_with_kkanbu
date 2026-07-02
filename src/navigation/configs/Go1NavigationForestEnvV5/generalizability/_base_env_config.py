"""
Shared V5 base environment config for PIL generalizability evaluations.

Mirrors the V5 pure_rl evaluation_config's ENV_CONFIG so the eval env matches
exactly what the V5 PPO baselines use. Fork this via get_base_env_config()
in each PIL eval module.
"""
from ml_collections import config_dict


ENV_NAME = "Go1NavigationForestEnvV5"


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
        strategy="pure_rl",
        reward_config=config_dict.create(
            scales=config_dict.create(
                goal_reached=250,
                goal_progress=50,
                waypoint_progress=0,
                goal_distance=-0.01,
                collision=-10,
                boundary=-0.5,
                fall=-50,
                velocity_smoothness=-1.0,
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
            wall_buffer=1.0,
        ),
        goal_config=config_dict.create(
            goal_radius=0.5,
            max_goal_distance=30 ** 0.5,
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
            intensity=1 / 25,  # 0.04 trees/m²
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
            reference_distance=30 * 2 ** 0.5,
        ),
        robot_radius=0.3,
        reference_distance=30 * 2 ** 0.5,
        action_history_len=3,
    )
