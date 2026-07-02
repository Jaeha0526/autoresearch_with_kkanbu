"""Contains configs for training a locomotion policy."""
from ml_collections import config_dict
from jax import numpy as jp

# Probably won't be accessed anywhere, but it's here in case you forget the
# environment name
ENV_NAME = "Go1JoystickFlatTerrain"  

# The parameters match the "Go1JoystickFlatTerrain" environment config here:
# playground_test\venv\lib\python3.11\site-packages\mujoco_playground\_src\locomotion\go1\joystick.py
# except that we're enabling perturbations, which match those of locomotion.ipynb
# but not evaluator_unused.py
ENV_CONFIG = config_dict.create(
    ctrl_dt=0.02, # same as `dt`
    sim_dt=0.004,
    episode_length=1000,
    Kp=35.0,
    Kd=0.5,
    action_repeat=1,
    action_scale=0.5,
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
    reward_config=config_dict.create(
        scales=config_dict.create(
            # Tracking.
            tracking_lin_vel=1.0,
            tracking_ang_vel=0.5,

            # Base reward.
            lin_vel_z=-0.5,
            ang_vel_xy=-0.05,
            orientation=-5.0,

            # Other.
            dof_pos_limits=-1.0,
            pose=0.5,

            # Other.
            termination=-1.0,
            stand_still=-1.0,

            # Regularization.
            torques=-0.0002,
            action_rate=-0.01,
            energy=-0.001,

            # Feet.
            feet_clearance=-2.0,
            feet_height=-0.2,
            feet_slip=-0.1,
            feet_air_time=0.1,
        ),
        tracking_sigma=0.25,
        max_foot_height=0.1,
    ),
    pert_config=config_dict.create(
        enable=True,
        velocity_kick=[3.0, 6.0],
        kick_durations=[0.05, 0.2],
        kick_wait_times=[5.0, 15.0],
    ),
    velocity_kick_range=[0.0, 0.0], # disable velocity kick
    kick_duration_range=[0.05, 0.2],
    command_config=config_dict.create(
        # Uniform distribution for command amplitude.
        a=[1.5, 0.8, 2 * jp.pi],
        # Probability of not zeroing out new command.
        b=[0.9, 0.25, 0.5],
    ),
)

VIDEO_CONFIG = config_dict.create(
    render_every=2,
    camera="track", # side or front are the other options
    width=640,
    height=480,
)

# Default evaluation configuration
EVAL_CONFIG = config_dict.create(
    # Velocity commands
    x_vel=1.0,        # Forward velocity command (m/s) - default: walk forward
    y_vel=0.0,        # Lateral velocity command (m/s)
    yaw_vel=0.0,      # Angular velocity command (rad/s)

    # Evaluation settings
    episodes=10,      # Number of episodes to evaluate

    # Video and visualization flags
    save_video=True,  # Save evaluation video
    show_video=False, # Display video interactively
    show_plots=True,  # Show evaluation plots
)