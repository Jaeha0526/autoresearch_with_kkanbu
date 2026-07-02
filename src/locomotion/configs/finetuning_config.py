"""
Contains configs for finetuning a locomotion policy.

Currently this file is the same as that of training_config.py.
In Google Deepmind's locomotion.ipynb, they show an example of finetuning a
checkpoint by editing the env config's energy termination threshold and rewards.
"""

from ml_collections import config_dict

# These configs can override the default configs provided by Mujoco Playground
# FIXME: condense to a string? Might not need to separate training and evaluation
# data. They could both be in the same folder representing a checkpoint.
LOG_CONFIG = config_dict.create(
    training_path="data/locomotion/training",
)

# Probably won't be accessed anywhere, but it's here in case you forget the
# environment name
ENV_NAME = "Go1JoystickFlatTerrain"  

# The parameters match the "Go1JoystickFlatTerrain" environment config here:
# playground_test\venv\lib\python3.11\site-packages\mujoco_playground\_src\locomotion\go1\joystick.py
ENV_CONFIG = config_dict.create(
    ctrl_dt=0.02,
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
        enable=False,
        velocity_kick=[0.0, 3.0],
        kick_durations=[0.05, 0.2],
        kick_wait_times=[1.0, 3.0],
    ),
    command_config=config_dict.create(
        # Uniform distribution for command amplitude.
        a=[1.5, 0.8, 1.2],
        # Probability of not zeroing out new command.
        b=[0.9, 0.25, 0.5],
    ),
)

# Matches the "Go1JoystickFlatTerrain" rl_config here: 
# playground_test\venv\lib\python3.11\site-packages\mujoco_playground\config\locomotion_params.py
 # Unless otherwise specified, the commented out parameters were in TrainingConfig but not in the "Go1JoystickFlatTerrain" rl_config
RL_CONFIG = config_dict.create(
    # General RL parameters
    num_timesteps=100_000_000,
    num_evals=10, # LocomotionTrainer._progress_callback() is called once per evaluation phase
    episode_length=ENV_CONFIG.episode_length,
    # eval_every=1_000_000,
    # deterministic_eval=True,
    normalize_observations=True,
    reward_scaling=1.0,
    # seed=1,
    # timestamp=None,

    # PPO specific parameters
    num_envs=8192,
    batch_size=256,
    num_minibatches=32,
    num_updates_per_batch=4,
    unroll_length=20,
    
    learning_rate=3e-4,
    entropy_cost=1e-2,
    discounting=0.97,
    # gae_lambda=0.95,
    clipping_epsilon=0.2, # FIXME: TrainingConfig says 0.3, but it also says it's matching original notebook
    # normalize_advantage=True,
    action_repeat=1,
    max_grad_norm=1.0,
    num_resets_per_eval=1,

    # Network factory for Go1JoystickFlatTerrain. 
    # This gets deleted in the train method of LocomotionTrainer though.
    # network_factory = config_dict.create(
    #     policy_hidden_layer_sizes=(512, 256, 128),
    #     value_hidden_layer_sizes=(512, 256, 128),
    #     policy_obs_key="state",
    #     value_obs_key="privileged_state",
    # ),

    restore_checkpoint_path="data/locomotion/training/Go1JoystickFlatTerrain_{insert}/{insert}"
)

