"""Contains configs for training a NAVIGATION-GRADE locomotion policy.

This config is specifically designed for autonomous navigation, which requires
tight velocity tracking (5% error vs 25% for joystick control).

Key differences from training_config.py:
- tracking_sigma: 0.05 (was 0.25) - 5x tighter tracking requirement
- tracking_lin_vel: 2.0 (was 1.0) - 2x reward weight for forward tracking
- tracking_ang_vel: 1.0 (was 0.5) - 2x reward weight for angular tracking
- energy: -0.0005 (was -0.001) - Relaxed to allow effort for precision
- num_timesteps: 150M (was 100M) - Harder task needs more training

Rationale:
- Joystick control: Human provides closed-loop correction → 25% error OK
- Navigation control: Open-loop execution → small errors compound → need <5% error

Expected improvements:
- Current: 33% vx, 31% vy, ~0% vyaw tracking
- Target: 90%+ vx, 90%+ vy, 90%+ vyaw tracking
- Direction error: <10° (was 52°)

Created: 2025-10-09
Based on: training_config.py
Purpose: Enable Pure Pursuit expert to achieve 80-95% success (currently 22%)
"""
from ml_collections import config_dict

# These configs can override the default configs provided by Mujoco Playground
LOG_CONFIG = config_dict.create(
    training_path="data/locomotion/training",
)

# Environment name (same as base config)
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
            # Tracking - INCREASED WEIGHTS FOR NAVIGATION
            # Changed from 1.0 to 2.0 - prioritize forward/lateral tracking accuracy
            tracking_lin_vel=2.0,  # Was 1.0 (joystick)
            # Changed from 0.5 to 1.0 - prioritize yaw tracking accuracy
            tracking_ang_vel=1.0,  # Was 0.5 (joystick)

            # Base reward - UNCHANGED
            lin_vel_z=-0.5,
            ang_vel_xy=-0.05,
            orientation=-5.0,

            # Other - UNCHANGED
            dof_pos_limits=-1.0,
            pose=0.5,

            # Other - UNCHANGED
            termination=-1.0,
            stand_still=-1.0,

            # Regularization
            torques=-0.0002,  # Unchanged
            action_rate=-0.01,  # Unchanged
            # RELAXED: Changed from -0.001 to -0.0005
            # Allow more energy expenditure to achieve tight tracking
            energy=-0.0005,  # Was -0.001 (joystick)

            # Feet - UNCHANGED
            feet_clearance=-2.0,
            feet_height=-0.2,
            feet_slip=-0.1,
            feet_air_time=0.1,
        ),
        # CRITICAL CHANGE: tracking_sigma defines tracking tolerance
        # Formula: reward = exp(-|velocity_error| / tracking_sigma)
        # Changed from 0.25 (25% error) to 0.05 (5% error)
        # This is 5x tighter, requiring much more accurate tracking
        tracking_sigma=0.05,  # Was 0.25 (joystick) - NAVIGATION-GRADE TRACKING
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
# The commented out parameters are not in the "Go1JoystickFlatTerrain" rl_config;
# however, they were in TrainingConfig and are valid parameters for the
# ppo.train function, which is from brax.training.agents.ppo.train.
RL_CONFIG = config_dict.create(
    # General RL parameters
    # INCREASED: Changed from 100M to 150M timesteps
    # Tighter tracking is harder to learn, needs more training
    num_timesteps=150_000_000,  # Was 100_000_000 (joystick)
    num_evals=10, # LocomotionTrainer._progress_callback() is called once per evaluation phase
    episode_length=ENV_CONFIG.episode_length,
    # deterministic_eval=True,
    normalize_observations=True,
    reward_scaling=1.0,
    seed=1,

    # PPO specific parameters - UNCHANGED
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
    num_resets_per_eval = 1,

    network_factory = config_dict.create(
        policy_hidden_layer_sizes=(512, 256, 128),
        value_hidden_layer_sizes=(512, 256, 128),
        policy_obs_key="state",
        value_obs_key="privileged_state",
    ),
)

# Summary of changes for navigation-grade locomotion:
# 1. tracking_sigma: 0.25 → 0.05 (5x tighter)
# 2. tracking_lin_vel: 1.0 → 2.0 (2x reward weight)
# 3. tracking_ang_vel: 0.5 → 1.0 (2x reward weight)
# 4. energy: -0.001 → -0.0005 (50% relaxed penalty)
# 5. num_timesteps: 100M → 150M (50% more training)
#
# Fallback strategy if training fails:
# - Try intermediate sigma values: 0.15, 0.10, 0.07
# - Monitor tracking rewards closely every 20M steps
# - If reward collapses, reduce sigma or other penalties
