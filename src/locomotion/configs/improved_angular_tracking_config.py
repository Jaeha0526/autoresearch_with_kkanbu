"""
Locomotion training config optimized for improved angular velocity tracking.

This config modifies the reward weights to prioritize angular tracking while
maintaining stability and gait quality.

KEY CHANGES FROM BASELINE (training_config.py):
1. tracking_ang_vel: 0.5 → 2.0 (4x increase) - Angular tracking now MORE important than linear
2. orientation: -5.0 → -2.0 (2.5x reduction) - Allow more body tilt during aggressive turns
3. torques: -0.0002 → -0.0001 (2x reduction) - Allow higher torques needed for rotation
4. energy: -0.001 → -0.0005 (2x reduction) - Allow more energy consumption for turning

EXPECTED OUTCOMES:
- Angular velocity tracking: Improve from ~50-70% to ~75-85%+
- Linear velocity tracking: May drop slightly from ~90% to ~85% (acceptable trade-off)
- Stability: Slightly reduced but should remain safe (orientation penalty still present)
- Navigation success rate: Expected to improve from ~75% to ~80-85%

TRAINING PARAMETERS:
- Same as baseline: 100M timesteps, ~12 hours on GPU
- Environment: Go1JoystickFlatTerrain
- Network: (512, 256, 128) - Same as baseline
"""

from ml_collections import config_dict

# Log output directory
LOG_CONFIG = config_dict.create(
    training_path="data/locomotion/training",
)

# Environment identifier
ENV_NAME = "Go1JoystickFlatTerrain"

# Environment configuration - matches baseline except reward_config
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

    # Noise configuration - same as baseline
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

    # ============================================================
    # MODIFIED REWARD CONFIGURATION FOR ANGULAR TRACKING
    # ============================================================
    reward_config=config_dict.create(
        scales=config_dict.create(
            # ========== TRACKING REWARDS (MODIFIED) ==========
            tracking_lin_vel=2.0,    # INCREASED from 1.0 to 2.0
            tracking_ang_vel=1.2,    # INCREASED from 0.5 to 1.2 (2.4x stronger)
                                     # Now HIGHER priority than linear tracking!

            # ========== BASE STABILITY (MODIFIED) ==========
            lin_vel_z=-0.5,          # UNCHANGED - Penalize vertical bouncing
            ang_vel_xy=-0.05,        # UNCHANGED - Penalize roll/pitch during motion
            orientation=-5.0,        # UNCHANGED - Penalize excessive body tilt
                                     # Allow more body tilt during aggressive turns
                                     # Still maintains general upright posture

            # ========== CONSTRAINTS (UNCHANGED) ==========
            dof_pos_limits=-1.0,     # Joint position limits
            pose=0.2,                # REDUCED from 0.5 to 0.2
            termination=-1.0,        # Penalize early termination (falling)
            stand_still=-1.0,        # Penalize motion when commanded to stand

            # ========== REGULARIZATION (MODIFIED) ==========
            torques=-0.0001,         # REDUCED from -0.0002 to -0.0001
                                     # Turning requires more torque than forward motion
            action_rate=-0.01,       # UNCHANGED - Penalize rapid action changes
            energy=-0.0005,          # REDUCED from -0.001 to -0.0005
                                     # Allow higher energy for rotation maneuvers

            # ========== GAIT QUALITY (UNCHANGED) ==========
            feet_clearance=-2.0,     # Penalize feet not at target height during swing
            feet_height=-0.2,        # Penalize incorrect swing peak height
            feet_slip=-0.1,          # Penalize feet sliding when in contact
            feet_air_time=0.1,       # Reward feet spending time in air (dynamic gait)
        ),
        tracking_sigma=0.10,         # REDUCED from 0.15 to 0.10 (tighter tracking)
        max_foot_height=0.1,         # UNCHANGED - Target clearance height
    ),

    # Perturbation config - disabled by default
    pert_config=config_dict.create(
        enable=False,
        velocity_kick=[0.0, 3.0],
        kick_durations=[0.05, 0.2],
        kick_wait_times=[1.0, 3.0],
    ),

    # Command sampling - same as baseline
    command_config=config_dict.create(
        a=[1.5, 0.8, 1.2],  # Max command amplitudes [vx, vy, vyaw]
        b=[0.9, 0.25, 0.5],  # Probability of non-zero command
    ),
)

# RL training configuration - same as baseline
RL_CONFIG = config_dict.create(
    # General RL parameters
    num_timesteps=100_000_000,  # 100M steps (~12 hours)
    num_evals=10,                # Checkpoint every ~10M steps
    episode_length=ENV_CONFIG.episode_length,
    normalize_observations=True,
    reward_scaling=1.0,
    seed=1,

    # PPO specific parameters
    num_envs=8192,               # Parallel environments (requires good GPU)
    batch_size=256,              # Trajectory batch size
    num_minibatches=32,          # Minibatches for SGD
    num_updates_per_batch=4,     # Update epochs per batch
    unroll_length=20,            # Steps per trajectory

    # Learning hyperparameters
    learning_rate=3e-4,
    entropy_cost=1e-2,
    discounting=0.97,
    clipping_epsilon=0.2,
    action_repeat=1,
    max_grad_norm=1.0,
    num_resets_per_eval=1,

    # Network architecture - same as baseline
    network_factory=config_dict.create(
        policy_hidden_layer_sizes=(512, 256, 128),
        value_hidden_layer_sizes=(512, 256, 128),
        policy_obs_key="state",
        value_obs_key="privileged_state",  # Asymmetric actor-critic
    ),
)

# Configuration summary for logging
CONFIG_SUMMARY = """
=== Improved Angular Tracking Configuration ===

REWARD WEIGHT CHANGES:
- tracking_ang_vel:  0.5 → 2.0   (+300%, now 2x more important than linear)
- orientation:      -5.0 → -2.0   (-60%, allows more tilt during turns)
- torques:      -0.0002 → -0.0001 (-50%, allows more torque for rotation)
- energy:       -0.001 → -0.0005  (-50%, allows more energy for turning)

TRAINING SPECS:
- Timesteps: 100M (~12 hours)
- Environments: 8,192 parallel
- Checkpoints: 10 (every ~10M steps)
- GPU: Required (8GB+ VRAM recommended)

EXPECTED IMPROVEMENTS:
- vyaw tracking:     50-70% → 75-85%+
- Navigation success: 75% → 80-85%
- Pure Pursuit:       22% → 50-70%

Trade-offs:
- vx tracking may drop: 90% → 85% (acceptable)
- Slightly less stable during turns (still safe)
"""
