"""
Trajectory Prediction Configuration for Forest Navigation

This configuration adapts the PIL pipeline for trajectory-based prediction:
1. Student predicts H future waypoints instead of velocity commands
2. Pure pursuit controller converts trajectories to velocities at inference time
3. Training is still behavioral cloning (MSE on waypoints)
4. Same 70D observations (6D base + 64D LIDAR)

Key Differences from Velocity Prediction:
- Network output: 2*H dimensional (waypoint coordinates) instead of 3D (velocity)
- Dataset: Contains trajectory targets instead of velocity actions
- Inference: trajectory → pure pursuit → velocity → environment

Target Performance:
- Similar to velocity prediction: 70-85% success rate
- Potential benefits: Smoother trajectories, better interpretability
"""

from ml_collections import config_dict

# ============================================================================
# Environment Configuration
# ============================================================================

ENV_NAME = "Go1NavigationForestEnvV3"

# Forest environment configuration (same as velocity prediction)
ENV_CONFIG = config_dict.create(
    ctrl_dt=0.02,
    episode_length=3000,
    room_config=config_dict.create(
        room_xdim=30,    # 30m × 60m forest
        room_ydim=60,
        wall_buffer=1.0,
    ),
    goal_config=config_dict.create(
        goal_radius=0.5,
        max_goal_distance=None,  # No limit (challenging navigation)
        min_goal_distance=0.5,
    ),
    obstacle_config=config_dict.create(
        intensity=1/25  # Tree density: 1 tree per 25 m²
    ),
)

# ============================================================================
# Locomotion Policy (Frozen)
# ============================================================================

LOCOMOTION_CHECKPOINT = "example_data/locomotion/Go1JoystickFlatTerrain_20251013_204628/training/checkpoints/000100270080"

# ============================================================================
# Trajectory Prediction Configuration
# ============================================================================

TRAJECTORY_CONFIG = config_dict.create(
    # Number of waypoints to predict
    # 10 waypoints × 0.5s = 5 second planning horizon
    horizon=10,

    # Time step between waypoints (seconds)
    # dt=0.5s means predict 0.5s, 1.0s, 1.5s, ..., 5.0s ahead
    dt=0.5,

    # Max waypoint distance for output scaling (meters)
    # Trajectories will be scaled to approximately [-scale, scale]
    trajectory_scale=5.0,

    # Pure pursuit parameters for inference
    # IMPORTANT: Must match data collection parameters in collect_demos_vmap.py
    # Data was collected with max_speed=0.75, max_yaw_rate=0.75
    pure_pursuit=config_dict.create(
        max_speed=0.75,
        max_yaw_rate=0.75,
        lookahead_index=1,  # Use 2nd waypoint (0.5s ahead) for pure pursuit
        goal_threshold=0.5,
    ),
)

# ============================================================================
# Data Conversion Configuration
# ============================================================================

CONVERSION_CONFIG = config_dict.create(
    # Trajectory horizon for conversion (should match TRAJECTORY_CONFIG.horizon)
    horizon=10,

    # Time step between waypoints (should match TRAJECTORY_CONFIG.dt)
    dt=0.5,

    # Input: velocity-based HDF5 dataset
    # Output: trajectory-based HDF5 dataset
    # Conversion: Integrate future velocities → waypoints in robot frame
)

# ============================================================================
# Student Training Configuration (Behavioral Cloning)
# ============================================================================

TRAINING_CONFIG = config_dict.create(
    # Number of training steps (gradient updates)
    # Start with same as velocity prediction, may need adjustment
    num_steps=150000,

    # Batch size for training
    batch_size=1024,

    # Adam optimizer learning rate
    # Start with same as velocity, may need tuning
    learning_rate=1e-3,

    # Fraction of data to use for validation
    # 0.1% (0.001) is sufficient for large datasets (12M+ samples)
    validation_split=0.001,

    # Network architecture: hidden layer sizes
    # Student network: 70D obs → hidden → 2*H dimensional output
    # Same hidden layers as velocity network for fair comparison
    hidden_layer_sizes=(512, 256, 128),

    # Trajectory-specific parameters
    trajectory_horizon=10,  # Must match TRAJECTORY_CONFIG.horizon
    trajectory_scale=5.0,   # Must match TRAJECTORY_CONFIG.trajectory_scale

    # Evaluation frequency
    eval_frequency=500,

    # Checkpoint frequency
    checkpoint_frequency=5000,

    # Output directory for training checkpoints and logs
    save_dir="data/navigation/imitation/training/forest_trajectory",

    # Random seed for reproducibility
    seed=42,

    # Optional: Path to checkpoint to resume training from
    resume_from=None,
)

# ============================================================================
# Student Evaluation Configuration
# ============================================================================

EVALUATION_CONFIG = config_dict.create(
    # Number of episodes to evaluate
    num_episodes=100,

    # Maximum steps per episode
    max_steps=10000,

    # Output directory for evaluation results
    output_dir="data/navigation/imitation/evaluation/forest_trajectory",

    # Random seed for reproducibility
    seed=42,

    # Environment to evaluate in
    env_name=ENV_NAME,

    # Locomotion checkpoint to use during evaluation
    locomotion_checkpoint=LOCOMOTION_CHECKPOINT,

    # Trajectory mode enabled
    trajectory_mode=True,
    trajectory_horizon=10,  # Must match training config

    # Pure pursuit config for inference
    pure_pursuit_config=TRAJECTORY_CONFIG.pure_pursuit,

    # Whether to save trajectory visualizations
    save_trajectories=True,  # Enable for trajectory analysis

    # Whether to generate videos of evaluation episodes
    generate_videos=False,
)

# ============================================================================
# Expected Performance Metrics
# ============================================================================

EXPECTED_PERFORMANCE = config_dict.create(
    # Student policy performance target
    student=config_dict.create(
        success_rate=0.75,  # Target: Same as velocity prediction (70-85%)
        avg_steps_per_episode=1800,
        collision_rate=0.10,
        training_time_hours=2,

        # Trajectory-specific metrics
        trajectory_smoothness="TBD",  # May be smoother than velocity prediction
        waypoint_error="TBD",         # MSE between predicted and true waypoints
    ),

    # Training convergence indicators
    training=config_dict.create(
        initial_train_loss="TBD",  # Waypoint MSE (different scale than velocity MSE)
        final_train_loss="TBD",
        convergence_step=100000,
    ),
)

# ============================================================================
# Notes and Quick Start
# ============================================================================

"""
## Quick Start for Trajectory-Based Forest Navigation

### 1. Convert Existing Velocity Dataset to Trajectory Format
```bash
python src/navigation/imitation/forest/convert_to_trajectory_dataset.py \\
  data/navigation/demonstrations/forest/expert_10k_2ksteps_vmap.hdf5 \\
  data/navigation/demonstrations/forest/expert_10k_trajectories.hdf5 \\
  --horizon 10 --dt 0.5
```

**Time:** ~5-10 minutes (fast, just integrating velocities)

**Output:**
- HDF5 with structure: {'observations': (N, 70), 'trajectories': (N, 20), 'episode_starts': (E+1,)}
- Trajectories are in robot-relative frame
- Each trajectory: [x1, y1, x2, y2, ..., x10, y10]

### 2. Train Trajectory Prediction Network (70D → 2*H)
```bash
python src/navigation/imitation/forest/train_trajectory_student.py \\
  data/navigation/demonstrations/forest/expert_10k_trajectories.hdf5 \\
  --num-steps 150000 \\
  --batch-size 1024 \\
  --horizon 10
```

**Time:** ~2 hours on GPU (same as velocity training)

**Expected:**
- Loss reduction from initial → final (TBD after first run)
- Network learns to predict smooth trajectories toward goal
- Checkpoint saved to data/navigation/imitation/training/forest_trajectory/

### 3. Evaluate Trajectory Prediction + Pure Pursuit
```bash
python src/navigation/imitation/forest/eval_forest_student.py \\
  data/navigation/imitation/training/forest_trajectory/bc_training_TIMESTAMP/checkpoints/best \\
  --trajectory-mode \\
  --horizon 10 \\
  --num-episodes 100
```

**Expected:**
- Success rate: 70-85% (compare with velocity baseline)
- Trajectory visualizations saved for analysis
- Smoother paths compared to direct velocity prediction

## Key Differences from Velocity Prediction

| Aspect | Velocity Prediction | Trajectory Prediction |
|--------|---------------------|----------------------|
| **Network output** | 3D [vx, vy, vyaw] | 2*H [x1, y1, ..., xH, yH] |
| **Training loss** | MSE on velocities | MSE on waypoints |
| **Inference** | obs → network → velocity | obs → network → trajectory → pure pursuit → velocity |
| **Interpretability** | Low (velocity commands) | High (visible waypoints) |
| **Smoothness** | Depends on network | Potentially smoother (pure pursuit) |

## Advantages of Trajectory Prediction

1. **Interpretability**: Can visualize predicted waypoints
2. **Smoothness**: Pure pursuit naturally smooths velocity commands
3. **Horizon awareness**: Network sees longer-term goals
4. **Modular**: Can swap pure pursuit controller without retraining

## Potential Challenges

1. **Higher dimensional output**: 2*H (e.g., 20) vs 3 for velocity
2. **Compounding errors**: Errors in early waypoints affect later ones
3. **Coordinate frame sensitivity**: Must be in robot-relative frame
4. **Pure pursuit limitations**: May not handle sharp turns as well

## Hyperparameter Tuning

### Trajectory Horizon
- **Short (H=5, 2.5s)**: Faster reactions, more myopic
- **Medium (H=10, 5.0s)**: Balanced (recommended starting point)
- **Long (H=20, 10s)**: Long-term planning, but harder to train

### Time Step (dt)
- **Fast (dt=0.25s)**: Fine-grained control, more waypoints needed
- **Medium (dt=0.5s)**: Balanced (recommended starting point)
- **Slow (dt=1.0s)**: Coarse control, fewer waypoints

### Trajectory Scale
- **Small (3.0m)**: Conservative predictions
- **Medium (5.0m)**: Balanced (recommended)
- **Large (10.0m)**: Aggressive long-range planning

## Troubleshooting

### Poor Performance Compared to Velocity Baseline
1. Check trajectory conversion quality (visualize waypoints)
2. Tune pure pursuit lookahead distance
3. Try different trajectory scales
4. Increase network capacity if needed

### Predicted Trajectories Look Strange
1. Verify trajectories are in robot-relative frame
2. Check trajectory scale matches training config
3. Visualize training data to see expected patterns
4. May need different output activation (try tanh vs linear)

### Training Not Converging
1. Start with smaller horizon (H=5)
2. Check loss scale (waypoint MSE vs velocity MSE)
3. Try different learning rates
4. Verify dataset quality (run conversion script with --debug)
"""
