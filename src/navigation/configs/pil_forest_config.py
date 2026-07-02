"""
Privileged Imitation Learning (PIL) Configuration for Forest Navigation

This configuration adapts the PIL pipeline for obstacle-dense forest navigation:
1. Uses forest expert (A* + Pure Pursuit) instead of Pure Pursuit only
2. Student observes 70D (6D base + 64D LIDAR) instead of 6D
3. Expert uses privileged obstacle positions
4. Longer episodes (10,000 steps) to handle complex paths

Target Performance:
- Expert: 100% success rate (achieved in validation)
- Student: 70-85% success rate (typical for PIL)
"""

from ml_collections import config_dict

# ============================================================================
# Environment Configuration
# ============================================================================

ENV_NAME = "Go1NavigationForestEnvV3"

# Forest environment configuration
ENV_CONFIG = config_dict.create(
    ctrl_dt=0.02,
    # Match expert validation max_steps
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
# Forest Expert Configuration
# ============================================================================

FOREST_EXPERT_CONFIG = config_dict.create(
    # IMPORTANT: Must match data collection parameters in collect_demos_vmap.py
    # Data was collected with max_speed=0.75, max_yaw_rate=0.75
    max_speed=0.75,
    max_yaw_rate=0.75,
    lookahead_distance=1.0,
    replan_distance=2.0,
    goal_threshold=0.5,
)

# ============================================================================
# Data Collection Configuration
# ============================================================================

COLLECTION_CONFIG = config_dict.create(
    # Number of expert demonstration episodes to collect
    # Recommended: 2000-3000 episodes for forest navigation
    # (More complex than obstacle-free, need more data)
    num_episodes=3000,

    # Maximum steps per episode
    # Must match environment episode_length (10,000 for forest)
    max_steps=10000,

    # Output directory for collected demonstrations
    output_dir="data/navigation/demonstrations/forest",

    # Random seed for reproducibility
    seed=42,

    # Environment to collect demonstrations from
    env_name=ENV_NAME,

    # Locomotion checkpoint to use during collection
    locomotion_checkpoint=LOCOMOTION_CHECKPOINT,

    # Forest expert configuration
    expert_config=FOREST_EXPERT_CONFIG,
)

# ============================================================================
# Student Training Configuration (Behavioral Cloning)
# ============================================================================

TRAINING_CONFIG = config_dict.create(
    # Number of training steps (gradient updates)
    # Recommended: 150,000 for forest navigation
    # (More complex than obstacle-free, needs longer training)
    num_steps=150000,

    # Batch size for training
    # Larger dataset (3000 eps) allows larger batch
    batch_size=1024,

    # Adam optimizer learning rate
    # Conservative for forest navigation
    learning_rate=1e-3,

    # Fraction of data to use for validation
    # 0.1% (0.001) is sufficient for large datasets (12M+ samples)
    validation_split=0.001,

    # Network architecture: hidden layer sizes
    # Student network: 70D obs (6D base + 64D LIDAR) → hidden → 3D action
    # Larger network for more complex task
    hidden_layer_sizes=(512, 256, 128),  # ~172k parameters

    # Evaluation frequency
    eval_frequency=500,

    # Checkpoint frequency
    checkpoint_frequency=5000,

    # Output directory for training checkpoints and logs
    save_dir="data/navigation/imitation/training/forest",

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
    # Use 100 for quick validation, 640 for thorough analysis
    num_episodes=100,

    # Maximum steps per episode
    max_steps=10000,

    # Output directory for evaluation results
    output_dir="data/navigation/imitation/evaluation/forest",

    # Random seed for reproducibility
    seed=42,

    # Environment to evaluate in
    env_name=ENV_NAME,

    # Locomotion checkpoint to use during evaluation
    locomotion_checkpoint=LOCOMOTION_CHECKPOINT,

    # Whether to save trajectory visualizations
    save_trajectories=False,

    # Whether to generate videos of evaluation episodes
    generate_videos=False,
)

# ============================================================================
# Expected Performance Metrics
# ============================================================================

EXPECTED_PERFORMANCE = config_dict.create(
    # Expert (A* + Pure Pursuit) performance
    expert=config_dict.create(
        success_rate=1.0,  # 100% (validated)
        avg_steps_per_episode=1500,  # ~1500-2000 steps in forest
        collision_rate=0.0,  # 0% (validated)
        trajectory_type="a_star_paths",
    ),

    # Student policy performance target
    student=config_dict.create(
        success_rate=0.75,  # 70-85% target (underperforms expert)
        avg_steps_per_episode=1800,  # Within 20% of expert
        collision_rate=0.10,  # <10% target
        training_time_hours=2,  # ~2 hours on GPU
    ),

    # Training convergence indicators
    training=config_dict.create(
        initial_train_loss=1.5,  # Typical initial loss for forest
        final_train_loss=0.2,    # Target final loss (~85% reduction)
        convergence_step=100000,  # Expected convergence point
    ),
)

# ============================================================================
# Notes and Quick Start
# ============================================================================

"""
## Quick Start for Forest Navigation PIL

### 1. Collect Expert Demonstrations (100% success rate expert)
```bash
python src/navigation/main.py collect-forest-demos \\
  --num-episodes 3000 \\
  --output data/navigation/demonstrations/forest/expert_3k.hdf5
```

**Time:** ~6-8 hours (3000 episodes × 8 seconds per episode)

**Expected:**
- 3000 successful demonstrations
- ~4.5M transitions
- Diverse forest configurations

### 2. Train Student Policy (70D → 3D)
```bash
python src/navigation/main.py train-forest-student \\
  data/navigation/demonstrations/forest/expert_3k.hdf5 \\
  --num-steps 150000 \\
  --batch-size 1024
```

**Time:** ~2 hours on GPU

**Expected:**
- Loss reduction: 1.5 → 0.2 (~85%)
- Convergence around 100k steps

### 3. Evaluate Student Policy
```bash
python src/navigation/main.py eval-forest-student \\
  data/navigation/imitation/training/forest/bc_training_TIMESTAMP/checkpoints/best \\
  --num-episodes 100
```

**Expected:**
- Success rate: 70-85%
- Collision rate: <10%
- Performance close to expert

## Key Differences from Obstacle-Free PIL

| Aspect | Obstacle-Free | Forest | Reason |
|--------|---------------|--------|--------|
| **Observations** | 6D base | 70D (6D + 64D LIDAR) | Need obstacle sensing |
| **Expert** | Pure Pursuit | A* + Pure Pursuit | Path planning required |
| **Episodes** | 1,000 | 3,000 | More complexity |
| **Max steps** | 500 | 10,000 | Longer paths |
| **Network size** | (256, 128, 64) | (512, 256, 128) | More complex task |
| **Training steps** | 50,000 | 150,000 | More data to learn |
| **Expected success** | ~100% | 70-85% | Harder task |

## Troubleshooting Forest Navigation

### Low Success Rate (<60%)
1. Collect more demonstrations (try 5000 episodes)
2. Increase network capacity (try (1024, 512, 256))
3. Train longer (try 250,000 steps)
4. Verify expert achieves 100% success

### High Collision Rate (>15%)
1. Check LIDAR observations are correct
2. Verify obstacle positions in demonstrations
3. May need different network architecture
4. Consider adding collision penalty in BC loss

### Training Not Converging
1. Verify dataset quality (check expert success rate)
2. Increase learning rate (try 3e-3)
3. Check for NaN in observations
4. Ensure LIDAR is properly normalized

## Implementation Notes

### Forest Expert Data Collection

The forest expert requires additional privileged information:
- **Obstacle positions**: (N, 2) array of tree positions
- Used by A* planner for path planning
- Student doesn't see these (uses LIDAR instead)

**Modified `_extract_privileged_state()`:**
```python
return {
    'robot_pos': data.qpos[:2],
    'robot_vel': data.qvel[:2],
    'robot_heading': robot_heading,
    'goal_pos': info['goal_position'],
    'obstacle_positions': info['obstacle_positions'],  # For forest expert
}
```

### Student Network Architecture

70D input requires larger network:
- Input layer: 70 units (6D base + 64D LIDAR)
- Hidden: (512, 256, 128) ≈ 172,000 parameters
- Output: 3D velocity commands [vx, vy, vyaw]

Compared to obstacle-free:
- Input: 6 units
- Hidden: (256, 128, 64) ≈ 43,000 parameters
- Output: 3D
"""
