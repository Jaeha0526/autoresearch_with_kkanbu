# Privileged Imitation Learning (PIL) for Navigation

This document describes the Privileged Imitation Learning (PIL) implementation for quadrupedal robot navigation in both **obstacle-free** and **forest (obstacle-rich)** environments. PIL achieves high success rates by learning from expert demonstrations with privileged information.

## Overview

Privileged Imitation Learning is a sample-efficient approach that learns navigation policies by imitating an expert controller that has access to privileged information (perfect localization, known goal positions, obstacle positions). The student policy learns to produce the same actions as the expert, but using only the robot's onboard sensors (LIDAR for obstacle detection).

**Two Environments**:
1. **Obstacle-Free (Open)**: Simple goal-reaching with no obstacles (100% success rate)
2. **Forest**: Navigation through randomly placed obstacles using LIDAR (research in progress)

### Performance Summary (Obstacle-Free Environment)

| Metric | RL (PPO) | PIL (BC) | Improvement |
|--------|----------|----------|-------------|
| **Success Rate** | 99.4% | **100%** | +0.6% |
| **Time to Goal** | 201 ± 116 steps | **177 ± 71 steps** | **12% faster** |
| **Command Smoothness** | 0.204 | **0.0038** | **53x smoother** |
| **Training Time** | ~6 hours | **~5 minutes** | **72x faster** |
| **Sample Efficiency** | 300M env steps | **1000 demonstrations** | **300,000x better** |

## Architecture

## Obstacle-Free Environment

### Expert: Pure Pursuit Controller

The obstacle-free expert uses a **Pure Pursuit** controller with privileged information:

**Inputs (Privileged)**:
- Robot position: [x, y] (perfect localization)
- Robot velocity: [vx, vy] (perfect velocity estimation)
- Robot heading: yaw angle (perfect orientation)
- Goal position: [gx, gy] (known target location)

**Outputs**:
- Velocity commands: [vx, vy, vyaw]

**Algorithm**:
```python
def pure_pursuit_expert(robot_pos, robot_vel, robot_heading, goal_pos,
                        min_alignment_factor=0.3):
    # Calculate desired heading to goal
    to_goal = goal_pos - robot_pos
    distance = norm(to_goal)
    desired_heading = atan2(to_goal[1], to_goal[0])

    # Calculate yaw error with wrap-around
    yaw_error = wrap_angle(desired_heading - robot_heading)

    # Proportional control
    vyaw = Kp_yaw * yaw_error

    # Forward velocity: scale by alignment, clamp to min_alignment_factor
    alignment = cos(yaw_error)
    vx = min(max_vel, Kp_vel * distance) * max(alignment, min_alignment_factor)

    # No lateral velocity (differential drive style)
    vy = 0.0

    return [vx, vy, vyaw]
```

**Key Parameters**:
- `Kp_yaw = 3.0`: Proportional gain for angular velocity
- `Kp_vel = 0.5`: Proportional gain for forward velocity
- `max_vel = 1.5`: Maximum forward velocity
- `vyaw_limit = ±1.2`: Angular velocity clipping
- `min_alignment_factor = 0.3`: Minimum forward speed scaling when misaligned.
  Set to `0.0` to allow in-place rotation (robot stops and turns before moving forward).
  Set to `0.3` (default) for always-forward behavior (produces sweeping arcs).

### Student: 3-Layer MLP

The student policy uses behavioral cloning to imitate the expert:

**Architecture**:
```
Input (6D) → Dense(256, tanh) → Dense(128, tanh) → Dense(64, tanh) → Output (3D, tanh)
```

**Inputs (Non-Privileged)**:
- Goal direction: 2D unit vector toward goal (in global frame)
- Normalized distance: 1D scalar distance to goal
- Robot position: [x, y] (for situational awareness)
- Robot heading: yaw angle

**Outputs**:
- Velocity commands: [vx, vy, vyaw] with tanh activation ([-1, 1])

**Parameters**:
- Total parameters: 43,139
- Activation: `tanh` throughout
- Output scaling: Not needed (tanh range sufficient for commands)

---

## Forest Environment (With Obstacles)

### Expert: A* + Pure Pursuit Hybrid

The forest expert combines **A* path planning** with **Pure Pursuit** control to navigate around obstacles:

**Inputs (Privileged)**:
- Robot position: [x, y] (perfect localization)
- Robot heading: yaw angle
- Goal position: [gx, gy] (known target)
- **Obstacle positions: [N, 2] array** (privileged - perfect obstacle knowledge)

**Algorithm**:
1. **Global Planning**: Use A* on occupancy grid to find collision-free path
2. **Local Control**: Follow path waypoints using Pure Pursuit controller
3. **Replanning**: Recompute path if robot deviates from planned trajectory

**Outputs**:
- Velocity commands: [vx, vy, vyaw]

**Key Parameters**:
- A* grid resolution: 0.5m cells
- Planning horizon: Full path to goal
- Waypoint lookahead: 2.0m
- Obstacle inflation radius: 0.6m (tree radius 0.3m + robot radius 0.3m)
- `min_alignment_factor`: 0.3 (default) or 0.0 (allow in-place rotation).
  Controls whether the robot always moves forward while turning (0.3) or can stop
  and rotate in place when facing away from the next waypoint (0.0).

### Student: 3-Layer MLP with LIDAR

The student policy learns to navigate using only LIDAR sensor data:

**Architecture**:
```
Input (70D) → Dense(512, tanh) → Dense(256, tanh) → Dense(128, tanh) → Output (3D, tanh)
```

**Inputs (Non-Privileged - LIDAR-based)**:
- Goal direction: 2D unit vector toward goal (global frame)
- Normalized distance: 1D scalar distance to goal
- Robot position: [x, y] (for curriculum learning)
- Robot heading: yaw angle
- **LIDAR scan: 64D range measurements** (simulated 2D LIDAR)
  - 64 beams spanning 360° around robot
  - Max range: 10.0m
  - Returns distance to nearest obstacle in each direction

**LIDAR Simulation**:
```python
def simulate_lidar_2d(robot_pos, robot_heading, obstacles):
    # 64 beams evenly distributed over 360°
    angles = linspace(0, 2π, 64)

    for beam_angle in angles:
        # Cast ray from robot in world frame
        world_angle = robot_heading + beam_angle
        ray_dir = [cos(world_angle), sin(world_angle)]

        # Find intersection with each obstacle
        distances = compute_ray_obstacle_intersections(
            robot_pos, ray_dir, obstacles, obstacle_radius=0.3
        )

        # Return minimum distance (or max_range if no hit)
        lidar_reading = min(distances) if distances else 10.0

    return lidar_scan  # Shape: [64]
```

**Outputs**:
- Velocity commands: [vx, vy, vyaw] with action scaling
  - vx: [0, 1.5] m/s (forward velocity)
  - vy: [-0.6, 0.6] m/s (lateral velocity)
  - vyaw: [-1.2, 1.2] rad/s (yaw rate)

**Parameters**:
- Total parameters: 200,963
- Observation size: 70D (6D base + 64D LIDAR)
- Action size: 3D
- Activation: `tanh` throughout
- Output scaling: **Enabled** (maps tanh [-1,1] to expert action ranges)

### Environment Configuration

**Forest Spawning** (Poisson Point Process):
- Room size: 30m × 60m
- Tree density: δ = 1/25 trees/m²
- Tree diameter: ~0.6m
- Expected trees per episode: ~72 trees
- Actual trees: Poisson(72) → typically 50-100 trees

**Collision Detection**:
- Collision threshold: 0.6m (tree radius 0.3m + robot radius 0.3m)
- Collision penalty: -10.0
- Boundary penalty: Smooth function from 0.6m to 1.1m
- Episode terminates on collision

---

## Training Process

### 1. Demonstration Collection

#### Obstacle-Free Environment

Collect expert demonstrations using Pure Pursuit controller:

```bash
cd /workspace/jerryzhang/playground_test
source activate.sh
JAX_SKIP_CUDA_CONSTRAINTS_CHECK=1 python src/navigation/imitation/open/collect_demonstrations.py collect \
  --num-episodes 1000 \
  --output data/navigation/demonstrations/open/expert_1k.hdf5
```

**Parameters**:
- `--num-episodes`: Number of episodes to collect (default: 1000)
- `--output`: Path to save HDF5 dataset
- `--max-steps`: Maximum steps per episode (default: 500)
- `--locomotion-checkpoint`: Locomotion policy to use

**Dataset Structure**:
```
expert_1k.hdf5:
  observations/     # Shape: [N, 6] - navigation observations
  actions/          # Shape: [N, 3] - expert velocity commands
  episode_starts/   # Episode boundaries for sequential data
```

**Collection Statistics**:
- Episodes: 1000
- Transitions: ~200,000 (avg 200 steps/episode)
- Expert success rate: 100%
- Coverage: 0-10m goal distances, all orientations

#### Forest Environment

Collect expert demonstrations using A* + Pure Pursuit hybrid:

```bash
JAX_SKIP_CUDA_CONSTRAINTS_CHECK=1 python src/navigation/imitation/forest/collect_forest_demos.py \
  --num-episodes 3000 \
  --output data/navigation/demonstrations/forest/expert_3k.hdf5 \
  --max-steps 10000
```

**Parameters**:
- `--num-episodes`: Number of episodes to collect (default: 3000)
- `--output`: Path to save HDF5 dataset
- `--max-steps`: Maximum steps per episode (default: 10000, forest needs longer)
- `--locomotion-checkpoint`: Locomotion policy checkpoint
- `--seed`: Random seed for reproducibility

**Dataset Structure**:
```
expert_3k.hdf5:
  observations/     # Shape: [N, 70] - LIDAR + navigation observations
  actions/          # Shape: [N, 3] - expert velocity commands
  episode_starts/   # Episode boundaries for sequential data
```

**Collection Statistics** (3000 episodes):
- Total transitions: ~600,000 (avg 200 steps/episode)
- Expert success rate: ~70-80% (obstacle avoidance is challenging)
- Failed episodes: Timeout or collision (still included in dataset)
- Coverage: 0-50m goal distances, random obstacle configurations
- Collection time: ~4-6 hours (A* planning is slower than Pure Pursuit)

### 2. Behavioral Cloning Training

#### Obstacle-Free Environment

Train the student policy using supervised learning:

```bash
python src/navigation/imitation/open/train_student.py \
  data/navigation/demonstrations/open/expert_1k.hdf5 \
  --num-steps 50000 \
  --batch-size 512 \
  --learning-rate 0.001
```

**Training Parameters**:
- **Loss function**: Mean Squared Error (MSE)
  ```
  L(θ) = (1/N) Σ ||π_θ(o_i) - a_expert||²
  ```
- **Optimizer**: Adam with learning rate 0.001
- **Batch size**: 512 transitions per update
- **Training steps**: 50,000 (typically converges in ~30k)
- **Validation split**: 20% holdout for early stopping
- **Training time**: ~5 minutes on GPU

**Training Progress**:
```
Step 10000: train_loss=0.0015, val_loss=0.0012
Step 20000: train_loss=0.0006, val_loss=0.0005
Step 30000: train_loss=0.0003, val_loss=0.0003
Step 40000: train_loss=0.0002, val_loss=0.0002
Step 50000: train_loss=0.0002, val_loss=0.0002 ✓ Best
```

**Final Loss**: 0.00023 (near-perfect imitation)

#### Forest Environment

Train the student policy on LIDAR + navigation observations:

```bash
# Basic usage with CLI options
python src/navigation/imitation/forest/train_forest_student.py \
  data/navigation/demonstrations/forest/expert_10k.hdf5 \
  --num-steps 150000 \
  --batch-size 1024 \
  --learning-rate 1e-3

# Using config file (recommended)
python src/navigation/imitation/forest/train_forest_student.py \
  data/navigation/demonstrations/forest/expert_10k.hdf5 \
  --config src/navigation/imitation/forest/configs/velocity_training_config.yaml

# Resume from checkpoint
python src/navigation/imitation/forest/train_forest_student.py \
  data/navigation/demonstrations/forest/expert_10k.hdf5 \
  --resume-from data/navigation/imitation/training/forest/bc_training_TIMESTAMP/checkpoints/step_50000
```

Default configuration from `src/navigation/configs/pil_forest_config.py`:
- Training steps: 150,000
- Batch size: 1024
- Learning rate: 0.001
- Network: (512, 256, 128) - larger than obstacle-free due to 70D input
- Save directory: `data/navigation/imitation/training/forest/`

Config file templates available at:
- `src/navigation/imitation/forest/configs/velocity_training_config.yaml`
- `src/navigation/imitation/forest/configs/trajectory_training_config.yaml`

**Training Parameters**:
- **Loss function**: Mean Squared Error (MSE)
- **Optimizer**: Adam with learning rate 0.001
- **Training time**: ~2 hours on GPU
- **Validation split**: 10% holdout

**Learning Rate Scheduling**:

Both training scripts support LR scheduling with warmup:

```bash
# Cosine annealing with warmup
python src/navigation/imitation/forest/train_forest_student.py \
  data/navigation/demonstrations/forest/expert_10k.hdf5 \
  --lr-schedule cosine \
  --warmup-steps 1000 \
  --min-lr-ratio 0.01
```

| Parameter | Options | Default | Description |
|-----------|---------|---------|-------------|
| `--lr-schedule` | `constant`, `cosine`, `linear` | `constant` | LR schedule type |
| `--warmup-steps` | integer | `0` | Linear warmup steps |
| `--min-lr-ratio` | float | `0.01` | Min LR = peak_lr * ratio |

**Early Stopping:**

Training automatically stops when validation loss doesn't improve:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--patience` | `20` | Evaluations without improvement before stopping |
| `--min-improvement` | `0.001` | Minimum relative improvement (0.1%) |
| `--no-early-stopping` | - | Flag to disable early stopping |

**Expected Training Progress**:
```
Step 100000: train_loss=0.035, val_loss=0.034
Step 200000: train_loss=0.015, val_loss=0.014
Step 300000: train_loss=0.008, val_loss=0.007
Step 400000: train_loss=0.005, val_loss=0.004
Step 500000: train_loss=0.003, val_loss=0.003 ✓ Best
```

**Final Loss**: ~0.003 (higher than obstacle-free due to LIDAR noise and imperfect expert)

### 3. Evaluation

#### Obstacle-Free Environment

Evaluate the trained student policy:

```bash
JAX_SKIP_CUDA_CONSTRAINTS_CHECK=1 python src/navigation/imitation/open/evaluate_student.py \
  data/navigation/imitation/training/open/bc_training_<timestamp>/checkpoints/best \
  --locomotion-checkpoint <locomotion_checkpoint> \
  --num-episodes 640 \
  --max-steps 700
```

**Evaluation Metrics**:
- Success rate: % of episodes reaching goal
- Time to goal: Steps taken (mean ± std)
- Path efficiency: optimal_distance / actual_distance
- Command smoothness: Variation in velocity commands
- Distance improvement: initial_distance - final_distance

**Outputs**:
- `results.json`: Complete metrics and configuration
- `success_by_distance.png`: Success rate across distance ranges
- `time_distribution.png`: Cumulative success over time
- `trajectories.png`: Sample trajectory visualizations

#### Forest Environment

Evaluate the trained student policy in forest with obstacles:

```bash
JAX_SKIP_CUDA_CONSTRAINTS_CHECK=1 python src/navigation/imitation/forest/eval_forest_student.py \
  --student-checkpoint data/navigation/imitation/training/forest/bc_training_<timestamp>/checkpoints/best \
  --locomotion-checkpoint <locomotion_checkpoint> \
  --num-episodes 100 \
  --max-steps 10000
```

**Evaluation Metrics** (Forest-Specific):
- Success rate: % of episodes reaching goal without collision
- Collision rate: % of episodes ending in collision
- Fall rate: % of episodes where robot fell
- Time to goal: Steps taken for successful episodes
- Path efficiency: Comparison to optimal (obstacle-free) path
- Command smoothness: Variation in velocity commands
- **LIDAR usage**: How well student uses LIDAR for obstacle avoidance

**Outputs**:
- `evaluation_results.json`: Complete metrics and forest-specific stats
- `plots/trajectory_heatmap.png`: Spatial distribution of successful/failed episodes
- `plots/success_by_distance.png`: Success rate vs goal distance
- `plots/collision_analysis.png`: Collision locations and causes
- `plots/command_distributions.png`: vx, vy, vyaw histograms
- Sample trajectory visualizations with obstacles and LIDAR scans

**Expected Performance** (with 3000 demonstrations):
- Success rate: 50-70% (lower than obstacle-free due to obstacles)
- Collision rate: 10-20%
- Timeout rate: 20-40% (student gets stuck or takes too long)
- Time to goal (successful): 200-400 steps
- Path efficiency: 0.6-0.8 (longer paths to avoid obstacles)

**Current Status**: Research in progress. Student performance is limited by:
1. LIDAR-only sensing (no perfect obstacle positions)
2. Expert success rate ~70% (imperfect demonstrations)
3. A* planning can be conservative (expert takes longer paths)
4. Hierarchical control limitations (see `HIERARCHICAL_CONTROL_LIMITATION_ANALYSIS.md`)

---

## Key Findings

### 1. Critical Vyaw Bug Fix

**Problem**: The original implementation extracted robot heading from `data.qpos[5]`, which is actually the **quaternion Y component (qy)**, not the yaw angle. This corrupted the goal_direction observation.

**Impact**:
- Expert success rate: 22% → 100% after fix
- Student success rate: 9% → 100% after fix
- BC training loss: 0.086 → 0.00023 (370x improvement)

**Solution**: Properly convert quaternion [qw, qx, qy, qz] to yaw angle:
```python
quat = data.qpos[3:7]  # [qw, qx, qy, qz]
yaw = arctan2(2*(qw*qz + qx*qy), 1 - 2*(qy² + qz²))
```

**Files Fixed**:
- `src/navigation/envs/go1_navigation_env.py`
- `src/navigation/imitation/open/data_collector.py`
- `src/navigation/planning/validate_expert.py`
- `src/navigation/imitation/open/evaluate_student.py`

### 2. Action Scaling Not Required

Initial hypothesis: Student network's tanh activation ([-1, 1]) requires post-hoc scaling to match expert's larger action ranges (vx: [0, 1.5], vyaw: [-1.2, 1.2]).

**Result**: With correct observations (fixed vyaw), **no action scaling needed**! The tanh output range is sufficient, and the network learns to use appropriate magnitudes.

### 3. PIL vs RL Comparison

**Advantages of PIL**:
1. **Sample efficiency**: 1000 demos vs 300M environment steps
2. **Training speed**: 5 minutes vs 6 hours
3. **Smoother control**: 53x less command variation
4. **Perfect success**: 100% across all distance ranges
5. **Faster navigation**: 12% fewer steps to goal

**Limitations of PIL**:
1. **Privileged information required**: Needs perfect localization and goal knowledge during demonstration collection
2. **Limited to expert performance**: Cannot exceed expert's capabilities
3. **Requires working expert**: Expert must achieve high success rate

**When to Use PIL**:
- Perfect localization available (simulation, motion capture, SLAM)
- Clear expert policy exists
- Sample efficiency is critical
- Smooth, predictable behavior preferred

**When to Use RL**:
- No expert available
- Need to discover novel behaviors
- Privileged information unavailable
- Want to potentially exceed human/expert performance

### 4. Distance Coverage

Both RL and PIL were evaluated on similar goal distance distributions:

| Distance Range | RL Episodes | PIL Episodes | RL Success | PIL Success |
|----------------|-------------|--------------|------------|-------------|
| 0-2m | 103 | 100 | 100% | 100% |
| 2-4m | 202 | 189 | 99.0% | 100% |
| 4-6m | 216 | 226 | 100% | 100% |
| 6-8m | 98 | 106 | 99.0% | 100% |
| 8m+ | 21 | 19 | - | 100% |

**Mean distance**: RL 4.16m, PIL 4.24m (similar coverage)

### 5. Forest Navigation Challenges

**LIDAR-Based Learning**: The forest environment introduces significant new challenges:

1. **Privileged Information Gap**: Expert has perfect obstacle positions, student only has LIDAR
   - Expert can plan globally with A* using perfect obstacle map
   - Student must react locally to LIDAR measurements
   - This creates a fundamental distribution shift between expert and student

2. **Imperfect Expert**: A* + Pure Pursuit hybrid achieves ~70-80% success rate
   - Path planning can fail in dense obstacle regions
   - Pure Pursuit can collide when following aggressive waypoints
   - Failed demonstrations still provide useful obstacle avoidance behaviors

3. **High-Dimensional Observations**: 70D input (6D base + 64D LIDAR) vs 6D in obstacle-free
   - Requires larger network: (512, 256, 128) vs (256, 128, 64)
   - More training data needed: 3000 episodes vs 1000 episodes
   - Longer training time: 500k steps vs 50k steps

4. **Action Scaling Required**: Student needs output scaling to match expert action ranges
   - Expert can command full velocity range based on perfect planning
   - Student's tanh outputs need scaling: vx→[0,1.5], vy→[-0.6,0.6], vyaw→[-1.2,1.2]

5. **Evaluation Metrics**: Forest requires new metrics beyond success rate
   - Collision rate: % of episodes ending in collision
   - Path efficiency: How much longer than obstacle-free optimal path
   - LIDAR usage: Whether student learns to use LIDAR for avoidance
   - Stuck detection: Episodes that timeout without progress

**Current Research Status**: Forest navigation is an active research area. The hierarchical control architecture (fixed locomotion policy + navigation policy) limits the effectiveness of PIL for obstacle avoidance. See `HIERARCHICAL_CONTROL_LIMITATION_ANALYSIS.md` for detailed analysis.

### 6. Environment Comparison Table

| Aspect | Obstacle-Free | Forest |
|--------|--------------|--------|
| **Observation Size** | 6D | 70D (6D + 64D LIDAR) |
| **Network Size** | (256, 128, 64) | (512, 256, 128) |
| **Expert Type** | Pure Pursuit | A* + Pure Pursuit |
| **Expert Success** | 100% | 70-80% |
| **Training Episodes** | 1000 | 3000 |
| **Training Steps** | 50,000 | 500,000 |
| **Training Time** | ~5 minutes | ~2 hours |
| **Student Success** | 100% | 50-70% |
| **Action Scaling** | Not needed | Required |
| **Main Challenge** | Goal reaching | Obstacle avoidance |
| **Privileged Info** | Goal position | Goal + obstacle positions |

## Implementation Details

### File Structure

```
src/navigation/imitation/
├── core/
│   └── bc_trainer.py                # Behavioral cloning trainer class
├── open/                            # Obstacle-free environment
│   ├── collect_demonstrations.py   # Expert demonstration collection
│   ├── train_student.py             # BC training script
│   ├── evaluate_student.py          # Student evaluation with metrics
│   └── data_collector.py            # Demonstration data collection utils
└── forest/                          # Forest environment with obstacles
    ├── collect_forest_demos.py      # Forest demo collection
    ├── collect_forest_demos_vmap.py # Fast parallel data collection (RECOMMENDED)
    ├── train_forest_student.py      # Forest BC training (velocity prediction)
    ├── train_trajectory_student.py  # Forest BC training (trajectory prediction)
    ├── eval_forest_student.py       # Forest evaluation
    ├── forest_data_collector.py     # Forest data collector
    └── configs/                     # YAML training configs
        ├── velocity_training_config.yaml    # Velocity prediction config
        └── trajectory_training_config.yaml  # Trajectory prediction config

src/navigation/planning/
├── pure_pursuit_expert.py       # Pure Pursuit expert implementation
└── validate_expert.py           # Expert validation script

src/navigation/networks/
└── student_policy_network.py    # Student MLP architecture
```

### Data Format

#### Obstacle-Free Environment

**HDF5 Dataset Structure**:
```python
{
    'observations': np.ndarray,  # Shape: [N, 6]
        # [goal_direction_x, goal_direction_y, normalized_distance,
        #  robot_x, robot_y, robot_heading]

    'actions': np.ndarray,       # Shape: [N, 3]
        # [vx, vy, vyaw]

    'episode_starts': np.ndarray  # Shape: [num_episodes + 1]
        # Indices marking start of each episode
}
```

#### Forest Environment

**HDF5 Dataset Structure**:
```python
{
    'observations': np.ndarray,  # Shape: [N, 70]
        # First 6D: [goal_direction_x, goal_direction_y, normalized_distance,
        #            robot_x, robot_y, robot_heading]
        # Next 64D: LIDAR scan (360° coverage, max_range=10.0m)
        #   - Beam 0: 0° (robot's forward direction)
        #   - Beam 16: 90° (robot's left)
        #   - Beam 32: 180° (robot's backward)
        #   - Beam 48: 270° (robot's right)

    'actions': np.ndarray,       # Shape: [N, 3]
        # [vx, vy, vyaw]

    'episode_starts': np.ndarray  # Shape: [num_episodes + 1]
        # Indices marking start of each episode
}
```

### Network Weights

**Checkpoint Format** (Orbax):
```
checkpoints/best/
├── params                       # JAX PyTree of network parameters
│   ├── Dense_0/
│   │   ├── kernel: [6, 256]
│   │   └── bias: [256]
│   ├── Dense_1/
│   │   ├── kernel: [256, 128]
│   │   └── bias: [128]
│   ├── Dense_2/
│   │   ├── kernel: [128, 64]
│   │   └── bias: [64]
│   └── Dense_3/
│       ├── kernel: [64, 3]
│       └── bias: [3]
└── metadata.json                # Training metadata (loss, config, etc.)
```

## Advanced Topics

### Demonstration Quality

**Metrics for Expert Quality**:
1. **Success rate**: Should be ≥95% for good demonstrations
2. **Path efficiency**: Optimal_distance / actual_distance ≥ 0.9
3. **Command smoothness**: Low variation in velocity commands
4. **Coverage**: Diverse goal distances and orientations

**Validation**:
```bash
python src/navigation/planning/validate_expert.py \
  --num-episodes 100 \
  --locomotion-checkpoint <checkpoint>
```

### Improving Student Performance

**If student underperforms (<95% success)**:

1. **Check demonstration quality**: Validate expert achieves 100% success
2. **Increase dataset size**: Try 2000-5000 episodes
3. **Tune network architecture**: Try larger networks (512-256-128)
4. **Adjust training duration**: Train longer (100k steps)
5. **Check for bugs**: Verify vyaw extraction is correct!

### Domain Randomization

For sim-to-real transfer, add noise during demonstration collection:

```python
# In data_collector.py
obs_noise = jax.random.normal(key, shape=obs.shape) * 0.05
noisy_obs = obs + obs_noise
```

This makes the student robust to sensor noise and improves real-world performance.

### Comparison Scripts

Compare student vs expert performance:

```bash
python src/navigation/imitation/open/evaluate_student.py compare \
  <student_checkpoint> \
  --locomotion-checkpoint <locomotion_checkpoint> \
  --num-episodes 100
```

This runs both student and expert on the same episodes and provides side-by-side metrics.

## Troubleshooting

### Low Student Success Rate

**Symptom**: Student achieves <50% success rate despite low training loss

**Possible Causes**:
1. **Vyaw extraction bug**: Check all files use proper quaternion-to-yaw conversion
2. **Mismatched observations**: Ensure student and expert see same observation format
3. **Expert failure**: Verify expert achieves >95% success on collection episodes
4. **Distribution shift**: Student evaluated on different distances than training

**Debug Steps**:
```bash
# 1. Validate expert
python src/navigation/planning/validate_expert.py --num-episodes 100

# 2. Check observation structure
python -c "import h5py; f = h5py.File('expert_1k.hdf5', 'r'); print(f['observations'].shape)"

# 3. Verify student network output range
# Student should output similar actions to expert (check evaluate_student.py logs)
```

### High Training Loss

**Symptom**: Validation loss stays >0.01 after 50k steps

**Possible Causes**:
1. **Poor demonstrations**: Expert success rate <90%
2. **Wrong learning rate**: Try 0.0001 or 0.01
3. **Insufficient training**: Try 100k steps
4. **Network too small**: Use larger architecture (512-256-128)

### Jerky Commands

**Symptom**: Student produces high command variation despite smooth expert

**Possible Causes**:
1. **Insufficient training**: Network hasn't fully converged
2. **Noisy demonstrations**: Add command smoothing to expert
3. **Observation noise**: Check for jittery observations

**Solution**: Add temporal consistency to training:
```python
# Penalize command changes
temporal_loss = jnp.mean((actions[1:] - actions[:-1])**2)
total_loss = mse_loss + 0.1 * temporal_loss
```

### Forest-Specific Issues

#### Low Student Success in Forest (<30%)

**Symptom**: Student achieves very low success rate despite reasonable training loss (~0.003)

**Possible Causes**:
1. **Expert success rate too low**: Check expert achieves >70% success
2. **LIDAR not properly integrated**: Verify LIDAR observations are non-zero
3. **Action scaling disabled**: Student needs output scaling for forest (unlike obstacle-free)
4. **Insufficient training data**: Forest requires 3000+ episodes
5. **Network too small**: Use (512, 256, 128) for 70D input

**Debug Steps**:
```bash
# 1. Check expert performance
python src/navigation/imitation/forest/collect_forest_demos.py --num-episodes 100

# 2. Verify LIDAR in dataset
python -c "import h5py; f = h5py.File('forest_expert.hdf5', 'r');
           obs = f['observations'][:100]; print('LIDAR range:', obs[:, 6:].min(), obs[:, 6:].max())"

# 3. Check action scaling is enabled
# In eval_forest_student.py, verify: scale_outputs=True
```

#### High Collision Rate (>30%)

**Symptom**: Student frequently collides with obstacles

**Possible Causes**:
1. **LIDAR not used**: Student ignores LIDAR and relies only on goal direction
2. **Conservative expert**: Expert demonstrations may be too cautious (low velocity near obstacles)
3. **Distribution shift**: Student sees different LIDAR patterns than expert (A* vs reactive)

**Solutions**:
- Collect more diverse demonstrations with varying obstacle densities
- Add LIDAR attention visualization to see which beams student uses
- Try end-to-end RL instead of PIL for forest navigation

#### Student Gets Stuck (High Timeout Rate)

**Symptom**: Student makes minimal progress toward goal before timeout

**Possible Causes**:
1. **Local minima**: Student rotates in place or oscillates
2. **Overly conservative**: Student stops when detecting obstacles, doesn't plan around
3. **Poor vyaw control**: Student can't execute necessary turns

**Debug**:
- Visualize trajectories to see stuck patterns
- Check vyaw commands: should see variety, not all near zero
- Compare student and expert trajectories on same obstacle configuration

## References

- **Pure Pursuit**: Classic path-following algorithm for mobile robots
- **A* Path Planning**: Hart, P. E., Nilsson, N. J., & Raphael, B. (1968). "A Formal Basis for the Heuristic Determination of Minimum Cost Paths"
- **Behavioral Cloning**: Ross, S., & Bagnell, D. (2010). "Efficient reductions for imitation learning"
- **Privileged Information**: Chen et al. (2020). "Learning by Cheating" (CORL)
- **Forest Navigation Environment**: Frey, J. et al. (2023). "Fast and Efficient Locomotion via Learned Gait Transitions" (RSS)
- **LIDAR-Based Navigation**: Pfeiffer, M. et al. (2018). "From Perception to Decision: A Data-driven Approach to End-to-end Motion Planning" (ICRA)

## Citation

If you use this PIL implementation, please cite:
```bibtex
@misc{go1_pil_navigation,
  title={Privileged Imitation Learning for Quadrupedal Navigation},
  author={Your Name},
  year={2025},
  howpublished={GitHub Repository}
}
```
