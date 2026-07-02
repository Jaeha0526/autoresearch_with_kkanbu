# Privileged Imitation Learning (PIL) for Navigation

This directory implements **Privileged Imitation Learning** - a sample-efficient alternative to reinforcement learning that trains navigation policies by imitating expert demonstrations.

## Table of Contents

- [Overview](#overview)
- [Key Concepts](#key-concepts)
- [Expert Algorithms](#expert-algorithms)
  - [Pure Pursuit Expert](#1-pure-pursuit-expert-obstacle-free)
  - [Forest Navigation Expert](#2-forest-navigation-expert-obstacles)
- [Data Collection](#data-collection)
- [Training Process](#training-process)
- [Directory Structure](#directory-structure)
- [Usage Examples](#usage-examples)
  - [Post-Processing Dataset Tools](#post-processing-dataset-tools)
- [Performance Comparison](#performance-comparison)

---

## Overview

**Privileged Imitation Learning (PIL)** is a learning paradigm where:
1. An **expert** uses privileged information (perfect state) to generate optimal actions
2. A **student** learns to imitate the expert using only limited observations
3. Training happens via **behavioral cloning** (supervised learning) instead of RL

### Why PIL?

| Aspect | Reinforcement Learning | Privileged Imitation Learning |
|--------|----------------------|-------------------------------|
| Training Time | ~6 hours (300M steps) | **~5 minutes (50k BC steps)** |
| Sample Efficiency | 300M environment steps | **1000 expert episodes** |
| Success Rate | 99.4% | **100%** |
| Command Smoothness | High variance (0.204) | **53x smoother (0.0038)** |
| Data Needed | None (learns from scratch) | Expert demonstrations |

---

## Key Concepts

### Privileged Information

The **expert** has access to perfect state information from the MuJoCo simulator:

```python
# Expert's privileged state (perfect information)
{
    'robot_pos': [x, y],           # Exact position (no GPS noise)
    'robot_vel': [vx, vy],         # Exact velocity
    'robot_heading': yaw,          # Exact orientation
    'goal_pos': [gx, gy],          # Known goal location
    'obstacle_positions': [[x,y]]  # Known obstacle map (forest only)
}
```

The **student** only sees limited observations:

```python
# Student's observation (6D vector)
[
    goal_direction_x,    # Unit vector pointing to goal
    goal_direction_y,
    normalized_distance, # Normalized distance to goal
    robot_pos_x,         # Position (potentially noisy in real world)
    robot_pos_y,
    robot_heading        # Heading (potentially noisy in real world)
]
```

### The Learning Pipeline

```
┌──────────────┐     ┌──────────────┐     ┌──────────────┐
│   Expert     │────▶│   Dataset    │────▶│   Student    │
│ (Privileged) │     │ (obs, action)│     │  (Limited    │
│              │     │    pairs     │     │     obs)     │
└──────────────┘     └──────────────┘     └──────────────┘
     Perfect               Supervised            Deploys
   information              Learning           in real world
```

1. **Expert** uses privileged info → computes optimal actions
2. **Dataset** stores (student_observation, expert_action) pairs
3. **Student** learns mapping: observation → action via MSE loss

---

## Expert Algorithms

We use two expert controllers depending on the environment:

### 1. Pure Pursuit Expert (Obstacle-Free)

**File**: `src/navigation/planning/pure_pursuit_expert.py`

**Used in**: `Go1NavigationEnv` (flat terrain, no obstacles)

#### Algorithm

```python
def compute_action(robot_pos, robot_vel, robot_heading, goal_pos):
    """
    Compute optimal velocity command [vx, vy, vyaw].

    Pure Pursuit is a classic path-following algorithm that:
    1. Computes the heading error to the goal
    2. Turns proportionally to correct the error
    3. Modulates speed based on alignment and distance
    """

    # STEP 1: Calculate vector to goal
    to_goal = goal_pos - robot_pos
    distance = ||to_goal||

    # STEP 2: Compute desired heading
    desired_heading = atan2(to_goal.y, to_goal.x)
    yaw_error = desired_heading - robot_heading
    # Wrap to [-π, π]
    yaw_error = atan2(sin(yaw_error), cos(yaw_error))

    # STEP 3: Compute angular velocity (proportional control)
    # Gain = 2.0 means we turn twice as fast as the error
    vyaw = clip(yaw_error * 2.0, -max_yaw_rate, max_yaw_rate)

    # STEP 4: Compute forward speed
    # alignment = 1.0 when facing goal
    #           = 0.0 when perpendicular
    #           = -1.0 when facing away
    alignment = cos(yaw_error)

    # Speed ramps up with distance, maxes at slowdown_distance
    desired_speed = min(distance / slowdown_distance, 1.0) * max_speed

    # Reduce speed when turning, but keep minimum 30% speed
    vx = desired_speed * max(alignment, 0.3)

    # STEP 5: No lateral motion (car-like control)
    vy = 0.0

    return [vx, vy, vyaw]
```

#### Key Parameters

```python
PurePursuitExpert(
    max_speed=1.0,           # Maximum linear velocity (m/s)
    max_yaw_rate=1.0,        # Maximum angular velocity (rad/s)
    goal_threshold=0.5,      # Goal success threshold (meters)
    slowdown_distance=2.0,   # Start slowing at this distance
)
```

#### Behavior Characteristics

- **Direct navigation**: Goes straight to goal
- **Smooth turning**: Proportional control prevents oscillations
- **Speed modulation**: Slows down when turning or near goal
- **Car-like motion**: No lateral velocity (vy = 0)
- **Success rate**: 100% on flat terrain

---

### 2. Forest Navigation Expert (Obstacles)

**Files**:
- `src/navigation/planning/astar_planner.py` - A* path planning
- `src/navigation/planning/vectorized_pure_pursuit.py` - Path tracking
- `src/navigation/imitation/forest/generate_scenarios_parallel.py` - Scenario generation
- `src/navigation/imitation/forest/collect_demos_vmap.py` - Demo collection

**Used in**: `Go1NavigationForestEnv` (forest with obstacles)

#### Two-Stage Algorithm

**Stage 1: A* Path Planning** (Global planner)

```python
class AStarPlanner:
    """
    A* algorithm finds shortest collision-free path through obstacles.

    Uses grid-based search with:
    - Heuristic: Euclidean distance to goal (admissible)
    - Cost: Actual path length traveled
    - Obstacle inflation: Robot radius + safety margin
    """

    def plan(start, goal, obstacle_positions, obstacle_radius):
        # STEP 1: Build occupancy grid
        # - Discretize environment into 0.2m × 0.2m cells
        # - Mark cells as occupied within (obstacle_radius + inflation)
        # - Uses vectorized distance computation for speed
        occupancy_grid = build_occupancy_grid(obstacles)

        # STEP 2: A* search
        # - Start from robot grid cell
        # - Goal is target grid cell
        # - Expand neighbors with lowest f = g + h
        #   - g = cost from start
        #   - h = Euclidean distance to goal
        path = a_star_search(start, goal, occupancy_grid)

        # STEP 3: Convert grid path to world coordinates
        world_path = [grid_to_world(cell) for cell in path]

        return world_path, success
```

**Grid Resolution**: 0.2m (balance between accuracy and speed)
- 30m × 60m room → 150 × 300 = 45,000 cells
- Obstacle inflation: 0.6m (robot radius + safety margin)

**Stage 2: Pure Pursuit Path Tracking** (Local controller)

```python
class VectorizedPurePursuit:
    """
    Vectorized Pure Pursuit for GPU-accelerated path tracking.
    """

    def compute_action(robot_pos, robot_heading, goal_pos, waypoints, path_progress):
        # STEP 1: Find lookahead point on path
        # - Point on path ahead of robot (lookahead_distance = 3.0m)
        # - Ensures smooth tracking without cutting corners
        lookahead_point = find_point_at_distance(waypoints, path_progress + lookahead_distance)

        # STEP 2: Compute heading error
        to_target = lookahead_point - robot_pos
        desired_heading = atan2(to_target[1], to_target[0])
        yaw_error = wrap_angle(desired_heading - robot_heading)

        # STEP 3: Pure Pursuit control law
        alignment = cos(yaw_error)
        vx = max_speed * max(alignment, 0.3)  # Slow down when turning
        vyaw = clip(yaw_error * 2.0, -max_yaw_rate, max_yaw_rate)

        return [vx, 0.0, vyaw], new_progress
```

#### Key Parameters

```python
VectorizedPurePursuit(
    max_speed=0.75,              # Conservative speed for safe navigation
    max_yaw_rate=0.75,           # Conservative turning rate
    lookahead_distance=3.0,      # Look ahead distance for path following
    goal_threshold=0.5,          # Distance to consider goal reached
)
```

#### Behavior Characteristics

- **Global optimality**: A* finds shortest safe path
- **Local smoothness**: Pure Pursuit tracks path smoothly
- **Adaptive replanning**: Responds to deviations
- **Collision avoidance**: Inflated obstacles ensure safety
- **Success rate**: ~95% (depends on obstacle density)

---

## Data Collection

### What Gets Collected?

For each timestep during expert rollout, we store:

```python
{
    'observations': [N, 6],  # Student observations
    'actions': [N, 3],       # Expert actions
    'episode_starts': [M]    # Episode boundaries
}
```

### Collection Process

**File**: `src/navigation/imitation/open/data_collector.py` (open terrain) or `src/navigation/imitation/forest/collect_demos_vmap.py` (forest)

```python
class ExpertDataCollector:
    def collect_dataset(num_episodes, rng, save_path):
        all_observations = []
        all_actions = []

        for episode in range(num_episodes):
            state = env.reset()

            while not done:
                # Extract privileged state for expert
                privileged_state = {
                    'robot_pos': state.data.qpos[:2],      # Perfect
                    'robot_vel': state.data.qvel[:2],      # Perfect
                    'robot_heading': extract_yaw(state),   # Perfect
                    'goal_pos': state.info['goal_position'],
                    # Forest only:
                    'obstacle_positions': state.info['obstacles']
                }

                # Expert computes optimal action using privileged info
                expert_action = expert.compute_action(**privileged_state)

                # Student only sees limited observation
                student_obs = state.obs['state']  # 6D vector

                # Store (student observation, expert action) pair
                all_observations.append(student_obs)
                all_actions.append(expert_action)

                # Step environment
                state = env.step(state, expert_action)

        # Save to HDF5
        dataset = {
            'observations': np.array(all_observations),
            'actions': np.array(all_actions),
            'episode_starts': episode_boundaries
        }
        save_to_hdf5(dataset, save_path)
```

### Dataset Statistics

Typical dataset (1000 episodes):
- **Total transitions**: 150,000 - 200,000 steps
- **Observation shape**: [N, 6]
- **Action shape**: [N, 3]
- **Episode boundaries**: [1001] (includes start/end markers)
- **File size**: ~10-15 MB (HDF5 compressed)

---

## Training Process

### Behavioral Cloning

**File**: `src/navigation/imitation/core/bc_trainer.py`

Behavioral cloning is supervised learning on the expert dataset:

```python
class BehavioralCloningTrainer:
    """
    Train student policy to mimic expert via supervised learning.

    Loss: MSE between student predictions and expert actions
    Optimizer: Adam
    """

    def train_step(batch):
        # STEP 1: Forward pass
        observations = batch['observations']  # [B, 6]
        expert_actions = batch['actions']     # [B, 3]

        predicted_actions = student_network(observations)

        # STEP 2: Compute loss
        # MSE: ||predicted - expert||²
        loss = mean((predicted_actions - expert_actions) ** 2)

        # STEP 3: Backpropagation
        grads = compute_gradients(loss)
        params = adam_update(params, grads)

        return loss, params
```

### Training Hyperparameters

```python
BehavioralCloningTrainer(
    learning_rate=1e-3,       # Adam learning rate
    batch_size=256,           # Batch size for gradient updates
    validation_split=0.1,     # 10% data for validation
    num_steps=50000,          # Total training steps
    checkpoint_frequency=1000, # Save every 1000 steps
    # LR scheduling options
    lr_schedule="constant",   # "constant", "cosine", "linear", or "reduce_on_plateau"
    warmup_steps=0,           # Linear warmup from 0 to peak LR
    min_lr_ratio=0.01,        # Minimum LR as fraction of peak LR
    # ReduceLROnPlateau options (when lr_schedule="reduce_on_plateau")
    plateau_factor=0.5,       # Multiply LR by this when reducing
    plateau_patience=5,       # Evaluations without improvement before reducing
    # Early stopping
    patience=20,              # Evaluations without improvement before stopping
    min_improvement=0.001,    # Minimum relative improvement threshold (0.1%)
    early_stopping=True,      # Enable/disable early stopping
)
```

### Learning Rate Scheduling

The trainer supports multiple learning rate schedules:

| Schedule | Description | Parameters |
|----------|-------------|------------|
| `constant` | Fixed LR throughout training | None |
| `cosine` | Cosine annealing with optional warmup | `warmup_steps`, `min_lr_ratio` |
| `linear` | Linear decay with optional warmup | `warmup_steps`, `min_lr_ratio` |
| `reduce_on_plateau` | Adaptive reduction when val loss plateaus | `plateau_factor`, `plateau_patience`, `min_lr_ratio` |

**ReduceLROnPlateau** is particularly useful when you don't know the optimal training duration. It automatically reduces the learning rate when validation loss stops improving:

```bash
# Example: Train with adaptive LR reduction
python src/navigation/imitation/forest/train_forest_student.py \
  data/navigation/demonstrations/forest/expert_10k.hdf5 \
  --lr-schedule reduce_on_plateau \
  --learning-rate 1e-3 \
  --plateau-factor 0.5 \
  --plateau-patience 5
```

### Student Network Architecture

Same as RL policy network:

```python
StudentPolicyNetwork(
    obs_dim=6,               # Input: navigation observation
    action_dim=3,            # Output: [vx, vy, vyaw]
    hidden_layers=[256, 256, 128]  # 3 hidden layers
)
```

**Total parameters**: ~100k

### Training Convergence

Typical loss curve:

```
Step      Train Loss    Val Loss
0         0.2500        0.2534
10000     0.0124        0.0138
20000     0.0056        0.0071
30000     0.0032        0.0048
40000     0.0021        0.0036
50000     0.0015        0.0032  ← Final
```

**Loss reduction**: ~99% from initial to final

---

## Directory Structure

```
imitation/
├── README.md                      # This file
├── __init__.py
├── core/                          # Shared components
│   ├── __init__.py
│   └── bc_trainer.py              # Behavioral cloning trainer
├── open/                          # Obstacle-free environment
│   ├── __init__.py
│   ├── data_collector.py          # Expert data collector
│   ├── collect_demonstrations.py  # CLI: Collect demos
│   ├── train_student.py           # CLI: Train student
│   └── evaluate_student.py        # CLI: Evaluate student
└── forest/                        # Forest environment
    ├── __init__.py
    ├── generate_scenarios_parallel.py  # CLI: Generate A* scenarios (CPU parallel)
    ├── collect_demos_vmap.py      # CLI: Collect demos from scenarios (GPU vmap)
    ├── train_forest_student.py    # CLI: Train forest student (velocity prediction)
    ├── train_trajectory_student.py # CLI: Train trajectory student
    ├── eval_forest_student.py     # CLI: Evaluate forest student
    ├── configs/                   # YAML training configs
    │   ├── velocity_training_config.yaml    # Velocity prediction config
    │   └── trajectory_training_config.yaml  # Trajectory prediction config
    ├── generalization/            # Generalization testing
    │   ├── eval_generalization.py # Test across obstacle configs
    │   └── configs/               # Test configuration files
    ├── post_processing/           # Dataset analysis tools
    │   ├── analyze_dataset.py     # Analyze true success rates
    │   └── filter_successful_episodes.py  # Extract only successful episodes
    └── parallel_data_generation_test/  # Vmap performance tests
        ├── README.md              # Performance benchmarks & test results
        ├── test_vmap_integration.py    # Integration tests
        └── test_extreme_batch.py       # Extreme batch size benchmarks
```

---

## Usage Examples

### Obstacle-Free Navigation (Open)

```bash
# 1. Collect expert demonstrations (1000 episodes, ~10 minutes)
python src/navigation/main.py collect-demos collect \
  --num-episodes 1000 \
  --output data/navigation/demonstrations/open/expert_1k.hdf5

# 2. View dataset info
python src/navigation/main.py collect-demos info \
  data/navigation/demonstrations/open/expert_1k.hdf5

# 3. Train student policy (~5 minutes)
python src/navigation/main.py train-student train \
  data/navigation/demonstrations/open/expert_1k.hdf5 \
  --num-steps 50000 \
  --batch-size 256

# 4. Evaluate student policy
python src/navigation/main.py eval-student evaluate \
  data/navigation/imitation/training/open/bc_training_TIMESTAMP/checkpoints/best \
  --num-episodes 100

# 5. Compare student vs expert
python src/navigation/main.py eval-student compare \
  data/navigation/imitation/training/open/bc_training_TIMESTAMP/checkpoints/best \
  --num-episodes 100
```

### Forest Navigation (Obstacles)

#### Two-Step A* Parallel Collection (RECOMMENDED)

This workflow uses a **two-step process** with A* path planning and Pure Pursuit execution to achieve high-quality demonstrations:

**Step 1: Generate Scenarios with CPU Multi-processing (A* Planner)**

First, generate valid scenario configurations using parallel A* path planning on CPU:

```bash
# Generate 10k scenarios with A* planner (CPU multi-processing)
python src/navigation/imitation/forest/generate_scenarios_parallel.py \
  --num-scenarios 10000 \
  --output data/navigation/scenarios/forest_10k_scenarios.pkl \
  --num-workers 16
# Expected: ~5-10 minutes on 16 CPU cores
# Creates a pickle file with valid (spawn, goal, obstacles) configurations
```

**What this does:**
- Runs A* path planner in parallel across CPU cores
- Generates valid navigation scenarios where a collision-free path exists
- Saves scenario configurations: spawn positions, goals, and obstacle layouts
- Filters out infeasible scenarios (no valid path)
- Output: Pickle file containing scenario metadata for parallel GPU execution

**Step 2: Collect Demonstrations with Vectorized Pure Pursuit (GPU)**

Use the pre-generated scenarios with vectorized Pure Pursuit expert on GPU:

```bash
# Recommended collection (10k episodes, 2000 max_steps, ~2 min) ⭐
JAX_SKIP_CUDA_CONSTRAINTS_CHECK=1 python src/navigation/imitation/forest/collect_demos_vmap.py \
  data/navigation/scenarios/forest_10k_scenarios.pkl \
  --num-episodes 10000 \
  --max-steps 2000 \
  --output data/navigation/demonstrations/forest/expert_10k_astar_vmap.hdf5 \
  --locomotion-checkpoint example_data/locomotion/Go1JoystickFlatTerrain_20251013_204628/training/checkpoints/000100270080
# Expected: ~75% success rate, 557 MB file, highest data quality
```

**What this does:**
- Loads pre-generated scenarios from pickle file
- Runs Pure Pursuit controller with JAX vmap for GPU parallelization
- Executes thousands of episodes in parallel on GPU
- Collects (observation, action) pairs for behavioral cloning
- Output: HDF5 dataset ready for training

**Why this two-step approach?**
- **A* on CPU**: Path planning is CPU-bound and benefits from multi-core parallelization
- **Pure Pursuit on GPU**: Trajectory execution is compute-intensive and benefits from JAX vmap
- **Higher success rate**: Pre-validated scenarios ensure collision-free paths exist
- **Better data quality**: More efficient trajectories with smoother actions
- **Maximum efficiency**: Leverages both CPU and GPU optimally for their respective tasks
- **Reusability**: Same scenarios can be reused for different collection experiments

**Step 3: Train Student Policy**

Train the student policy using the collected demonstrations:

```bash
# Train with A* demonstrations
python src/navigation/imitation/forest/train_forest_student.py \
  data/navigation/demonstrations/forest/expert_10k_astar_vmap.hdf5 \
  --num-steps 100000

# Or use config file
python src/navigation/imitation/forest/train_forest_student.py \
  data/navigation/demonstrations/forest/expert_10k_astar_vmap.hdf5 \
  --config src/navigation/imitation/forest/configs/velocity_training_config.yaml

# Resume from checkpoint if needed
python src/navigation/imitation/forest/train_forest_student.py \
  data/navigation/demonstrations/forest/expert_10k_astar_vmap.hdf5 \
  --resume-from data/navigation/imitation/training/forest/bc_training_TIMESTAMP/checkpoints/step_50000
```

**Step 4: Evaluate Student Performance**

```bash
# Evaluate trained student
python src/navigation/imitation/forest/eval_forest_student.py \
  data/navigation/imitation/training/forest/bc_training_TIMESTAMP/checkpoints/best \
  --num-episodes 100
```

#### Sequential Collection (Legacy - Slow)

```bash
# Legacy sequential collection (6.7 hours for 3000 episodes)
# Only use if vmap version fails or for debugging
python src/navigation/main.py collect-demos collect \
  --env Go1NavigationForestEnv \
  --num-episodes 3000 \
  --output data/navigation/demonstrations/forest/expert_3k.hdf5
```

**Performance Comparison:**

| Method | Time (3000 episodes) | Speedup | GPU Usage | Recommended |
|--------|---------------------|---------|-----------|-------------|
| **Vmap Parallel** | **~19 minutes** | **20.7×** | 18.5GB / 24.5GB | ✅ **Yes** |
| Sequential | ~6.7 hours | 1× (baseline) | Minimal | ❌ No (legacy only) |

**Why vmap is faster:**
- **GPU parallelization**: Processes 3000 episodes in parallel on GPU
- **JAX JIT compilation**: Compiled expert policy runs at native GPU speed
- **Single-batch efficiency**: Optimal batch_size=3000 amortizes compilation overhead
- **No Python loops**: Pure JAX code eliminates interpreter overhead

### Available Datasets & Comparison

Datasets are generated using the two-step A* workflow:

| Dataset | Method | Episodes | Max Steps | Collection Time | True Success Rate | Data Quality | File Size |
|---------|--------|----------|-----------|----------------|-------------------|--------------|-----------|
| `expert_3k.hdf5` (legacy) | Sequential | 2,965 | 10,000 | ~6.7 hours | **13.2%** | 12.3% success / 87.7% failure | 2.2 GB |
| `expert_10k_astar_vmap.hdf5` ⭐ | A* + vmap | 10,000 | 2,000 | ~10 min | **~75%** | High quality | 557 MB |
| `expert_10k_astar_vmap_success_only.hdf5` 🏆 | A* (filtered) | ~7,500 | 2,000 | ~10 min + filter | **100%** 🎯 | 100% success | ~300 MB |

**Key Insights:**
1. **Longer max_steps → Higher success rate**: 2,000 steps gives expert more time to reach goal
2. **A* quality > Legacy quality**: Pre-planned paths ensure collision-free routes exist
3. **Two-step efficiency**: CPU planning + GPU execution maximizes hardware utilization
4. **Filtering benefit**: Removes collision/timeout episodes, creating pure expert demonstrations

**Collecting the recommended dataset:**

```bash
# Step 1: Generate scenarios with A* (CPU, ~5-10 min)
python src/navigation/imitation/forest/generate_scenarios_parallel.py \
  --num-scenarios 10000 \
  --output data/navigation/scenarios/forest_10k_scenarios.pkl \
  --num-workers 16

# Step 2: Collect demonstrations (GPU, ~2-3 min)
JAX_SKIP_CUDA_CONSTRAINTS_CHECK=1 python src/navigation/imitation/forest/collect_demos_vmap.py \
  data/navigation/scenarios/forest_10k_scenarios.pkl \
  --num-episodes 10000 \
  --max-steps 2000 \
  --output data/navigation/demonstrations/forest/expert_10k_astar_vmap.hdf5
```

**Important Note:**
- The "success rate" reported during collection can be misleading (may include collisions as "success")
- Use the post-processing tools (see section below) to analyze TRUE success rates and filter datasets

### Post-Processing Dataset Tools

After collecting demonstration data, you can analyze and filter datasets using post-processing tools:

#### 1. Analyze Dataset Quality (`analyze_dataset.py`)

This tool analyzes the TRUE success rate of a dataset by checking if episodes actually reached the goal (distance < 0.5m), rather than trusting the reported metrics which can be misleading.

**Usage:**

```bash
# Analyze any dataset
python src/navigation/imitation/forest/post_processing/analyze_dataset.py \
  data/navigation/demonstrations/forest/expert_10k_2ksteps_vmap.hdf5

# Output shows:
# - True success rate (goal reached)
# - Collision rate (early termination)
# - Timeout rate (reached max_steps)
# - Episode length statistics
# - Data composition (success vs failure steps)
```

**Example Output:**

```
======================================================================
Dataset Analysis
======================================================================
Loading: expert_10k_2ksteps_vmap.hdf5

Total episodes: 10000
Total steps: 5,810,663
Average steps per episode: 581.1

Episode Outcomes:
----------------------------------------------------------------------
  Goal reached:   6985 ( 69.8%)
  Collision:       942 (  9.4%)
  Timeout:        2073 ( 20.7%)
----------------------------------------------------------------------
  Total:         10000 (100.0%)

Episode Length Statistics:
----------------------------------------------------------------------
  Mean:   581.1 steps
  Median: 395.0 steps
  Min:    2 steps
  Max:    2000 steps
  Std:    487.2 steps

Data Composition:
----------------------------------------------------------------------
  Steps from successful episodes: 4,068,263 ( 70.0%)
  Steps from failed episodes:     1,742,400 ( 30.0%)
======================================================================
```

**Why use this tool:**
- Collection reports can be misleading (may count early terminations as "success")
- Helps you understand true dataset quality before training
- Compare different collection parameters (max_steps, expert algorithms)
- Validate that your expert is performing as expected

#### 2. Filter Successful Episodes (`filter_successful_episodes.py`)

This tool creates a new dataset containing ONLY successful episodes, removing all collision and timeout cases. This gives you pure expert demonstrations with 100% success rate.

**Usage:**

```bash
# Basic usage (auto-generates output filename with _success_only suffix)
python src/navigation/imitation/forest/post_processing/filter_successful_episodes.py \
  data/navigation/demonstrations/forest/expert_10k_2ksteps_vmap.hdf5

# Output: expert_10k_2ksteps_vmap_success_only.hdf5

# Custom output path
python src/navigation/imitation/forest/post_processing/filter_successful_episodes.py \
  data/navigation/demonstrations/forest/expert_10k_2ksteps_vmap.hdf5 \
  --output data/navigation/demonstrations/forest/my_filtered_dataset.hdf5

# Custom success threshold (default: 0.5m)
python src/navigation/imitation/forest/post_processing/filter_successful_episodes.py \
  data/navigation/demonstrations/forest/expert_10k_2ksteps_vmap.hdf5 \
  --threshold 0.3  # Stricter: goal reached if within 0.3m
```

**Example Output:**

```
======================================================================
Filter Successful Episodes
======================================================================
Input dataset: expert_10k_2ksteps_vmap.hdf5
Goal threshold: 0.5m

Original dataset:
  Episodes: 10000
  Total steps: 5,810,663

Filtering Results:
----------------------------------------------------------------------
  Successful episodes:  6985 ( 69.8%)
  Collision episodes:    942 (  9.4%)
  Timeout episodes:     2073 ( 20.7%)
----------------------------------------------------------------------
  Total:               10000 (100.0%)

Filtered Dataset:
----------------------------------------------------------------------
  Episodes: 6985
  Total steps: 3,334,225
  Average steps per episode: 477.3
  Median steps per episode: 276.0
  Min steps: 2
  Max steps: 2000

Saving filtered dataset to: expert_10k_2ksteps_vmap_success_only.hdf5
✓ Filtered dataset saved!
======================================================================
```

**When to use filtered vs unfiltered datasets:**

| Dataset Type | Use Case | Pros | Cons |
|--------------|----------|------|------|
| **Unfiltered** (mixed success/failure) | Robust imitation learning | - Learns from mistakes<br>- More diverse scenarios<br>- Better generalization | - Contains suboptimal demonstrations<br>- May learn failure patterns |
| **Filtered** (100% success) | Pure behavioral cloning | - Only optimal demonstrations<br>- Cleaner learning signal<br>- Smaller file size | - Less diversity<br>- May overfit to successful cases<br>- Missing edge cases |

**Recommended workflow:**

```bash
# 1. Generate scenarios and collect dataset (two-step A* workflow)
python src/navigation/imitation/forest/generate_scenarios_parallel.py \
  --num-scenarios 10000 --output data/navigation/scenarios/forest_10k.pkl

JAX_SKIP_CUDA_CONSTRAINTS_CHECK=1 python src/navigation/imitation/forest/collect_demos_vmap.py \
  data/navigation/scenarios/forest_10k.pkl \
  --output data/navigation/demonstrations/forest/expert_10k_astar.hdf5

# 2. Analyze dataset quality
python src/navigation/imitation/forest/post_processing/analyze_dataset.py \
  data/navigation/demonstrations/forest/expert_10k_astar.hdf5

# 3. Create filtered version for comparison
python src/navigation/imitation/forest/post_processing/filter_successful_episodes.py \
  data/navigation/demonstrations/forest/expert_10k_astar.hdf5

# 4. Train student with BOTH datasets and compare results
# Train with unfiltered (mixed)
python src/navigation/imitation/forest/train_forest_student.py \
  data/navigation/demonstrations/forest/expert_10k_astar.hdf5 \
  --num-steps 100000

# Train with filtered (pure)
python src/navigation/imitation/forest/train_forest_student.py \
  data/navigation/demonstrations/forest/expert_10k_astar_success_only.hdf5 \
  --num-steps 100000

# 5. Evaluate and compare performance
```

#### 3. Visualize Episode Trajectories (`visualize_episode.py`)

This tool creates visual representations of expert demonstrations, showing the robot trajectory and obstacles detected by LIDAR. This helps you understand what the expert saw and how it navigated through the environment.

**Usage:**

```bash
# Basic usage - visualize a specific episode
python src/navigation/imitation/forest/post_processing/visualize_episode.py \
  data/navigation/demonstrations/forest/expert_10k_astar.hdf5 \
  50

# Visualize with custom LIDAR sampling (every N steps)
python src/navigation/imitation/forest/post_processing/visualize_episode.py \
  data/navigation/demonstrations/forest/expert_10k_astar.hdf5 \
  50 \
  2  # Sample LIDAR every 2 steps (default: 5)

# Generate multiple episodes
for ep in 0 10 50 100 150 200; do
  python src/navigation/imitation/forest/post_processing/visualize_episode.py \
    data/navigation/demonstrations/forest/expert_10k_astar.hdf5 $ep 2
done
```

**Output:**
- Saved to: `src/navigation/imitation/forest/post_processing/image_generation/{dataset_name}/episode_{N}_trajectory.png`

**Visualization Shows:**
- **🟤 Brown circles**: Obstacles detected by LIDAR (64 beams, 10m range)
- **🔵 Blue line**: Robot trajectory from spawn to goal
- **🟢 Green circle**: Spawn position (start of episode)
- **🔴 Red star**: Goal position
- **🟢 Green triangle**: End position (SUCCESS) / 🔴 Red circle (FAILED)
- **⬛ Black box**: Room boundary (30m × 60m, centered at origin)

**Example Output:**

```
======================================================================
Visualizing Episode 50
Dataset: expert_10k_astar
Output directory: .../image_generation/expert_10k_astar
======================================================================

Episode Info:
  Spawn position: [13.32 25.19]
  Goal position: [10.44 19.83]
  Initial distance: 6.083m
  End position: [10.64 20.28]
  Final distance to goal: 0.495m
  Success: True

Extracting obstacle detections from LIDAR...
  Sampling every 2 steps from 383 total steps
  Total detections: 436
  Obstacle range: X=[3.3, 13.9], Y=[11.2, 28.2]

✓ Saved to: .../episode_50_trajectory.png
```

**Parameters:**
- `dataset_path`: Path to HDF5 dataset file
- `episode_number`: Which episode to visualize (0 to num_episodes-1)
- `sample_every` (optional): Sample LIDAR every N steps for obstacle detection (default: 5)
  - Lower values = denser obstacle visualization (slower)
  - Higher values = sparser obstacle visualization (faster)

**Key Features:**
1. **Full room view**: Always shows entire 30m × 60m environment (no zoom)
2. **LIDAR-based obstacles**: Reconstructs obstacle positions from LIDAR readings
   - LIDAR formula: `distance = (1.0 - normalized_reading) * 10.0m`
   - Only shows obstacles within 10m LIDAR range
   - 64 beams provide 360° coverage
3. **Episode outcome**: Color-coded title (green = success, red = failed)
4. **Organized output**: Images saved by dataset name for easy comparison

**Use Cases:**
- **Understand expert behavior**: See how the expert navigated around obstacles
- **Validate data quality**: Check if trajectories look reasonable
- **Debug collection issues**: Identify episodes with unexpected behavior
- **Compare datasets**: Visualize episodes from different collection methods
- **Paper figures**: Generate publication-quality trajectory visualizations

**Limitations:**
- Shows only what LIDAR detected (10m range), not all obstacles in environment
- LIDAR has gaps between beams (5.62° spacing) - may miss small obstacles
- Sparse detections are expected when robot navigates through open areas
- Episode-specific obstacle layout not saved in dataset (randomized per episode)

**Example Workflow:**

```bash
# 1. Collect dataset (two-step A* workflow)
python src/navigation/imitation/forest/generate_scenarios_parallel.py \
  --num-scenarios 10000 --output data/navigation/scenarios/forest_10k.pkl

JAX_SKIP_CUDA_CONSTRAINTS_CHECK=1 python src/navigation/imitation/forest/collect_demos_vmap.py \
  data/navigation/scenarios/forest_10k.pkl \
  --output data/navigation/demonstrations/forest/expert_10k_astar.hdf5

# 2. Analyze dataset quality
python src/navigation/imitation/forest/post_processing/analyze_dataset.py \
  data/navigation/demonstrations/forest/expert_10k_astar.hdf5

# 3. Visualize interesting episodes
# Success case with obstacles
python src/navigation/imitation/forest/post_processing/visualize_episode.py \
  data/navigation/demonstrations/forest/expert_10k_astar.hdf5 50 2

# Failure case (collision or timeout)
python src/navigation/imitation/forest/post_processing/visualize_episode.py \
  data/navigation/demonstrations/forest/expert_10k_astar.hdf5 150 2

# Long-distance navigation
python src/navigation/imitation/forest/post_processing/visualize_episode.py \
  data/navigation/demonstrations/forest/expert_10k_astar.hdf5 200 1
```

### Generalization Testing

After training a student policy, you can evaluate its robustness across different environment configurations using the generalization testing framework.

#### Overview

The generalization testing framework systematically evaluates policy performance across multiple dimensions:

- **Obstacle Density**: From sparse (0.01 trees/m²) to extreme (0.15 trees/m²)
- **Obstacle Size**: From small (0.15m) to very large (0.6m radius)
- **Obstacle Shape**: Circles, rectangles, ellipses, and mixed
- **Room Size**: From small (20×40m) to very large (50×100m)
- **Combined Stress Tests**: Extreme scenarios with multiple challenging factors

#### Quick Start

```bash
# Basic generalization test (density sweep)
python src/navigation/imitation/forest/generalization/eval_generalization.py \
  data/navigation/imitation/training/forest/bc_training_TIMESTAMP/checkpoints/best \
  example_data/locomotion/Go1JoystickFlatTerrain_20251013_204628/training/checkpoints/000100270080 \
  --test-suite density_sweep \
  --num-episodes 100 \
  --output results/generalization/density_sweep/

# Obstacle size generalization
python src/navigation/imitation/forest/generalization/eval_generalization.py \
  <student_checkpoint> <locomotion_checkpoint> \
  --test-suite size_sweep \
  --num-episodes 100 \
  --output results/generalization/size_sweep/

# Room size generalization
python src/navigation/imitation/forest/generalization/eval_generalization.py \
  <student_checkpoint> <locomotion_checkpoint> \
  --test-suite room_size_sweep \
  --num-episodes 100 \
  --output results/generalization/room_size_sweep/

# Combined stress tests
python src/navigation/imitation/forest/generalization/eval_generalization.py \
  <student_checkpoint> <locomotion_checkpoint> \
  --test-suite stress_test \
  --num-episodes 100 \
  --output results/generalization/stress_test/
```

#### Available Test Suites

Test configurations are in `src/navigation/imitation/forest/generalization/configs/`:

| Test Suite | Configurations | What It Tests |
|------------|---------------|---------------|
| `density_sweep` | 6 densities (0.01-0.15 trees/m²) | Robustness to obstacle quantity |
| `size_sweep` | 5 radii (0.15-0.6m) | Robustness to obstacle size |
| `shape_variants` | 6 shapes (circle, rect, ellipse, mixed) | Robustness to obstacle geometry |
| `room_size_sweep` | 4 room sizes (20×40m to 50×100m) | Robustness to spatial scale |
| `stress_test` | 6 extreme scenarios | Combined challenging factors |

#### Key Findings

Comprehensive testing across all dimensions revealed the following robustness hierarchy:

**Generalization Robustness Ranking:**

| Factor | Performance Range | Robustness | Deployment Impact |
|--------|------------------|------------|-------------------|
| **Obstacle Shape** | 9 points (66-75%) | **Excellent** ✅ | Negligible - any shape works |
| **Obstacle Size** | 10 points (68-78%) | **Excellent** ✅ | Minor - 0.15-0.6m all work |
| **Room Size** | 35 points (47-82%) | **Moderate** ⚠️ | Important - best at 20-30m |
| **Obstacle Density** | 74 points (20-94%) | **Poor** ❌ | **CRITICAL** - primary bottleneck |

**Key Insights:**

1. **Density is THE critical bottleneck**
   - Explains >70% of performance variation
   - Safe range: 0.01-0.04 trees/m² (68-94% success)
   - Unsafe: 0.10+ trees/m² (<42% success)

2. **Obstacle properties (size/shape) are highly robust**
   - Policy learns distance-based navigation, not object-specific avoidance
   - Even 0.6m obstacles (2× training) perform well: 69% success
   - Shape is nearly irrelevant: 66-75% across all geometries

3. **Spatial scale matters moderately**
   - Small rooms (20×40m): 82% success (best)
   - Large rooms (50×100m): 47% success (cumulative error problem)

4. **Combined stress tests validate density dominance**
   - Best scenario: Sparse + Huge obstacles (85% success)
   - Worst scenario: Extreme density + mixed shapes (33% success)
   - Low density + large obstacles > high density + small obstacles

#### Deployment Safety Thresholds

Based on comprehensive generalization testing:

**Primary Check: Obstacle Density**
- ✅ **Safe**: 0.01-0.04 trees/m² → 68-94% success rate
- ⚠️ **Marginal**: 0.04-0.06 trees/m² → 60-72% success rate
- ❌ **Unsafe**: 0.06-0.10 trees/m² → 41-61% success rate
- ❌ **Critical**: 0.10+ trees/m² → <42% success rate (DO NOT DEPLOY)

**Secondary Check: Room Size**
- ✅ **Safe**: 20-30m dimensions
- ⚠️ **Marginal**: 40m dimensions
- ❌ **Unsafe**: 50m+ dimensions

**Obstacle properties (size/shape)**: Low priority - most configurations work well

#### Output Format

Results are saved to JSON with comprehensive metrics:

```json
{
  "test_suite_name": "density_sweep",
  "configurations": [
    {
      "name": "Very Sparse (0.01 trees/m²)",
      "config_overrides": {"obstacle_config": {"intensity": 0.01}},
      "success_rate": 0.94,
      "collision_rate": 0.02,
      "avg_episode_length": 245.3,
      "path_efficiency": 1.12,
      "episodes": [...] // Individual episode details
    },
    ...
  ],
  "summary": {
    "total_episodes": 600,
    "overall_success_rate": 0.72
  }
}
```

Plots are automatically generated showing:
- Success rate vs test dimension
- Collision rate vs test dimension
- Performance degradation from baseline
- Success vs collision trade-off

#### Detailed Documentation

For complete documentation including:
- Phase-by-phase implementation details
- Detailed results analysis for all test dimensions
- Statistical analysis and confidence intervals
- Future enhancement recommendations

See: `src/navigation/imitation/forest/generalization/GENERALIZATION_PROGRESS.md`

### Running Forest Demos

The `demo-forest` command visualizes the trained student policy navigating through obstacles:

```bash
# Run default scenario (moderate difficulty)
python src/navigation/main.py demo-forest

# Output:
#   - Trajectory visualization: data/navigation/imitation/demos/forest/{scenario}/trajectory.png
#   - Episode metrics: data/navigation/imitation/demos/forest/{scenario}/data.json

# Available scenarios (see configs/demo_forest_config.py):
#   - SCENARIO_CONFIG (default): Medium distance, moderate obstacles
#   - EASY_SCENARIO: Short distance, sparse obstacles
#   - MEDIUM_SCENARIO: Diagonal path, moderate obstacles
#   - HARD_SCENARIO: Long distance, dense forest
#   - RANDOM_SCENARIO: Randomized spawn/goal positions
#   - CUSTOM_OBSTACLES_SCENARIO: Fixed obstacle layout
```

**What the demo shows:**
- Robot trajectory (blue line) from spawn to goal
- Obstacles (gray circles) - ~72 trees in 30m×60m room
- Success/failure indication
- Performance metrics (steps, distance traveled, collisions)
```

---

## Performance Comparison

### Open Terrain (Obstacle-Free)

| Metric | RL (PPO) | Expert (Pure Pursuit) | Student (BC) |
|--------|----------|----------------------|--------------|
| Success Rate | 99.4% | **100%** | **100%** |
| Avg Steps to Goal | 162 | 158 | 161 |
| Training Time | 6 hours | N/A | **5 minutes** |
| Sample Efficiency | 300M steps | N/A | **1000 episodes** |
| Command Smoothness (std) | 0.204 | **0.0038** | **0.0042** |

**Key Insight**: Student matches expert performance with 53x smoother commands than RL.

### Forest Terrain (With Obstacles)

| Obstacle Density | Expert Success | Student Success | Collision Rate |
|-----------------|----------------|-----------------|----------------|
| 0.01 trees/m² (sparse) | 99% | 97% | 2% |
| 0.04 trees/m² (medium) | 96% | 92% | 6% |
| 0.10 trees/m² (dense) | 87% | 81% | 14% |
| 0.15 trees/m² (very dense) | 72% | 64% | 28% |

**Key Insight**: Student generalizes to unseen obstacle configurations but degrades at extreme densities.

---

## When to Use PIL vs RL

### Use PIL When:
- ✅ Perfect localization available (simulation, motion capture, SLAM)
- ✅ Expert policy can be designed (e.g., Pure Pursuit, A*)
- ✅ Sample efficiency is critical
- ✅ Smooth, predictable behavior required
- ✅ Quick prototyping and iteration needed

### Use RL When:
- ✅ No expert policy available
- ✅ Need to discover novel behaviors
- ✅ Privileged information unavailable
- ✅ Environment dynamics are unknown
- ✅ Partial observability requires memory

---

## References

### Papers
- **Privileged Information**: Ross et al. (2011) - "A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning"
- **Pure Pursuit**: Coulter (1992) - "Implementation of the Pure Pursuit Path Tracking Algorithm"
- **A* Planning**: Hart et al. (1968) - "A Formal Basis for the Heuristic Determination of Minimum Cost Paths"

### Related Documentation
- `src/navigation/README.md` - Main navigation system documentation
- `src/navigation/planning/` - Expert controller implementations
- `docs/hyperparameter_search.md` - RL hyperparameter optimization

---

## Troubleshooting

### Common Issues

**1. Import warnings**
```
Failed to import warp
```
These are harmless and can be ignored.

**2. JAX CUDA constraints**
```bash
# Use this prefix for GPU-intensive operations
JAX_SKIP_CUDA_CONSTRAINTS_CHECK=1 python src/navigation/main.py collect-demos collect
```

**3. First episode takes long**
First episode requires JIT compilation (2-5 minutes). Subsequent episodes are fast (~1-2 seconds).

**4. Student performance worse than expert**
- Increase training steps (try 100k instead of 50k)
- Collect more demonstrations (try 3000 instead of 1000)
- Check validation loss convergence
- Ensure using same environment config for collection and evaluation

**5. Forest expert fails frequently**
- Reduce obstacle density
- Increase obstacle inflation radius
- Check A* path planning success rate
- Verify obstacle positions are passed correctly

---

**Last Updated**: 2025-10-25
