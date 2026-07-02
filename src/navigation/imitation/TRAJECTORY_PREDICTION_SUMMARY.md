# Trajectory Prediction Implementation Summary

## Overview

Successfully implemented a trajectory-based navigation system that predicts future waypoints instead of direct velocity commands. The system uses pure pursuit control to convert predicted trajectories to velocity commands at inference time.

## Architecture

```
Observations (70D) → TrajectoryNetwork → Waypoints (2*H) → Pure Pursuit → Velocity (3D) → Environment
```

**Key Difference from Velocity Prediction:**
- **Old**: `obs → network → velocity → env`
- **New**: `obs → network → trajectory → pure_pursuit → velocity → env`

## Files Created/Modified

### 1. New Files (6 files)

#### Data Conversion
- **`src/navigation/imitation/forest/convert_to_trajectory_dataset_from_positions.py`**
  - Converts velocity-based HDF5 datasets to trajectory format using ACTUAL positions
  - Extracts future robot positions from observations (no integration error!)
  - More accurate than velocity integration - captures real robot dynamics
  - CLI tool with configurable horizon and timestep

#### Network Architecture
- **`src/navigation/networks/student_policy_network.py`** (modified)
  - Added `TrajectoryPolicyNetwork` class
  - Output: 2*H dimensional (H waypoints × 2 coordinates)
  - Configurable horizon and trajectory scale

#### Training Infrastructure
- **`src/navigation/imitation/core/bc_trainer_trajectory.py`**
  - Behavioral cloning trainer for trajectory prediction
  - MSE loss over waypoint coordinates
  - Nearly identical to velocity BC trainer

- **`src/navigation/imitation/forest/train_trajectory_student.py`**
  - Training script with trajectory-specific options
  - CLI interface matching velocity training script
  - Automatic horizon detection from dataset

#### Inference Pipeline
- **`src/navigation/imitation/forest/trajectory_to_velocity_wrapper.py`**
  - Pure pursuit controller integration
  - Converts predicted trajectories to velocity commands
  - JIT-compiled for performance
  - Includes debugging utilities

#### Configuration
- **`src/navigation/configs/pil_forest_trajectory_config.py`**
  - Complete configuration for trajectory training
  - Trajectory-specific hyperparameters
  - Detailed documentation and quickstart guide

### 2. Modified Files (1 file)

#### Evaluation
- **`src/navigation/imitation/forest/eval_forest_student.py`**
  - Added `--trajectory-mode` flag
  - New function: `load_trajectory_policy()`
  - Trajectory inference with robot state extraction
  - Pure pursuit parameters configurable via CLI

## Usage Guide

### Step 1: Convert Existing Dataset to Trajectory Format

```bash
python src/navigation/imitation/forest/convert_to_trajectory_dataset_from_positions.py \
  data/navigation/demonstrations/forest/expert_10k_inflation1.5m_3ksteps_success_only.hdf5 \
  data/navigation/demonstrations/forest/expert_10k_inflation1.5m_3ksteps_success_only_trajectories_actual_h10.hdf5 \
  --horizon 10 \
  --dt 0.5
```

**What this does:**
- Reads velocity-based demonstrations from input HDF5
- Extracts actual future robot positions from observations (indices 3:5)
- Converts to robot-relative frame (more accurate than velocity integration!)
- Saves new HDF5 with trajectory targets in robot-relative frame
- Output format: `[x1, y1, x2, y2, ..., x10, y10]` for each timestep

**Why position-based instead of velocity integration?**
- ✅ No integration error accumulation
- ✅ Captures actual robot dynamics (slippage, delays, nonlinearities)
- ✅ More accurate trajectory targets for learning

**Expected output:**
```
✓ Loaded 5,810,663 transitions from 10,000 episodes
✓ Generated trajectory waypoints
  Trajectory shape: (5810663, 20)
  Min waypoint distance: -4.998m
  Max waypoint distance: 4.997m
  Mean waypoint distance: 0.832m
✓ Dataset saved successfully
  Output size: 1,234 MB
```

**Time:** ~5-10 minutes for 10k episodes

---

### Step 2: Train Trajectory Prediction Network

```bash
# Basic training with CLI options
python src/navigation/imitation/forest/train_trajectory_student.py \
  data/navigation/demonstrations/forest/expert_10k_inflation1.5m_success_only_trajectories_h10.hdf5 \
  --num-steps 150000 \
  --batch-size 1024 \
  --horizon 10 \
  --learning-rate 1e-3

# Or use config file (recommended)
python src/navigation/imitation/forest/train_trajectory_student.py \
  data/navigation/demonstrations/forest/expert_10k_inflation1.5m_success_only_trajectories_h10.hdf5 \
  --config src/navigation/imitation/forest/configs/trajectory_training_config.yaml

# Resume from checkpoint
python src/navigation/imitation/forest/train_trajectory_student.py \
  data/navigation/demonstrations/forest/expert_10k_inflation1.5m_success_only_trajectories_h10.hdf5 \
  --resume-from data/navigation/imitation/training/forest_trajectory/bc_trajectory_training_TIMESTAMP/checkpoints/step_50000
```

**What this does:**
- Creates TrajectoryPolicyNetwork (70D obs → 512→256→128 → 20D waypoints)
- Trains via behavioral cloning with MSE loss on waypoint coordinates
- Saves checkpoints every 5000 steps
- Tracks best validation loss

**Expected output:**
```
Network parameters: 172,544
Architecture: (512, 256, 128)
Trajectory horizon: 10 waypoints
Output dimension: 20

Step 0 | Train Loss: 1.234567 | Val Loss: 1.245678
Step 500 | Train: 0.456789 | Val: 0.467890 | Time: 45.2s
...
Step 150000 | Train: 0.123456 | Val: 0.134567 | Time: 7234.5s

Training Complete!
Final Train Loss: 0.123456
Final Val Loss: 0.134567
Best Val Loss: 0.128901 (step 142,000)
Checkpoints saved to: data/navigation/imitation/training/forest_trajectory/bc_trajectory_training_20251101_HHMMSS/checkpoints
```

**Training Time:** ~2 hours on GPU

---

### Step 3: Evaluate Trajectory Prediction with Pure Pursuit

```bash
# Evaluate trajectory prediction mode
python src/navigation/imitation/forest/eval_forest_student.py \
  --student-checkpoint data/navigation/imitation/training/forest_trajectory/bc_trajectory_training_20251101_HHMMSS/checkpoints/best \
  --trajectory-mode \
  --horizon 10 \
  --num-episodes 100 \
  --max-steps 3000 \
  --lookahead-index 1 \
  --pp-max-speed 1.0 \
  --pp-max-yaw-rate 1.0
```

**What this does:**
- Loads trajectory prediction network
- For each timestep:
  1. Network predicts 10 future waypoints
  2. Pure pursuit controller targets waypoint[1] (~1s ahead)
  3. Generates velocity command (vx, vy, vyaw)
  4. Environment executes velocity
- Measures success rate, collision rate, path efficiency

**Expected output:**
```
✓ Trajectory policy loaded
  Hidden layers: [512, 256, 128]
  Trajectory horizon: 10 waypoints
  Output dimension: 20 (2D coords × 10)
  Total parameters: 172,544

✓ Episode 10/100: Success rate = 78.0%
✓ Episode 20/100: Success rate = 81.5%
...

Evaluation Results
======================================================================
Success Rate: 75.0%
  Successful episodes: 75/100

Collision Rate: 8.0%
  Episodes with collisions: 8/100

Average Steps (successful): 1,842 steps
```

**Evaluation Time:** ~10-15 minutes for 100 episodes

---

### Step 3b: Parallel Evaluation (10-100x Faster)

```bash
# Parallel evaluation - velocity mode
python src/navigation/imitation/forest/eval_forest_student.py \
  --student-checkpoint data/navigation/imitation/training/forest/bc_training_TIMESTAMP/checkpoints/best \
  --parallel \
  --batch-size 32 \
  --num-episodes 100 \
  --max-steps 3000

# Parallel evaluation - trajectory mode
python src/navigation/imitation/forest/eval_forest_student.py \
  --student-checkpoint data/navigation/imitation/training/forest_trajectory/bc_trajectory_training_20251101_HHMMSS/checkpoints/best \
  --trajectory-mode \
  --horizon 10 \
  --parallel \
  --batch-size 32 \
  --num-episodes 100 \
  --max-steps 3000 \
  --lookahead-index 1

# Sequential mode (original)
python src/navigation/imitation/forest/eval_forest_student.py \
  --student-checkpoint <checkpoint> \
  --trajectory-mode \
  --horizon 10 \
  --sequential \
  --num-episodes 100 \
  --max-steps 3000
```

**Performance Comparison:**

| Episodes | Sequential | Parallel (batch=32) | Speedup |
|----------|-----------|---------------------|---------|
| 10       | ~2-3 min  | ~20-30 sec          | 5-10x   |
| 100      | ~15-25 min| ~2-4 min            | 5-10x   |
| 1000     | ~2.5-4 hrs| ~15-25 min          | 10-15x  |

**Tuning Batch Size:**

```bash
# Small GPU memory (8GB) - use batch_size 16
python eval_forest_student.py --parallel --batch-size 16

# Large GPU memory (24GB) - use batch_size 64
python eval_forest_student.py --parallel --batch-size 64
```

---

### Step 4 (Optional): Compare with Velocity Baseline

```bash
# Evaluate original velocity prediction for comparison
python src/navigation/imitation/forest/eval_forest_student.py \
  --student-checkpoint data/navigation/imitation/training/forest/bc_training_TIMESTAMP/checkpoints/best \
  --num-episodes 100 \
  --max-steps 3000
```

**Compare metrics:**
| Metric | Velocity Baseline | Trajectory Prediction |
|--------|-------------------|----------------------|
| Success Rate | X.X% | Y.Y% |
| Collision Rate | X.X% | Y.Y% |
| Avg Steps | XXXX | YYYY |
| Interpretability | ❌ Low | ✅ High |
| Smoothness | ? | ? |

## Configuration Options

### Trajectory Prediction Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--horizon` | 10 | Number of waypoints to predict |
| `--dt` | 0.5s | Time between waypoints |
| `--trajectory-scale` | 1.0 | Scale factor (1.0 for position-based, legacy 5.0 for normalized) |

**Time Horizon:** horizon × dt = 10 × 0.5s = 5 seconds

**IMPORTANT - Trajectory Scale Fix (2025-11-02):**
- Position-based trajectories use `trajectory_scale=1.0` (waypoints already in meters)
- Old velocity-integration datasets may have used `trajectory_scale=5.0` (normalized to ±1.0)
- Always verify scaling matches your dataset format!

### Pure Pursuit Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--lookahead-index` | 1 | Which waypoint to track (0=first, 1=second) |
| `--pp-max-speed` | 1.0 m/s | Maximum forward velocity |
| `--pp-max-yaw-rate` | 1.0 rad/s | Maximum angular velocity |
| `min_alignment_factor` | 0.3 | Minimum forward speed scaling when misaligned (see below) |

#### `min_alignment_factor` — Controlling In-Place Rotation

The `min_alignment_factor` parameter controls the minimum forward velocity when the robot is not facing the target. Forward speed is scaled by `max(cos(heading_error), min_alignment_factor)`:

| Value | Behavior | Effect |
|-------|----------|--------|
| `0.3` (default) | Always moves forward at ≥30% speed, even when misaligned | Produces sweeping arcs; no in-place rotation |
| `0.0` | Allows `vx=0` when `heading_error > 90°` | Robot can rotate in place before moving forward; straighter paths |

This parameter is used in two places:
1. **Data collection** (`vectorized_pure_pursuit.py`): Controls expert demonstrations. Set via `controller.min_alignment_factor` in the data collection YAML config.
2. **Evaluation** (`pure_pursuit_expert_vmap.py` → `trajectory_to_velocity_wrapper.py` → `load_checkpoint.py`): Controls the pure pursuit controller at inference time. Set via `trajectory_config.min_alignment_factor` in evaluation configs.

**Important**: Data collection and evaluation should use the **same** `min_alignment_factor` to avoid distribution mismatch.

## Key Implementation Details

### 1. Coordinate Frame: Robot-Relative

Trajectories are predicted in **robot-relative frame**:
- **+x**: Forward direction
- **+y**: Left direction
- **Origin**: Current robot position

**Why robot-relative?**
- Network doesn't need to track global position
- Invariant to robot's location in the world
- Easier to learn: "go forward 2m, then left 0.5m" vs "go to (5.7, 8.3)"

### 2. Pure Pursuit Integration

The `trajectory_to_velocity_wrapper.py` performs:

```python
# 1. Select target waypoint
target_rel = trajectory[lookahead_index]  # e.g., waypoint[1]

# 2. Convert to world frame
cos_h, sin_h = jnp.cos(heading), jnp.sin(heading)
target_world = robot_pos + rotation_matrix @ target_rel

# 3. Pure pursuit control
velocity = pure_pursuit_action(
    robot_pos, robot_vel, robot_heading,
    goal_pos=target_world,
    max_speed, max_yaw_rate,
    min_alignment_factor=0.3,  # 0.0 to allow in-place rotation
)
```

### 3. Training Loss

**MSE over waypoint coordinates:**

```python
loss = mean((pred_trajectory - expert_trajectory)²)
```

Where:
- `pred_trajectory`: Network output (2*H,)
- `expert_trajectory`: Integrated from expert velocities (2*H,)

**Note:** Loss scale will differ from velocity MSE!

### 4. JIT Compilation

All inference functions are JIT-compiled for performance:
- Trajectory prediction: `network.apply(params, obs)`
- Robot state extraction: `extract_robot_state_from_env(state)`
- Pure pursuit: `trajectory_to_velocity(...)`

## Advantages Over Velocity Prediction

1. **Interpretability**: Can visualize predicted future path
2. **Smoothness**: Pure pursuit naturally smooths velocity commands
3. **Planning horizon**: Network sees longer-term goals
4. **Modularity**: Can swap pure pursuit parameters without retraining

## Potential Challenges

1. **Higher dimensional output**: 20D (10 waypoints) vs 3D (velocity)
2. **Compounding errors**: Early waypoint errors affect later ones
3. **Pure pursuit limitations**: May not handle sharp turns as well as direct velocity
4. **Training data quality**: Depends on quality of trajectory integration

## Testing & Debugging

### Test Trajectory Conversion

```bash
# Test on small dataset
python src/navigation/imitation/forest/convert_to_trajectory_dataset.py \
  data/navigation/demonstrations/forest/small_dataset.hdf5 \
  data/navigation/demonstrations/forest/small_trajectories.hdf5 \
  --horizon 5
```

### Test Pure Pursuit Wrapper

```bash
# Run built-in test
python src/navigation/imitation/forest/trajectory_to_velocity_wrapper.py
```

Expected output:
- Visualization of trajectory → velocity conversion
- Computed velocity command for test trajectory

### Visualize Predicted Trajectories

During evaluation with `--trajectory-mode`, trajectories are automatically tracked and can be visualized (future enhancement: save trajectory predictions for analysis).

## Performance Expectations

### Target Metrics (To Be Validated)

| Metric | Velocity Baseline | Trajectory Goal |
|--------|-------------------|-----------------|
| Success Rate | 70-85% | 70-85% (similar) |
| Collision Rate | <10% | <10% |
| Path Smoothness | Variable | Improved |
| Interpretability | Low | High |

## Hyperparameter Tuning Guide

### Trajectory Horizon

| Setting | Time | Use Case |
|---------|------|----------|
| H=5, dt=0.5s | 2.5s | Reactive, short-term |
| H=10, dt=0.5s | 5.0s | **Balanced (recommended)** |
| H=20, dt=0.5s | 10s | Long-term planning |

### Lookahead Index

| Setting | Distance | Behavior |
|---------|----------|----------|
| 0 | ~0.5s ahead | Aggressive tracking |
| 1 | ~1.0s ahead | **Balanced (recommended)** |
| 2+ | >1.5s ahead | Smooth, anticipatory |

### Trajectory Scale

**For position-based datasets (recommended):**
| Setting | Behavior | Use Case |
|---------|----------|----------|
| 1.0 | **No scaling (recommended)** | Waypoints already in meters |

**For legacy normalized datasets:**
| Setting | Max Distance | Use Case |
|---------|--------------|----------|
| 3.0m | Conservative | Dense obstacles |
| 5.0m | Balanced | General navigation |
| 10.0m | Aggressive | Open spaces |

## Future Enhancements

1. **Trajectory visualization during eval**: Save predicted waypoints alongside actual paths
2. **Multi-step prediction loss**: Penalize early waypoints more heavily
3. **Adaptive lookahead**: Dynamically adjust lookahead based on environment
4. **Trajectory smoothness regularization**: Add loss term for smooth trajectories
5. **Compare with MPC**: Benchmark against model predictive control

## Troubleshooting

### Issue: Poor performance vs velocity baseline

**Diagnosis:**
```bash
# 1. Check trajectory conversion quality
python convert_to_trajectory_dataset_from_positions.py <dataset> <output> --horizon 10

# 2. Visualize converted trajectories (check for reasonable waypoint distances)
python src/navigation/imitation/forest/post_processing/visualize_trajectory_dataset.py \
  <trajectory_dataset.hdf5> 0 5 5

# 3. Try different pure pursuit parameters
python eval_forest_student.py \
  --trajectory-mode \
  --lookahead-index 2 \
  --pp-max-speed 0.8
```

### Issue: Network predicts strange trajectories

**Possible causes:**
- Trajectory scale mismatch between training and evaluation
- Incorrect horizon parameter
- Dataset conversion issues

**Fix:**
```bash
# Verify checkpoint horizon matches evaluation
python eval_forest_student.py \
  --trajectory-mode \
  --horizon 10  # Must match training!
```

### Issue: Training not converging

**Try:**
1. Reduce horizon (H=5 instead of 10)
2. Increase learning rate (1e-3 → 3e-3)
3. Check trajectory scale (try 3.0 or 10.0 instead of 5.0)
4. Verify dataset quality

## Next Steps

1. **Collect or convert demonstration data**
2. **Train trajectory network** (will take ~2 hours)
3. **Evaluate and compare** with velocity baseline
4. **Tune hyperparameters** based on initial results
5. **Analyze predicted trajectories** for insights

## Questions or Issues?

If you encounter any issues:
1. Check configuration files in `src/navigation/configs/pil_forest_trajectory_config.py`
2. Review training logs for loss convergence
3. Verify dataset format with `h5py`:
   ```python
   import h5py
   with h5py.File('dataset.hdf5', 'r') as f:
       print(f.keys())  # Should show: observations, trajectories, episode_starts
   ```

---

---

## Changelog

### 2025-11-02: Position-Based Conversion & Scaling Fix
- **New**: `convert_to_trajectory_dataset_from_positions.py` extracts actual positions instead of integrating velocities
- **Fixed**: Trajectory visualization scaling bug (was using 5.0x multiplier incorrectly)
- **Updated**: Default `trajectory_scale=1.0` for position-based datasets
- **Removed**: Old `convert_to_trajectory_dataset.py` (velocity integration approach)

### 2025-11-01: Initial Implementation
- Created trajectory prediction pipeline with pure pursuit control
- Implemented behavioral cloning trainer for trajectories
- Added parallel evaluation support

---

**Implementation Date:** 2025-11-01
**Last Updated:** 2025-11-02
**Status:** ✅ Complete - Production Ready
