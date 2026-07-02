# Forest Navigation: Evaluation and Generalization Testing Guide

This guide covers the two evaluation scripts for testing trained student policies in the forest navigation environment.

---

## Table of Contents
- [Quick Reference](#quick-reference)
- [eval_forest_student.py - Standard Evaluation](#eval_forest_studentpy---standard-evaluation)
- [eval_generalization.py - Generalization Testing](#eval_generalizationpy---generalization-testing)
- [Choosing the Right Tool](#choosing-the-right-tool)
- [Best Practices](#best-practices)

---

## Quick Reference

| Feature | `eval_forest_student.py` | `eval_generalization.py` |
|---------|-------------------------|--------------------------|
| **Velocity Mode** | ✅ Supported | ✅ Supported |
| **Trajectory Mode** | ✅ Supported | ❌ **NOT SUPPORTED** |
| **Custom Environment** | ✅ Single config | ✅ Multiple configs |
| **Parallel Evaluation** | ✅ Default enabled | ✅ Batch-based |
| **Test Suites** | ❌ Manual config | ✅ Pre-defined suites |
| **Visualization** | ✅ Individual episodes | ✅ Comparative plots |
| **Use Case** | Standard evaluation | Generalization testing |

---

## `eval_forest_student.py` - Standard Evaluation

### Overview

**Location:** `src/navigation/imitation/forest/eval_forest_student.py`

This is the **primary evaluation script** for testing trained student policies. It supports **BOTH velocity prediction and trajectory prediction modes**.

### Key Features

✅ **Dual Mode Support:**
- **Velocity mode** (default): Direct 3D velocity prediction
- **Trajectory mode**: Waypoint prediction + pure pursuit controller

✅ **Parallel Evaluation:**
- 10-100x faster than sequential
- Default batch size: 32 episodes
- Configurable with `--batch-size`

✅ **Flexible Environment Configuration:**
- Room dimensions (`--room-xdim`, `--room-ydim`)
- Obstacle density (`--obstacle-intensity`)
- Obstacle shape (`--obstacle-shape`)
- Custom random seed (`--seed`)

✅ **Comprehensive Outputs:**
- Success/collision/fall metrics
- Trajectory visualizations
- Heatmaps and distributions
- Individual episode plots

---

### Usage Examples

#### 1. Evaluate Velocity Model (Most Common)

```bash
# Basic evaluation (default: velocity mode, parallel)
python src/navigation/imitation/forest/eval_forest_student.py \
  --student-checkpoint data/navigation/imitation/training/forest/bc_training_TIMESTAMP/checkpoints/best \
  --locomotion-checkpoint example_data/locomotion/training/Go1JoystickFlatTerrain_TIMESTAMP/checkpoints/000100270080 \
  --num-episodes 300

# Custom environment (test generalization)
python src/navigation/imitation/forest/eval_forest_student.py \
  --student-checkpoint <checkpoint> \
  --locomotion-checkpoint <checkpoint> \
  --room-xdim 25 \
  --room-ydim 75 \
  --obstacle-intensity 0.06 \
  --num-episodes 500

# Sequential mode (for debugging)
python src/navigation/imitation/forest/eval_forest_student.py \
  --student-checkpoint <checkpoint> \
  --locomotion-checkpoint <checkpoint> \
  --sequential \
  --num-episodes 100
```

#### 2. Evaluate Trajectory Model

**⚠️ IMPORTANT:** If you trained with trajectory prediction, you **MUST** use `--trajectory-mode`:

```bash
# Trajectory evaluation (10 waypoints, horizon=10)
python src/navigation/imitation/forest/eval_forest_student.py \
  --student-checkpoint data/navigation/imitation/training/forest_trajectory/bc_trajectory_training_TIMESTAMP/checkpoints/best \
  --locomotion-checkpoint example_data/locomotion/training/Go1JoystickFlatTerrain_TIMESTAMP/checkpoints/000100270080 \
  --trajectory-mode \
  --horizon 10 \
  --lookahead-index 1 \
  --pp-max-speed 1.0 \
  --pp-max-yaw-rate 1.0 \
  --num-episodes 300

# Trajectory with custom pure pursuit tuning
python src/navigation/imitation/forest/eval_forest_student.py \
  --student-checkpoint <trajectory_checkpoint> \
  --locomotion-checkpoint <locomotion_checkpoint> \
  --trajectory-mode \
  --horizon 10 \
  --lookahead-index 2 \
  --pp-max-speed 0.8 \
  --pp-max-yaw-rate 0.6 \
  --num-episodes 300
```

---

### Command-Line Options

#### Essential Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--student-checkpoint` | (required) | Path to trained student checkpoint |
| `--locomotion-checkpoint` | (required) | Path to frozen locomotion checkpoint |
| `--num-episodes` | 100 | Number of evaluation episodes |
| `--max-steps` | 10000 | Maximum steps per episode |
| `--seed` | 311 | Random seed (different from training) |

#### Prediction Mode Selection

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--velocity-mode` | ✅ **Default** | Use velocity prediction (3D output) |
| `--trajectory-mode` | ❌ | Use trajectory prediction (20D output) |

#### Environment Configuration

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--room-xdim` | 30 | Room width in meters |
| `--room-ydim` | 60 | Room length in meters |
| `--obstacle-intensity` | 0.04 | Trees per m² (1/25) |
| `--obstacle-radius` | 0.3 | Obstacle radius in meters |
| `--obstacle-shape` | "circle" | "circle", "rectangle", "ellipse", "mixed" |

#### Trajectory Mode Parameters (Only used with `--trajectory-mode`)

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--horizon` | 10 | Number of waypoints to predict |
| `--trajectory-scale` | 5.0 | Max waypoint distance (meters) |
| `--lookahead-index` | 1 | Which waypoint to track (0, 1, 2, ...) |
| `--pp-max-speed` | 1.0 | Pure pursuit max speed (m/s) |
| `--pp-max-yaw-rate` | 1.0 | Pure pursuit max yaw rate (rad/s) |

#### Parallelization Options

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--parallel` | ✅ **True** | Enable parallel evaluation (10-100x faster) |
| `--sequential` | ❌ | Use sequential mode (for debugging) |
| `--batch-size` | 32 | Parallel batch size (higher = faster, more memory) |

---

### Output Structure

```
data/navigation/imitation/evaluation/forest[_trajectory]/forest_eval[_trajectory]_TIMESTAMP/
├── evaluation_results.json          # Metrics summary
├── plots/
│   ├── trajectory_heatmap.png       # All robot paths
│   ├── success_by_distance.png      # Success vs initial distance
│   ├── collision_analysis.png       # Collision locations
│   ├── command_distributions.png    # Velocity command stats
│   ├── time_distribution.png        # Episode duration distribution
│   └── individual_episodes/         # Per-episode visualizations
│       ├── episode_000.png
│       ├── episode_001.png
│       └── ...
```

---

## `eval_generalization.py` - Generalization Testing

### Overview

**Location:** `src/navigation/imitation/forest/generalization/eval_generalization.py`

This script tests **how well a trained policy generalizes** to different obstacle configurations. It runs multiple test suites defined in JSON configuration files.

### ⚠️ CRITICAL LIMITATION

**❌ VELOCITY MODE ONLY**

This script is **designed exclusively for velocity prediction models**. It does **NOT support trajectory prediction mode**.

**Why?** The generalization test framework was built before trajectory prediction was implemented and has not been updated to support the additional trajectory-specific parameters and inference logic.

**If you need to test trajectory generalization:**
- Use `eval_forest_student.py` with different `--room-xdim`, `--room-ydim`, `--obstacle-intensity` parameters manually
- Run multiple evaluations and compare results yourself

---

### Key Features

✅ **Pre-defined Test Suites:**
- Density sweep: Test different obstacle densities
- Size sweep: Test different obstacle sizes
- Room size sweep: Test different room dimensions
- Shape variants: Test different obstacle shapes
- Stress test: Combined difficult scenarios

✅ **Batch Evaluation:**
- Runs multiple configurations automatically
- Generates comparative plots
- Computes performance degradation metrics

✅ **Parallel Processing:**
- Batch-based parallel evaluation
- Default batch size: 32

---

### Available Test Suites

Located in: `src/navigation/imitation/forest/generalization/configs/`

| Suite | File | Description |
|-------|------|-------------|
| **Density Sweep** | `density_sweep.json` | Test obstacle densities from 0.01 to 0.15 trees/m² |
| **Size Sweep** | `size_sweep.json` | Test obstacle radii from 0.2m to 0.5m |
| **Room Size Sweep** | `room_size_sweep.json` | Test room sizes from 20×50m to 40×80m |
| **Shape Variants** | `shape_variants.json` | Test circle, rectangle, ellipse, mixed shapes |
| **Stress Test** | `stress_test.json` | Combined challenging scenarios |

---

### Usage Examples

#### 1. Run Density Sweep

```bash
python src/navigation/imitation/forest/generalization/eval_generalization.py \
  data/navigation/imitation/training/forest/bc_training_TIMESTAMP/checkpoints/best \
  example_data/locomotion/training/Go1JoystickFlatTerrain_TIMESTAMP/checkpoints/000100270080 \
  --test-suite density_sweep \
  --num-episodes 100 \
  --batch-size 32
```

**Output:** Tests how the policy performs with obstacle densities ranging from sparse (0.01 trees/m²) to dense (0.15 trees/m²).

#### 2. Run Shape Generalization Test

```bash
python src/navigation/imitation/forest/generalization/eval_generalization.py \
  <student_checkpoint> \
  <locomotion_checkpoint> \
  --test-suite shape_variants \
  --num-episodes 200 \
  --seed 42
```

**Output:** Tests performance on circles, rectangles, ellipses, and mixed obstacle shapes.

#### 3. Run Room Size Sweep

```bash
python src/navigation/imitation/forest/generalization/eval_generalization.py \
  <student_checkpoint> \
  <locomotion_checkpoint> \
  --test-suite room_size_sweep \
  --num-episodes 150
```

**Output:** Tests how well the policy adapts to different room dimensions.

#### 4. Run Comprehensive Stress Test

```bash
python src/navigation/imitation/forest/generalization/eval_generalization.py \
  <student_checkpoint> \
  <locomotion_checkpoint> \
  --test-suite stress_test \
  --num-episodes 300 \
  --batch-size 64
```

**Output:** Evaluates performance under multiple challenging conditions.

---

### Command-Line Options

| Parameter | Default | Description |
|-----------|---------|-------------|
| `student_checkpoint` | (required) | Path to student checkpoint |
| `locomotion_checkpoint` | (required) | Path to locomotion checkpoint |
| `--test-suite` | "density_sweep" | Test suite name |
| `--num-episodes` | 100 | Episodes per configuration |
| `--max-steps` | 10000 | Max steps per episode |
| `--seed` | 311 | Random seed |
| `--batch-size` | 32 | Parallel batch size (1 for sequential) |
| `--output` | Auto-generated | Custom output directory |
| `--scale-outputs` | True | Enable action scaling |

---

### Output Structure

```
results/generalization/<test_suite>_TIMESTAMP/
├── results.json                     # All configuration results
├── results_summary.csv              # Tabular summary
├── success_rate_vs_<param>.png      # Success rate comparison
├── collision_rate_vs_<param>.png    # Collision rate comparison
├── performance_degradation.png      # Degradation from baseline
└── README.md                        # Auto-generated summary
```

---

### Creating Custom Test Suites

You can create custom test configurations by adding JSON files to `configs/`:

```json
{
  "name": "custom_sweep",
  "baseline_index": 0,
  "configurations": [
    {
      "name": "baseline",
      "obstacle_config": {
        "intensity": 0.04,
        "radius": 0.3,
        "shape": "circle"
      },
      "room_config": {
        "room_xdim": 30,
        "room_ydim": 60
      }
    },
    {
      "name": "dense_small_obstacles",
      "obstacle_config": {
        "intensity": 0.08,
        "radius": 0.2,
        "shape": "circle"
      },
      "room_config": {
        "room_xdim": 30,
        "room_ydim": 60
      }
    }
  ]
}
```

Then run:
```bash
python eval_generalization.py <checkpoints> --test-suite custom_sweep
```

---

## Choosing the Right Tool

### Use `eval_forest_student.py` when:

✅ You want to **evaluate a single configuration**
✅ You trained with **velocity OR trajectory prediction**
✅ You need **detailed individual episode visualizations**
✅ You want to **quickly test a specific environment setup**
✅ You need **maximum flexibility** in environment parameters

**Example:**
```bash
# Quick test on a new room size
python eval_forest_student.py \
  --student-checkpoint <checkpoint> \
  --locomotion-checkpoint <checkpoint> \
  --room-xdim 40 \
  --room-ydim 80 \
  --num-episodes 200
```

---

### Use `eval_generalization.py` when:

✅ You trained with **VELOCITY PREDICTION ONLY** (not trajectory)
✅ You want to **test multiple configurations automatically**
✅ You need **comparative analysis** across different settings
✅ You want to **measure generalization capability**
✅ You want **pre-defined test suites**

**Example:**
```bash
# Comprehensive density sweep
python eval_generalization.py \
  <student_checkpoint> \
  <locomotion_checkpoint> \
  --test-suite density_sweep \
  --num-episodes 300
```

---

## Best Practices

### 1. Always Use Parallel Mode for Production Evaluations

```bash
# ✅ Good - Fast parallel evaluation (default)
python eval_forest_student.py --student-checkpoint <checkpoint> --locomotion-checkpoint <checkpoint> --num-episodes 300

# ❌ Slow - Sequential mode (only for debugging)
python eval_forest_student.py --student-checkpoint <checkpoint> --locomotion-checkpoint <checkpoint> --sequential --num-episodes 300
```

**Speedup:** 10-100x faster with parallel mode!

---

### 2. Match Evaluation to Training Configuration

**For baseline evaluation (same as training):**
```bash
# Training config: 30×60m, 0.04 intensity, circle obstacles
python eval_forest_student.py \
  --student-checkpoint <checkpoint> \
  --locomotion-checkpoint <checkpoint> \
  --room-xdim 30 \
  --room-ydim 60 \
  --obstacle-intensity 0.04 \
  --obstacle-shape circle \
  --num-episodes 300
```

**For generalization testing (different from training):**
```bash
# Test on larger room, higher density
python eval_forest_student.py \
  --student-checkpoint <checkpoint> \
  --locomotion-checkpoint <checkpoint> \
  --room-xdim 40 \
  --room-ydim 80 \
  --obstacle-intensity 0.08 \
  --num-episodes 300
```

---

### 3. Use Different Seeds for Training vs Evaluation

```bash
# Training uses seed=42 (in data collection)
# Evaluation should use different seed to avoid overlap

python eval_forest_student.py \
  --student-checkpoint <checkpoint> \
  --locomotion-checkpoint <checkpoint> \
  --seed 311 \  # Default, different from training
  --num-episodes 300
```

---

### 4. Trajectory Mode: Must Match Training Configuration

**⚠️ CRITICAL:** When evaluating trajectory models, use the **exact same horizon** as training:

```bash
# If trained with horizon=10
python eval_forest_student.py \
  --student-checkpoint <trajectory_checkpoint> \
  --locomotion-checkpoint <locomotion_checkpoint> \
  --trajectory-mode \
  --horizon 10 \  # Must match training!
  --num-episodes 300
```

**Wrong horizon = incompatible network output dimensions!**

---

### 5. Tuning Pure Pursuit for Trajectory Mode

If trajectory predictions look good but performance is poor, tune the pure pursuit controller:

```bash
# More conservative (smoother, slower)
python eval_forest_student.py \
  --trajectory-mode \
  --horizon 10 \
  --lookahead-index 2 \      # Look further ahead
  --pp-max-speed 0.8 \        # Slower
  --pp-max-yaw-rate 0.6       # Gentler turns

# More aggressive (faster, sharper)
python eval_forest_student.py \
  --trajectory-mode \
  --horizon 10 \
  --lookahead-index 0 \       # Track nearest waypoint
  --pp-max-speed 1.2 \        # Faster
  --pp-max-yaw-rate 1.5       # Sharper turns
```

---

### 6. Interpreting Results

**Good Performance:**
- Success rate > 70%
- Collision rate < 30%
- Fall rate < 1%
- Average steps to goal < 3000

**Signs of Overfitting:**
- High success on training config (30×60m, 0.04 density)
- Low success on test configs (different room/density)
- Performance degradation > 20%

**Example Generalization Analysis:**
```bash
# Baseline: 75% success on 30×60m, 0.04 density
# Test 1: 70% success on 40×80m → Good generalization (-5%)
# Test 2: 45% success on 0.08 density → Poor generalization (-30%)
```

---

## Common Issues and Solutions

### Issue 1: "Module not found" errors

**Solution:** Always run from project root with environment activated:
```bash
cd /workspace/jerryzhang/playground_test
source activate.sh
python src/navigation/imitation/forest/eval_forest_student.py ...
```

### Issue 2: Trajectory mode fails with dimension mismatch

**Solution:** Ensure `--horizon` matches training configuration:
```bash
# Check training config
cat data/navigation/imitation/training/forest_trajectory/.../training_summary.json

# Use same horizon in evaluation
python eval_forest_student.py --trajectory-mode --horizon <same_as_training>
```

### Issue 3: Out of memory with parallel evaluation

**Solution:** Reduce batch size:
```bash
python eval_forest_student.py --batch-size 16  # Default is 32
```

### Issue 4: Want to use trajectory mode with generalization testing

**Solution:** Currently not supported. Use `eval_forest_student.py` manually:
```bash
# Test multiple configs manually
for density in 0.02 0.04 0.06 0.08; do
  python eval_forest_student.py \
    --trajectory-mode \
    --obstacle-intensity $density \
    --num-episodes 100
done
```

---

## Summary

| Evaluation Need | Recommended Script | Mode Support |
|-----------------|-------------------|--------------|
| Standard velocity evaluation | `eval_forest_student.py` | ✅ Velocity |
| Standard trajectory evaluation | `eval_forest_student.py` | ✅ Trajectory |
| Quick custom environment test | `eval_forest_student.py` | ✅ Both modes |
| Systematic generalization testing (velocity) | `eval_generalization.py` | ✅ Velocity only |
| Systematic generalization testing (trajectory) | `eval_forest_student.py` (manual) | ✅ Trajectory |

**Key Takeaway:**
- **`eval_forest_student.py`**: Flexible, supports both modes, single configuration
- **`eval_generalization.py`**: Automated test suites, velocity mode only, multiple configurations

---

## Quick Start Examples

### Evaluate Velocity Model (Most Common)
```bash
python src/navigation/imitation/forest/eval_forest_student.py \
  --student-checkpoint data/navigation/imitation/training/forest/bc_training_20251102_060158/checkpoints/best \
  --locomotion-checkpoint example_data/locomotion/Go1JoystickFlatTerrain_20251013_204628/training/checkpoints/000100270080 \
  --num-episodes 300
```

### Evaluate Trajectory Model
```bash
python src/navigation/imitation/forest/eval_forest_student.py \
  --student-checkpoint data/navigation/imitation/training/forest_trajectory/bc_trajectory_training_TIMESTAMP/checkpoints/best \
  --locomotion-checkpoint example_data/locomotion/training/Go1JoystickFlatTerrain_TIMESTAMP/checkpoints/000100270080 \
  --trajectory-mode \
  --horizon 10 \
  --num-episodes 300
```

### Run Generalization Test Suite (Velocity Only!)
```bash
python src/navigation/imitation/forest/generalization/eval_generalization.py \
  data/navigation/imitation/training/forest/bc_training_TIMESTAMP/checkpoints/best \
  example_data/locomotion/training/Go1JoystickFlatTerrain_TIMESTAMP/checkpoints/000100270080 \
  --test-suite density_sweep \
  --num-episodes 200
```

---

**For more details, see the script source code and inline documentation.**
