# Network Architecture Experiment for Trajectory Prediction

## Overview

This experiment investigates how different network architectures affect trajectory prediction model performance for forest navigation. We test 3 configurations varying network width and depth.

## Experiment Design

### Configurations

| Config | Architecture | Parameters | Rationale |
|--------|--------------|------------|-----------|
| arch_baseline | 512,256,128 | ~203K | Current default (control) |
| arch_wider | 1024,512,256 | ~660K | Fewer layers, more capacity per layer |
| arch_deeper | 512,512,256,128 | ~467K | Additional layer for complex patterns |

### Key Questions

1. **Is the baseline under/over-parameterized?**
   - Compare val loss and task performance across architectures

2. **Does wider help learn richer representations?**
   - Compare arch_wider vs arch_baseline

3. **Does deeper capture more complex spatial patterns?**
   - Compare arch_deeper vs arch_baseline

### Training Configuration

All experiments use identical settings except for network architecture:

- **Dataset**: `expert_1600ep_inf1.5m_success_traj.hdf5` (1,600 episodes)
- **Max steps**: 600,000
- **Batch size**: 1,024
- **Horizon**: 10 waypoints
- **LR settings**: From best LR experiment results (TO BE UPDATED)
- **Eval frequency**: 2,000 steps
- **Checkpoint frequency**: 20,000 steps
- **Seed**: 42

### Early Stopping

- **Patience**: 10 evaluations without improvement
- **Min improvement**: 0.1% relative improvement threshold

## Directory Structure

```
src/navigation/imitation/forest/experiments/architecture_experiment/
├── README.md                       # This file
├── run_experiments.sh              # Batch runner script
├── run_evaluation.sh               # Batch evaluation script
└── configs/
    ├── arch_baseline.yaml          # 512,256,128
    ├── arch_wider.yaml             # 1024,512,256
    └── arch_deeper.yaml            # 512,512,256,128

data/navigation/imitation/training/forest_trajectory/a_star/architecture_experiment/
├── bc_trajectory_training_TIMESTAMP/  # One per config
└── ...
```

## How to Run

### 1. Update LR Settings (REQUIRED FIRST)

After LR experiment completes, update all config files with the best LR settings:
- `learning_rate`
- `lr_schedule`
- `warmup_steps`

### 2. Run All Experiments

```bash
cd /workspace/jerryzhang/playground_test
./src/navigation/imitation/forest/experiments/architecture_experiment/run_experiments.sh
```

### 3. Run Single Experiment

```bash
./src/navigation/imitation/forest/experiments/architecture_experiment/run_experiments.sh arch_wider
```

### 4. Evaluate All Models

```bash
./src/navigation/imitation/forest/experiments/architecture_experiment/run_evaluation.sh
```

### 5. Evaluate Single Model

```bash
python src/navigation/imitation/forest/eval_forest_student.py \
  --student-checkpoint data/navigation/imitation/training/forest_trajectory/a_star/architecture_experiment/bc_trajectory_training_TIMESTAMP/checkpoints/best \
  --locomotion-checkpoint example_data/locomotion/Go1JoystickFlatTerrain_20251013_204628/training/checkpoints/000100270080 \
  --trajectory-mode \
  --horizon 10 \
  --parallel \
  --batch-size 100 \
  --num-episodes 300
```

## Results Summary

*To be filled after running experiments*

| Config | Parameters | Best Val Loss | Steps to Best | Success Rate | Collision Rate |
|--------|------------|---------------|---------------|--------------|----------------|
| arch_baseline | 203K | ? | ? | ? | ? |
| arch_wider | 660K | ? | ? | ? | ? |
| arch_deeper | 467K | ? | ? | ? | ? |

## Dependencies

- Requires LR experiment results to set optimal learning rate
- Uses same dataset as LR experiment

## Related Experiments

- **LR Experiment**: `../lr_experiment/` - Determines best learning rate
- **Horizon Experiment**: `../horizon_experiment/` - Tests different planning horizons
