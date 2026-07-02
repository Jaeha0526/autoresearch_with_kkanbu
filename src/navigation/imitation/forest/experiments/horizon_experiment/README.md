# Trajectory Horizon Experiment

## Overview

This experiment investigates how different trajectory prediction horizons affect navigation performance. We test 3 horizons representing different lookahead times.

## Experiment Design

### Configurations

| Config | Horizon | Lookahead Time | Output Dim | Rationale |
|--------|---------|----------------|------------|-----------|
| horizon_h5 | 5 | 2.5s | 10 | Reactive control, faster adaptation |
| horizon_h10 | 10 | 5.0s | 20 | Current baseline (control) |
| horizon_h15 | 15 | 7.5s | 30 | Strategic planning, longer foresight |

### Key Questions

1. **Is H=10 the optimal horizon?**
   - Compare validation loss and task success across horizons

2. **Does shorter horizon enable better reactive control?**
   - H=5 may adapt faster to obstacles
   - But may lack long-term planning capability

3. **Does longer horizon improve strategic planning?**
   - H=15 can "see" further ahead
   - But harder to predict accurately, may introduce more noise

### Important: Dataset Requirements

**Each horizon requires its own dataset!**

The trajectory datasets contain future waypoints at specific intervals (dt=0.5s). Different horizons need different numbers of waypoints:
- H=5: 5 waypoints (2.5s into future)
- H=10: 10 waypoints (5.0s into future)
- H=15: 15 waypoints (7.5s into future)

**Before running experiments, you MUST generate the datasets using `generate_datasets.sh`.**

### Training Configuration

All experiments use identical settings except for horizon:

- **Network**: 512,256,128 (baseline architecture)
- **Max steps**: 600,000
- **Batch size**: 1,024
- **LR settings**: From best LR experiment results (TO BE UPDATED)
- **Eval frequency**: 2,000 steps
- **Checkpoint frequency**: 20,000 steps
- **Seed**: 42

### Early Stopping

- **Patience**: 10 evaluations without improvement
- **Min improvement**: 0.1% relative improvement threshold

## Directory Structure

```
src/navigation/imitation/forest/experiments/horizon_experiment/
├── README.md                       # This file
├── generate_datasets.sh            # Generate H=5 and H=15 datasets
├── run_experiments.sh              # Batch runner script
├── run_evaluation.sh               # Batch evaluation script
└── configs/
    ├── horizon_h5.yaml             # H=5 (2.5s lookahead)
    ├── horizon_h10.yaml            # H=10 (5.0s lookahead, baseline)
    └── horizon_h15.yaml            # H=15 (7.5s lookahead)

data/navigation/demonstrations/forest/forest_trajectory/a_star/
├── expert_1600ep_inf1.5m_success_traj.hdf5        # H=10 dataset (exists)
├── expert_1600ep_inf1.5m_success_traj_h5.hdf5     # H=5 dataset (generated)
└── expert_1600ep_inf1.5m_success_traj_h15.hdf5    # H=15 dataset (generated)

data/navigation/imitation/training/forest_trajectory/a_star/horizon_experiment/
├── bc_trajectory_training_TIMESTAMP/  # One per config
└── ...
```

## How to Run

### 1. Update LR Settings (REQUIRED FIRST)

After LR experiment completes, update all config files with the best LR settings:
- `learning_rate`
- `lr_schedule`
- `warmup_steps`

### 2. Generate Datasets (REQUIRED)

```bash
cd /workspace/jerryzhang/playground_test
./src/navigation/imitation/forest/experiments/horizon_experiment/generate_datasets.sh
```

This creates H=5 and H=15 datasets from the existing demonstration file.

### 3. Run All Experiments

```bash
./src/navigation/imitation/forest/experiments/horizon_experiment/run_experiments.sh
```

### 4. Run Single Experiment

```bash
./src/navigation/imitation/forest/experiments/horizon_experiment/run_experiments.sh horizon_h5
```

### 5. Evaluate All Models

```bash
./src/navigation/imitation/forest/experiments/horizon_experiment/run_evaluation.sh
```

### 6. Evaluate Single Model

```bash
python src/navigation/imitation/forest/eval_forest_student.py \
  --student-checkpoint data/navigation/imitation/training/forest_trajectory/a_star/horizon_experiment/bc_trajectory_training_TIMESTAMP/checkpoints/best \
  --locomotion-checkpoint example_data/locomotion/Go1JoystickFlatTerrain_20251013_204628/training/checkpoints/000100270080 \
  --trajectory-mode \
  --horizon 5 \
  --parallel \
  --batch-size 100 \
  --num-episodes 300
```

**Note**: Match `--horizon` to the model being evaluated!

## Results Summary

*To be filled after running experiments*

| Config | Horizon | Best Val Loss | Steps to Best | Success Rate | Collision Rate |
|--------|---------|---------------|---------------|--------------|----------------|
| horizon_h5 | 5 | ? | ? | ? | ? |
| horizon_h10 | 10 | ? | ? | ? | ? |
| horizon_h15 | 15 | ? | ? | ? | ? |

## Dependencies

- Requires LR experiment results to set optimal learning rate
- Requires generating horizon-specific datasets before training

## Related Experiments

- **LR Experiment**: `../lr_experiment/` - Determines best learning rate
- **Architecture Experiment**: `../architecture_experiment/` - Tests different network architectures
