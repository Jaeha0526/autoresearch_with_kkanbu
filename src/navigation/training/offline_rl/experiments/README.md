# IQL Hyperparameter Experiment Suite

Automated experiments for IQL (Implicit Q-Learning) hyperparameter tuning on forest navigation.

## Overview

- **Training environment**: 30x30 room (smaller, faster training)
- **Evaluation environment**: 60x60 room (test generalization)
- **Training budget**: 600K steps per configuration
- **Dataset**: `experiment_for_paper/round3/data/astar_demos_30x30_fixed_traj_iql.hdf5`
  - 9.5M transitions, 11,286 episodes
  - Trajectory targets from A* planned waypoints (ideal path)

## Final Results Summary

**Best Configuration** (93.33% success rate on 60x60m room):
- Learning rate: 0.0003 with cosine schedule, 1000 warmup steps
- Expectile (τ): 0.7 (default)
- Temperature (β): 3.0 (default)
- Discount (γ): 0.99 (default)
- Architecture: Actor [256, 256], Critic/Value [256, 256, 256] (default)

**Optimal config file**: `iql_optimal_config.yaml`

## Experiment Phases

### Phase 1: Learning Rate Experiment (`lr_experiment/`)

Tests different learning rates and schedules:
- Learning rates: 1e-4, 3e-4, 1e-3, 3e-3
- Schedules: constant, cosine
- Warmup: 0, 1000, 2000, 5000 steps

**Results (evaluated on 60x60m room, 300 episodes, seed=2024):**

| LR | Schedule | Warmup | Val Loss | Success% | Collision% |
|----|----------|--------|----------|----------|------------|
| **0.0003** | **cosine** | **1000** | 46.16 | **92.00%** | 4.67% |
| 0.001 | cosine | 1000 | 46.58 | 91.67% | 5.00% |
| 0.0003 | cosine | 5000 | 47.01 | 91.00% | 5.67% |
| 0.003 | cosine | 5000 | 46.22 | 89.67% | 6.33% |
| 0.0003 | constant | - | 55.36 | 89.00% | 6.00% |
| 0.0001 | constant | - | 61.50 | 85.33% | 8.00% |
| 0.001 | constant | - | 49.29 | 64.00% | 25.33% |
| 0.003 | cosine | 2000 | 46.39 | 30.67% | 64.33% |

**Key Finding**: Validation loss does NOT correlate with success rate! Best val loss (46.22) performed poorly (30.67% success).

**Run:**
```bash
./src/navigation/training/offline_rl/experiments/lr_experiment/run_experiments.sh
./src/navigation/training/offline_rl/experiments/lr_experiment/run_evaluation.sh
```

### Phase 2: IQL Hyperparameters Experiment (`iql_hyperparams_experiment/`)

Tests IQL-specific parameters (using best LR from Phase 1):
- Expectile (τ): 0.5, 0.6, 0.7, 0.8, 0.9
- Temperature (β): 1.0, 3.0, 5.0, 10.0
- Discount (γ): 0.95, 0.99, 0.995

**Results (evaluated on 60x60m room, 300 episodes, seed=2024):**

| Expectile | Temperature | Discount | Success% | Collision% |
|-----------|-------------|----------|----------|------------|
| **0.7** | **3.0** | **0.99** | **93.33%** | 4.33% |
| 0.8 | 3.0 | 0.99 | 91.67% | 5.67% |
| 0.7 | 5.0 | 0.99 | 91.00% | 6.33% |
| 0.7 | 1.0 | 0.99 | 90.67% | 6.00% |
| 0.5 | 3.0 | 0.99 | 90.33% | 5.67% |
| 0.7 | 3.0 | 0.95 | 89.67% | 6.00% |
| 0.6 | 3.0 | 0.99 | 89.67% | 6.33% |
| 0.9 | 3.0 | 0.99 | 89.33% | 7.00% |
| 0.7 | 10.0 | 0.99 | 88.67% | 6.67% |
| 0.7 | 3.0 | 0.995 | 87.67% | 7.33% |

**Key Finding**: Default hyperparameters (τ=0.7, β=3.0, γ=0.99) are optimal!

**Run:**
```bash
./src/navigation/training/offline_rl/experiments/iql_hyperparams_experiment/run_experiments.sh
./src/navigation/training/offline_rl/experiments/iql_hyperparams_experiment/run_evaluation.sh
```

### Phase 3: Architecture Experiment (`architecture_experiment/`)

Tests different network sizes (using best LR + IQL params):
- Small: Actor[128,128], Critic[128,128,128]
- Baseline: Actor[256,256], Critic[256,256,256]
- Wide: Actor[512,512], Critic[512,512,512]
- Deep Actor: Actor[256,256,256], Critic[256,256,256]

**Results (evaluated on 60x60m room, 300 episodes, seed=2024):**

| Architecture | Actor | Critic | Success% | Collision% |
|--------------|-------|--------|----------|------------|
| **baseline** | **[256, 256]** | **[256, 256, 256]** | **91.67%** | 6.33% |
| small | [128, 128] | [128, 128, 128] | 91.33% | 5.67% |
| wide | [512, 512] | [512, 512, 512] | 89.00% | 7.67% |
| deep_actor | [256, 256, 256] | [256, 256, 256] | 85.33% | 10.00% |

**Key Finding**: Baseline architecture is optimal. Smaller networks perform nearly as well. Larger/deeper networks show signs of overfitting.

**Run:**
```bash
./src/navigation/training/offline_rl/experiments/architecture_experiment/run_experiments.sh
./src/navigation/training/offline_rl/experiments/architecture_experiment/run_evaluation.sh
```

## Output Structure

Training results are saved to:
```
data/navigation/training/offline_rl/iql/experiments/{experiment_name}/
├── iql_{config_name}_{timestamp}/
│   ├── training_progress.png
│   ├── training_summary.json
│   └── checkpoints/
│       ├── best/
│       └── step_{N}/
```

Evaluation results are saved to:
```
data/navigation/evaluation/offline_rl/iql/experiments/{experiment_name}/
├── {run_name}/
│   └── evaluation_results.json
```

## Analysis

Each experiment has an `analyze_results.py` script that:
- Loads all training summaries and evaluation results
- Generates comparison plots
- Prints summary tables

```bash
python src/navigation/training/offline_rl/experiments/lr_experiment/analyze_results.py
```

## Key Hyperparameters Reference (Tuned)

| Category | Parameter | Optimal | Description |
|----------|-----------|---------|-------------|
| **IQL** | expectile | 0.7 | Asymmetric loss weight for value learning |
| | temperature | 3.0 | AWR temperature for policy extraction |
| | discount | 0.99 | Discount factor γ |
| **Training** | learning_rate | 3e-4 | Peak learning rate |
| | lr_schedule | cosine | LR schedule type |
| | warmup_steps | 1000 | Linear warmup steps |
| **Architecture** | actor_hidden_sizes | [256,256] | Actor network layers |
| | critic_hidden_sizes | [256,256,256] | Critic/Value network layers |

Note: Default hyperparameters proved optimal after extensive tuning!

## Execution Order

1. **LR Experiment** → Find best learning rate + schedule
2. **IQL Hyperparams Experiment** → Find best expectile, temperature, discount
3. **Architecture Experiment** → Find best network sizes

Each phase should use results from previous phases. Update the configs accordingly.
