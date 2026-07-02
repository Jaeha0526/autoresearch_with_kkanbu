# Learning Rate Experiment Results

This experiment explores different learning rate configurations for trajectory prediction training in forest navigation.

## Best Configuration

**Winner: `lr_5e3_cosine_w3k`**

```yaml
learning_rate: 0.005       # 5e-3
lr_schedule: "cosine"
warmup_steps: 3000
min_lr_ratio: 0.01         # Decays to 5e-5
```

## Results Summary

### Cosine Schedule (Recommended)

| Config | LR | Warmup | Val Loss | Best Step | Success Rate | Notes |
|--------|-----|--------|----------|-----------|--------------|-------|
| **lr_5e3_cosine_w3k** | 5e-3 | 3000 | **0.0133** | 590k | TBD | **NEW BEST** |
| lr_3e3_cosine_w2k | 3e-3 | 2000 | 0.0149 | 514k | 93% | Previous best |
| lr_1e3_cosine_w1k | 1e-3 | 1000 | 0.0195 | 544k | 88.3% | |
| lr_1e3_cosine_w5k | 1e-3 | 5000 | 0.0205 | 490k | 89.7% | |
| lr_1e2_cosine_w1k | 1e-2 | 1000 | 0.0377 | 132k | - | LR too high |

### Constant Schedule

| Config | LR | Val Loss | Best Step | Success Rate | Notes |
|--------|-----|----------|-----------|--------------|-------|
| lr_3e3_constant | 3e-3 | 0.0259 | 144k | 85.3% | Early plateau |
| lr_1e2_constant | 1e-2 | 0.0403 | 140k | - | LR too high |

### ReduceLROnPlateau (Adaptive)

| Config | LR | Patience | Factor | Val Loss | Best Step | Success Rate | Notes |
|--------|-----|----------|--------|----------|-----------|--------------|-------|
| lr_3e3_plateau_p10_f07 | 3e-3 | 10 | 0.7 | 0.0211 | 260k | 89.7% | Best plateau |
| lr_1e2_plateau_p15_f085 | 1e-2 | 15 | 0.85 | 0.0260 | 296k | ~85%? | Gentle decay |
| lr_3e3_plateau_p3_f05 | 3e-3 | 3 | 0.5 | 0.0259 | 80k | 85.3% | Too aggressive |
| lr_1e3_plateau_p5_f05 | 1e-3 | 5 | 0.5 | 0.0557 | 572k | - | "Limbo" issue |

## Key Findings

### 1. Optimal Learning Rate: 5e-3

- **5e-3** with cosine schedule achieves the best validation loss (0.0133)
- **3e-3** is also good but ~10% worse
- **1e-3** is too conservative
- **1e-2** is too aggressive (even with decay)

### 2. Cosine Schedule Outperforms Others

Cosine annealing provides:
- Smooth decay profile
- No hyperparameter tuning (unlike plateau)
- Consistent results across different LRs

### 3. Warmup Matters at Higher LRs

| LR | Recommended Warmup |
|----|-------------------|
| 1e-3 | 1000-5000 (flexible) |
| 3e-3 | 2000 |
| 5e-3 | 3000 |

Higher LR benefits from longer warmup for stability.

### 4. Plateau Scheduler Pitfalls

The "limbo" problem: LR decays too quickly, hitting minimum LR early. Model then makes tiny improvements that reset early stopping patience, leading to wasted training time.

**If using plateau, recommended settings:**
- patience: 10-15 (not 3-5)
- factor: 0.7-0.85 (not 0.5)
- min_lr_ratio: 0.01-0.05

### 5. Validation Loss vs Success Rate Correlation

| Val Loss Range | Expected Success Rate |
|----------------|----------------------|
| 0.013-0.015 | 93%+ |
| 0.015-0.020 | 88-93% |
| 0.020-0.025 | 85-90% |
| 0.025+ | <85% |

## Reproduction

### Run a specific config:
```bash
./src/navigation/imitation/forest/experiments/lr_experiment/run_experiments.sh lr_5e3_cosine_w3k
```

### Run all experiments:
```bash
./src/navigation/imitation/forest/experiments/lr_experiment/run_experiments.sh
```

### Evaluate a trained model:
```bash
python src/navigation/imitation/forest/eval_forest_student.py \
  --student-checkpoint data/navigation/imitation/training/forest_trajectory/a_star/lr_experiment/bc_trajectory_training_TIMESTAMP/checkpoints/best \
  --locomotion-checkpoint example_data/locomotion/Go1JoystickFlatTerrain_20251013_204628/training/checkpoints/000100270080 \
  --trajectory-mode \
  --horizon 10 \
  --parallel \
  --batch-size 100 \
  --num-episodes 300
```

## Config Files

All configs are in `configs/` directory:
- `lr_5e3_cosine_w3k.yaml` - **Recommended**
- `lr_3e3_cosine_w2k.yaml` - Good alternative
- `lr_1e3_cosine_w1k.yaml`
- `lr_1e3_cosine_w5k.yaml`
- `lr_1e2_cosine_w1k.yaml`
- `lr_3e3_constant.yaml`
- `lr_1e2_constant.yaml`
- `lr_3e3_plateau_p10_f07.yaml`
- `lr_3e3_plateau_p3_f05.yaml`
- `lr_1e3_plateau_p5_f05.yaml`
- `lr_1e2_plateau_p15_f085.yaml`

## Training Output

Results are saved to:
```
data/navigation/imitation/training/forest_trajectory/a_star/lr_experiment/
```

Each run creates a timestamped directory with:
- `checkpoints/best/` - Best model checkpoint
- `training_summary.json` - Full training metrics
- `training_progress.png` - Loss curves
