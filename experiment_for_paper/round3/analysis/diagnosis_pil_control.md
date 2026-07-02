# Diagnosis: PIL Control Models (MLP and Attention)

## Executive Summary

**PIL Control MLP** is a strong performer (86-95% success on most conditions) whose primary weakness is high obstacle density (32% at intensity 0.16).

**PIL Control Attention** has 0% success across ALL 18 tested conditions due to a **catastrophic training failure** -- the model never learned and outputs fixed constant commands, causing the robot to spin in place indefinitely.

---

## 1. PIL Control Attention: Complete Failure (0% Success Everywhere)

### 1.1 Root Cause: Training Did Not Converge

The attention model's training completely failed to learn. The evidence is unambiguous:

| Metric | MLP Model | Attention Model |
|--------|-----------|-----------------|
| Best val loss | **0.0112** | **0.7800** (70x worse) |
| Best step | 532,000 | 2,000 (out of 600,000) |
| Actual steps trained | 600,000 | 42,000 (early stopped) |
| Training converged? | Yes | **No** |
| Num parameters | 59,267 | 551,748 (9.3x more) |

**Key observations from training_summary.json:**
- The attention model's validation loss was essentially **flat at 0.78** from step 2,000 through step 42,000
- The val_loss values are identical to 16 decimal places (0.7800048589706421) across all 20 evaluation checkpoints after step 2,000
- This means the model **immediately collapsed to outputting the dataset mean** and never improved
- Early stopping triggered at step 42,000 because no >0.1% improvement was observed for 20 consecutive evaluations
- The training used `lr_schedule: "constant"` at 0.003 with `early_stopping: true`

**Training config mismatch:** The training script (`1_train.sh`) specifies `--learning-rate 1e-3 --lr-schedule cosine --warmup-steps 1000`, but the actual training summary shows `learning_rate: 0.003, lr_schedule: "constant"`. The model was likely trained with different (possibly manually specified) hyperparameters that did not match the script.

### 1.2 Behavioral Evidence: Robot Spins in Place

The command distribution plots confirm the model outputs **fixed constant values**:
- **vx = 0.000** (std: 0.000) -- zero forward velocity
- **vy = -0.480** (std: 0.000) -- constant leftward drift
- **vyaw = -1.440** (std: 0.000) -- constant clockwise rotation

This is consistent with the network outputting a constant bias (the dataset mean action, passed through tanh + scaling). The robot literally spins in place until timeout.

Trajectory plots show:
- No visible trajectory lines (robot stays at start position)
- Initial distance equals final distance in all episodes
- 97-100% timeout rate across all conditions
- Zero command smoothness variation (all values exactly 0.0)

### 1.3 Why Training Failed

Several factors contributed to the training failure:

1. **Model capacity vs. data complexity mismatch**: The attention model has 551,748 parameters (9.3x the MLP's 59,267) but both train on the same dataset. The attention architecture with self-attention over 64 LIDAR beams, positional embeddings, and a large fusion MLP (512-512-256-128) is significantly overparameterized for a behavioral cloning task on 69D observations.

2. **Constant learning rate at 0.003**: Too high for the attention architecture. The MLP used cosine decay with warmup starting at 0.005, which gradually annealed. The attention model used a constant 0.003 with no warmup and no decay -- this likely caused the optimizer to oscillate around the loss surface without converging.

3. **Attention collapse**: The self-attention mechanism over LIDAR beams with learned attention weights likely led to uniform or degenerate attention patterns early in training. With a constant high LR, the model could not escape this local minimum.

4. **Early stopping was too aggressive**: With `patience=20` evaluations at 2000-step intervals, early stopping triggered at step 42,000. The MLP took 532,000 steps to converge. The attention model needed much more training time but was stopped prematurely.

### 1.4 Evidence a Fix Is Possible

A second training run (`bc_training_20260212_065531`, started 2026-02-12) shows the attention architecture **can learn** when properly configured:
- Training progress plot shows loss steadily decreasing from ~0.06 down to ~0.002 over 160,000 steps
- Best val loss at step 158,000 -- loss is in the same order of magnitude as the MLP model
- This confirms the architecture itself is not fundamentally broken; the first training run simply had bad hyperparameters

---

## 2. PIL Control MLP: Strong but Density-Sensitive

### 2.1 Performance Summary

| Test Condition | Success Rate | Timeout Rate | Collision Rate |
|---|---|---|---|
| **Density** | | | |
| intensity 0.01 | **98%** | 0% | 2% |
| intensity 0.02 | **95%** | 3% | 2% |
| intensity 0.04 | **94%** | 2% | 4% |
| intensity 0.08 | 73% | 13% | 14% |
| intensity 0.16 | **32%** | 17% | **51%** |
| **Room Size** | | | |
| 10x10 | 87% | 0% | 13% |
| 20x20 | 92% | 0% | 8% |
| 30x30 | 91% | 5% | 4% |
| 40x40 | **96%** | 1% | 3% |
| 50x50 | **94%** | 2% | 4% |
| **Obstacle Size** | | | |
| radius 0.1 | **86%** | 2% | 12% |
| radius 0.5 | **86%** | 6% | 8% |
| radius 1.0 | 65% | 9% | **26%** |
| **Shape** | | | |
| circle | **95%** | 1% | 4% |
| rectangle | **94%** | 1% | 5% |
| ellipse | **93%** | 2% | 5% |
| mixed | **91%** | 3% | 6% |

### 2.2 Strengths

- **Excellent base performance**: 91-98% success at low-to-moderate densities (0.01-0.04)
- **Room size robust**: 87-96% across all room sizes, with performance actually improving for larger rooms (less wall collision risk)
- **Shape agnostic**: 91-95% across all obstacle shapes -- the MLP generalizes well to unseen shapes
- **Good path efficiency**: 0.83-0.88 across standard conditions
- **Smooth commands**: Low variation in velocity commands indicates stable control

### 2.3 Primary Weakness: High Obstacle Density

The MLP model's performance degrades sharply at high obstacle densities:
- At intensity 0.08: 73% success, 14% collision
- At intensity 0.16: **32% success, 51% collision**

This represents a **66 percentage point drop** from the best density condition. The failure mode is predominantly **collisions** (51% at highest density), not timeouts (17%).

**Behavioral analysis from trajectory plots (intensity 0.16):**
- The robot still moves toward the goal with reasonable heading
- Collisions occur because the robot cannot navigate through dense obstacle fields
- The MLP architecture processes LIDAR as a flat 64D vector, losing spatial structure that attention could potentially exploit
- Some trajectories show the robot getting stuck after initial collision (short paths ending near obstacles)
- A few trajectories show circling behavior, suggesting the robot detects obstacles but cannot find a viable path

### 2.4 Secondary Weakness: Large Obstacles

At circle_radius 1.0, success drops to 65% with 26% collision rate. Large obstacles require wider detours, and the direct velocity control output lacks the planning horizon to navigate around them efficiently. The model's command policy is reactive (based on current observation only), which limits its ability to plan multi-step avoidance maneuvers.

### 2.5 Minor Weakness: Small Room Sizes

In 10x10 rooms, success drops slightly to 87% with 13% collision. The higher wall proximity in small rooms increases collision risk. However, this is a relatively minor issue since the model was trained on 30x30 rooms and still transfers well.

---

## 3. Comparative Analysis: MLP vs. Attention Architecture

### 3.1 Architecture Comparison

| Feature | MLP | Attention |
|---|---|---|
| Architecture | 256-128-64 Dense | Goal(64-64) + LIDAR Attention(4-head, 64D) + Fusion(512-512-256-128) |
| Parameters | 59,267 | 551,748 |
| LIDAR processing | Flat 64D concatenated with goal features | Self-attention over 64 beams with positional encoding |
| Input format | 69D vector (5D goal + 64D LIDAR) | Same 69D, but split into goal branch and LIDAR branch |
| Output | 3D velocity [vx, vy, vyaw] | Same 3D velocity |
| Action scaling | tanh * [0.75, 0.6, 1.2] + [0.75, 0, 0] | Same scaling |

### 3.2 Why the MLP Succeeds Where Attention Fails (in the evaluated runs)

The MLP's simpler architecture is easier to train:
- Fewer parameters means less risk of overfitting or training instability
- Direct end-to-end gradient flow without attention bottlenecks
- Cosine LR schedule with warmup provides better optimization trajectory
- 600,000 steps of training (vs. 42,000 for the failed attention run)

### 3.3 Theoretical Advantages of Attention (Not Yet Realized)

The attention architecture should theoretically handle:
- Spatial LIDAR patterns better (nearby vs. distant obstacles)
- Selective focus on relevant obstacle directions
- Better generalization to novel obstacle configurations

The second training run (bc_training_20260212_065531) suggests these advantages may materialize with proper training. This run shows the attention model converging to comparable loss values as the MLP.

---

## 4. Recommendations

### 4.1 For PIL Control Attention
1. **Use the second training run** (bc_training_20260212_065531) for evaluation -- it shows proper convergence
2. **Fix training hyperparameters**: Use cosine LR schedule with warmup, lower initial LR (~1e-3), and disable early stopping or increase patience significantly
3. **Re-evaluate** with the properly trained attention checkpoint across all generalizability conditions

### 4.2 For PIL Control MLP (High Density)
1. **Data augmentation**: Train on demonstrations from higher density environments (current data is from 30x30 with default density)
2. **Curriculum**: Gradually increase obstacle density during training data collection
3. **Safety margin**: Consider adding a learned safety buffer that increases forward braking sensitivity when LIDAR readings are close
4. **Ensemble or multi-step**: Combine with a trajectory predictor that can plan around dense obstacles

### 4.3 General
- The 0.001 validation_split (0.1%) is very small, making validation loss estimates noisy. Consider using 5-10% for more reliable early stopping signals.
- The command_smoothness metrics being exactly 0.0 for the attention model is a useful diagnostic signal for detecting completely failed models in automated pipelines.

---

## 5. File References

### Training Artifacts
- MLP training: `<repo-root>/experiment_for_paper/round3/pil_control/training/bc_training_20260115_180156/`
- Attention training (FAILED): `<repo-root>/experiment_for_paper/round3/pil_control_attention/training/bc_training_20260208_154702/`
- Attention training (FIXED, in progress): `<repo-root>/experiment_for_paper/round3/pil_control_attention/training/bc_training_20260212_065531/`

### Evaluation Results
- MLP generalizability: `<repo-root>/experiment_for_paper/round3/generalizability/pil_control/`
- Attention generalizability: `<repo-root>/experiment_for_paper/round3/generalizability/pil_control_attention/`

### Key Evidence
- Attention training curve (flat loss): `pil_control_attention/training/bc_training_20260208_154702/training_progress.png`
- Attention constant commands: `pil_control_attention/density/intensity_0_01/plots/command_distributions.png`
- MLP high-density collisions: `pil_control/density/intensity_0_16/plots/trajectories.png`
- Training script: `experiment_for_paper/round3/scripts/pil_control_attention/1_train.sh`
