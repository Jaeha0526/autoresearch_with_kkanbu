# Obstacle Density Generalizability Analysis

## Overview

This analysis compares 8 navigation methods across 5 obstacle density levels (intensity):
- **0.01** (sparse), **0.02** (low), **0.04** (training density), **0.08** (high), **0.16** (extreme)

All evaluations use a 30x30 room, 3000-step episodes, 100 episodes (10 envs x 10 episodes/env), seed=2024.

### Methods

| Category | Method | Policy Type | Network |
|----------|--------|------------|---------|
| Imitation Learning (Control) | PIL Control | velocity | MLP |
| Imitation Learning (Control) | PIL Control Attention | velocity | Attention |
| Imitation Learning (Trajectory) | PIL Trajectory | trajectory | MLP |
| Imitation Learning (Trajectory) | PIL Trajectory Attention | trajectory | Attention |
| Offline RL | IQL | velocity | MLP |
| Offline RL | IQL Attention | velocity | Attention |
| Online RL | Pure RL | velocity | MLP |
| Online RL | Privileged RL | velocity | MLP |

---

## 1. Full Comparison Table

### Success Rate

| Intensity | PIL Ctrl | PIL Ctrl Attn | PIL Traj | PIL Traj Attn | IQL | IQL Attn | Pure RL | Priv RL |
|-----------|----------|---------------|----------|---------------|-----|----------|---------|---------|
| 0.01 | 0.98 | 0.00 | 0.95 | **0.99** | 0.96 | 0.90 | 0.79 | 0.78 |
| 0.02 | 0.95 | 0.00 | 0.95 | **0.98** | **0.99** | 0.88 | 0.78 | 0.80 |
| **0.04** | 0.94 | 0.00 | 0.88 | **0.95** | 0.89 | 0.84 | 0.81 | **0.85** |
| 0.08 | 0.73 | 0.00 | 0.78 | **0.81** | 0.69 | 0.64 | 0.71 | 0.74 |
| 0.16 | 0.32 | 0.00 | 0.45 | 0.30 | 0.30 | **0.41** | **0.61** | 0.56 |

### Collision Rate

| Intensity | PIL Ctrl | PIL Ctrl Attn | PIL Traj | PIL Traj Attn | IQL | IQL Attn | Pure RL | Priv RL |
|-----------|----------|---------------|----------|---------------|-----|----------|---------|---------|
| 0.01 | 0.02 | 0.00 | 0.05 | **0.01** | **0.00** | **0.01** | **0.01** | **0.01** |
| 0.02 | 0.02 | 0.00 | 0.05 | 0.02 | **0.00** | **0.01** | **0.01** | **0.01** |
| **0.04** | 0.04 | 0.00 | 0.12 | 0.05 | 0.08 | **0.03** | **0.02** | **0.02** |
| 0.08 | 0.14 | 0.03 | 0.22 | 0.19 | 0.19 | **0.07** | **0.12** | **0.11** |
| 0.16 | 0.51 | 0.07 | 0.55 | 0.68 | 0.60 | **0.14** | **0.17** | 0.28 |

### Timeout Rate

| Intensity | PIL Ctrl | PIL Ctrl Attn | PIL Traj | PIL Traj Attn | IQL | IQL Attn | Pure RL | Priv RL |
|-----------|----------|---------------|----------|---------------|-----|----------|---------|---------|
| 0.01 | 0.00 | 1.00 | 0.00 | 0.00 | 0.04 | 0.09 | 0.20 | 0.21 |
| 0.02 | 0.03 | 1.00 | 0.00 | 0.00 | 0.01 | 0.11 | 0.21 | 0.19 |
| **0.04** | 0.02 | 1.00 | 0.00 | 0.00 | 0.03 | 0.13 | 0.17 | 0.13 |
| 0.08 | 0.13 | 0.97 | 0.00 | 0.00 | 0.12 | 0.29 | 0.17 | 0.15 |
| 0.16 | 0.17 | 0.93 | 0.00 | 0.02 | 0.10 | 0.45 | 0.22 | 0.16 |

### Fall Rate

| Intensity | PIL Ctrl | PIL Ctrl Attn | PIL Traj | PIL Traj Attn | IQL | IQL Attn | Pure RL | Priv RL |
|-----------|----------|---------------|----------|---------------|-----|----------|---------|---------|
| 0.01 | 0.00 | 0.00 | 0.00 | 0.00 | 0.01 | 0.00 | 0.17 | 0.20 |
| 0.02 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.15 | 0.16 |
| **0.04** | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.07 | 0.05 |
| 0.08 | 0.00 | 0.00 | 0.00 | 0.00 | 0.01 | 0.00 | 0.04 | 0.02 |
| 0.16 | 0.00 | 0.00 | 0.00 | 0.00 | 0.01 | 0.00 | 0.04 | 0.01 |

### Path Efficiency (mean)

| Intensity | PIL Ctrl | PIL Ctrl Attn | PIL Traj | PIL Traj Attn | IQL | IQL Attn | Pure RL | Priv RL |
|-----------|----------|---------------|----------|---------------|-----|----------|---------|---------|
| 0.01 | 0.903 | 0.000 | **0.944** | 0.935 | 0.906 | 0.921 | **0.974** | 0.967 |
| 0.02 | 0.901 | 0.000 | **0.941** | 0.930 | 0.895 | 0.911 | **0.969** | 0.959 |
| **0.04** | 0.831 | 0.000 | **0.908** | 0.888 | 0.854 | 0.856 | **0.957** | 0.942 |
| 0.08 | 0.693 | 0.000 | **0.805** | 0.780 | 0.773 | 0.787 | **0.931** | 0.923 |
| 0.16 | 0.638 | 0.000 | **0.774** | 0.740 | 0.730 | 0.701 | **0.917** | 0.903 |

### Command Smoothness (lower is smoother)

| Intensity | PIL Ctrl | PIL Ctrl Attn | PIL Traj | PIL Traj Attn | IQL | IQL Attn | Pure RL | Priv RL |
|-----------|----------|---------------|----------|---------------|-----|----------|---------|---------|
| 0.01 | 0.012 | 0.000 | 0.010 | **0.006** | 0.025 | **0.008** | 0.183 | 0.185 |
| 0.02 | 0.019 | 0.000 | 0.010 | **0.010** | 0.031 | **0.011** | 0.172 | 0.175 |
| **0.04** | 0.028 | 0.000 | 0.021 | **0.018** | 0.047 | **0.016** | 0.159 | 0.160 |
| 0.08 | 0.056 | 0.000 | 0.039 | **0.036** | 0.080 | **0.023** | 0.131 | 0.128 |
| 0.16 | 0.078 | 0.000 | 0.054 | 0.061 | 0.071 | **0.028** | 0.135 | 0.138 |

---

## 2. Degradation Analysis

Degradation is measured as the drop in success rate from training density (0.04) to extreme density (0.16).

| Method | SR@0.04 | SR@0.16 | Absolute Drop | Relative Drop (%) |
|--------|---------|---------|---------------|-------------------|
| PIL Control | 0.94 | 0.32 | -0.62 | 66.0% |
| PIL Control Attn | 0.00 | 0.00 | 0.00 | N/A (non-functional) |
| PIL Trajectory | 0.88 | 0.45 | -0.43 | 48.9% |
| PIL Traj Attn | 0.95 | 0.30 | -0.65 | 68.4% |
| IQL | 0.89 | 0.30 | -0.59 | 66.3% |
| IQL Attention | 0.84 | 0.41 | -0.43 | 51.2% |
| **Pure RL** | **0.81** | **0.61** | **-0.20** | **24.7%** |
| **Privileged RL** | **0.85** | **0.56** | **-0.29** | **34.1%** |

### Degradation from sparse (0.01) to extreme (0.16)

| Method | SR@0.01 | SR@0.16 | Absolute Drop | Relative Drop (%) |
|--------|---------|---------|---------------|-------------------|
| PIL Control | 0.98 | 0.32 | -0.66 | 67.3% |
| PIL Control Attn | 0.00 | 0.00 | 0.00 | N/A |
| PIL Trajectory | 0.95 | 0.45 | -0.50 | 52.6% |
| PIL Traj Attn | 0.99 | 0.30 | -0.69 | 69.7% |
| IQL | 0.96 | 0.30 | -0.66 | 68.8% |
| IQL Attention | 0.90 | 0.41 | -0.49 | 54.4% |
| **Pure RL** | **0.79** | **0.61** | **-0.18** | **22.8%** |
| **Privileged RL** | **0.78** | **0.56** | **-0.22** | **28.2%** |

**Key finding:** Online RL methods (Pure RL and Privileged RL) are by far the most robust to density changes, with only 20-34% relative degradation compared to 49-70% for IL/offline RL methods.

---

## 3. Robustness Rankings

### At Training Density (0.04)

| Rank | Method | Success Rate |
|------|--------|-------------|
| 1 | PIL Trajectory Attention | 0.95 |
| 2 | PIL Control | 0.94 |
| 3 | IQL | 0.89 |
| 4 | PIL Trajectory | 0.88 |
| 5 | Privileged RL | 0.85 |
| 6 | IQL Attention | 0.84 |
| 7 | Pure RL | 0.81 |
| 8 | PIL Control Attention | 0.00 |

### At Extreme Density (0.16)

| Rank | Method | Success Rate |
|------|--------|-------------|
| 1 | **Pure RL** | **0.61** |
| 2 | **Privileged RL** | **0.56** |
| 3 | PIL Trajectory | 0.45 |
| 4 | IQL Attention | 0.41 |
| 5 | PIL Control | 0.32 |
| 6 | IQL | 0.30 |
| 6 | PIL Trajectory Attention | 0.30 |
| 8 | PIL Control Attention | 0.00 |

### Overall Robustness (average SR across all 5 densities)

| Rank | Method | Avg SR | Std |
|------|--------|--------|-----|
| 1 | PIL Trajectory Attention | 0.806 | 0.283 |
| 2 | PIL Control | 0.784 | 0.275 |
| 3 | PIL Trajectory | 0.802 | 0.211 |
| 4 | Pure RL | 0.740 | 0.082 |
| 5 | Privileged RL | 0.746 | 0.107 |
| 6 | IQL | 0.766 | 0.289 |
| 7 | IQL Attention | 0.734 | 0.193 |
| 8 | PIL Control Attention | 0.000 | 0.000 |

### Robustness Score (SR@0.16 / SR@0.04, higher = more robust to density increase)

| Rank | Method | Robustness Ratio |
|------|--------|-----------------|
| 1 | **Pure RL** | **0.75** |
| 2 | **Privileged RL** | **0.66** |
| 3 | PIL Trajectory | 0.51 |
| 4 | IQL Attention | 0.49 |
| 5 | PIL Control | 0.34 |
| 6 | PIL Trajectory Attention | 0.32 |
| 7 | IQL | 0.34 |
| 8 | PIL Control Attention | N/A |

---

## 4. Attention vs MLP Effect

### PIL Control: MLP vs Attention
| Intensity | MLP (PIL Ctrl) | Attention (PIL Ctrl Attn) | Delta |
|-----------|---------------|--------------------------|-------|
| 0.01 | 0.98 | 0.00 | -0.98 |
| 0.02 | 0.95 | 0.00 | -0.95 |
| 0.04 | 0.94 | 0.00 | -0.94 |
| 0.08 | 0.73 | 0.00 | -0.73 |
| 0.16 | 0.32 | 0.00 | -0.32 |

**Verdict:** Attention is catastrophically worse for the control policy. The attention-based control policy produces 0% success across all densities (100% timeout), indicating a completely non-functional policy. The MLP control policy works well at low densities but degrades significantly.

### PIL Trajectory: MLP vs Attention
| Intensity | MLP (PIL Traj) | Attention (PIL Traj Attn) | Delta |
|-----------|---------------|--------------------------|-------|
| 0.01 | 0.95 | **0.99** | +0.04 |
| 0.02 | 0.95 | **0.98** | +0.03 |
| 0.04 | 0.88 | **0.95** | +0.07 |
| 0.08 | 0.78 | **0.81** | +0.03 |
| 0.16 | **0.45** | 0.30 | -0.15 |

**Verdict:** For trajectory policies, attention provides a clear advantage at low-to-moderate densities (up to +7% at training density), but performs worse at extreme density (0.16). The attention model has a higher peak but steeper degradation curve. The MLP trajectory policy is more robust at extreme densities.

### IQL: MLP vs Attention
| Intensity | MLP (IQL) | Attention (IQL Attn) | Delta |
|-----------|----------|---------------------|-------|
| 0.01 | **0.96** | 0.90 | -0.06 |
| 0.02 | **0.99** | 0.88 | -0.11 |
| 0.04 | **0.89** | 0.84 | -0.05 |
| 0.08 | **0.69** | 0.64 | -0.05 |
| 0.16 | 0.30 | **0.41** | +0.11 |

**Verdict:** IQL MLP outperforms IQL Attention at all densities except 0.16, where the attention model is notably better (+11%). The IQL Attention model trades peak performance for robustness: lower ceiling but more graceful degradation. This is the opposite pattern from PIL Trajectory, where attention helped the peak but hurt robustness.

### Collision Rate Comparison (Attention vs MLP)
A notable finding is that IQL Attention has dramatically lower collision rates than IQL MLP:
- At 0.16: IQL Attn 0.14 vs IQL MLP 0.60 (4.3x lower)
- At 0.08: IQL Attn 0.07 vs IQL MLP 0.19 (2.7x lower)

IQL Attention compensates by having more timeouts instead of collisions, suggesting the attention mechanism makes the agent more cautious/conservative.

---

## 5. IL vs Offline RL vs Online RL Comparison

### Imitation Learning (best IL methods: PIL Control MLP, PIL Trajectory Attention)

| Intensity | Best IL SR | Method |
|-----------|-----------|--------|
| 0.01 | 0.99 | PIL Traj Attn |
| 0.02 | 0.98 | PIL Traj Attn |
| 0.04 | 0.95 | PIL Traj Attn |
| 0.08 | 0.81 | PIL Traj Attn |
| 0.16 | 0.45 | PIL Trajectory |

### Offline RL (best: IQL MLP at low density, IQL Attn at high density)

| Intensity | Best Offline RL SR | Method |
|-----------|-------------------|--------|
| 0.01 | 0.96 | IQL |
| 0.02 | 0.99 | IQL |
| 0.04 | 0.89 | IQL |
| 0.08 | 0.69 | IQL |
| 0.16 | 0.41 | IQL Attn |

### Online RL (best: Pure RL or Privileged RL)

| Intensity | Best Online RL SR | Method |
|-----------|------------------|--------|
| 0.01 | 0.79 | Pure RL |
| 0.02 | 0.80 | Privileged RL |
| 0.04 | 0.85 | Privileged RL |
| 0.08 | 0.74 | Privileged RL |
| 0.16 | 0.61 | Pure RL |

### Summary Comparison

| Paradigm | Best SR@0.04 | Best SR@0.16 | Robustness Ratio | Primary Failure Mode |
|----------|-------------|-------------|-------------------|---------------------|
| **IL** | **0.95** | 0.45 | 0.47 | Collision |
| Offline RL | 0.89 | 0.41 | 0.46 | Collision + Timeout |
| **Online RL** | 0.85 | **0.61** | **0.72** | Fall + Timeout |

**Key findings:**
1. **IL achieves the highest peak performance** at training and below-training densities, with PIL Trajectory Attention reaching 95-99% success.
2. **Online RL is the most robust** to density increases. Despite having lower peak performance (max 85% at training density), it degrades the least (only ~25-34% relative drop to 0.16).
3. **Offline RL falls between IL and online RL** in both peak performance and robustness, though IQL Attention shows interesting robustness properties.
4. **Failure modes differ fundamentally:**
   - IL methods fail primarily through collisions (the agent tries to reach the goal but hits obstacles)
   - Online RL methods fail through falls (unstable locomotion) and timeouts (conservative behavior), with very low collision rates even at high densities
   - Offline RL methods show a mix of collision and timeout failures

---

## 6. Collision vs Timeout Failure Mode Analysis

### Collision Rate Trends

As density increases from 0.04 to 0.16:

| Method | CR@0.04 | CR@0.16 | CR Increase |
|--------|---------|---------|-------------|
| PIL Control | 0.04 | 0.51 | +0.47 |
| PIL Trajectory | 0.12 | 0.55 | +0.43 |
| PIL Traj Attn | 0.05 | 0.68 | +0.63 |
| IQL | 0.08 | 0.60 | +0.52 |
| IQL Attention | 0.03 | 0.14 | +0.11 |
| Pure RL | 0.02 | 0.17 | +0.15 |
| Privileged RL | 0.02 | 0.28 | +0.26 |

**Collision-resistant methods (CR@0.16 < 0.30):** IQL Attention (0.14), Pure RL (0.17), Privileged RL (0.28)

**Collision-prone methods (CR@0.16 > 0.50):** PIL Trajectory Attention (0.68), IQL MLP (0.60), PIL Trajectory (0.55), PIL Control (0.51)

### Timeout Rate Trends

| Method | TR@0.04 | TR@0.16 | TR Increase |
|--------|---------|---------|-------------|
| PIL Control | 0.02 | 0.17 | +0.15 |
| PIL Trajectory | 0.00 | 0.00 | +0.00 |
| PIL Traj Attn | 0.00 | 0.02 | +0.02 |
| IQL | 0.03 | 0.10 | +0.07 |
| IQL Attention | 0.13 | 0.45 | +0.32 |
| Pure RL | 0.17 | 0.22 | +0.05 |
| Privileged RL | 0.13 | 0.16 | +0.03 |

**Timeout-prone methods:** IQL Attention (0.45 at 0.16), Pure RL (~0.20 consistently), Privileged RL (~0.16 consistently), PIL Control Attention (0.93+ always)

### Fall Rate Analysis

Falls are exclusively an issue for online RL methods:

| Method | FR@0.01 | FR@0.04 | FR@0.16 |
|--------|---------|---------|---------|
| Pure RL | 0.17 | 0.07 | 0.04 |
| Privileged RL | 0.20 | 0.05 | 0.01 |
| All others | 0.00 | 0.00 | 0.00 |

Interestingly, fall rates for online RL methods **decrease** as density increases. This is likely because at higher densities, the robot moves more slowly and cautiously, reducing fall risk. At low densities in open space, the robot may attempt more aggressive maneuvers.

### Failure Mode Summary

| Method | Primary Failure at 0.16 | Secondary Failure |
|--------|------------------------|-------------------|
| PIL Control | Collision (51%) | Timeout (17%) |
| PIL Control Attn | Timeout (93%) | Collision (7%) |
| PIL Trajectory | Collision (55%) | -- |
| PIL Traj Attn | Collision (68%) | Timeout (2%) |
| IQL | Collision (60%) | Timeout (10%) |
| IQL Attention | Timeout (45%) | Collision (14%) |
| Pure RL | Timeout (22%) | Collision (17%) |
| Privileged RL | Collision (28%) | Timeout (16%) |

---

## 7. Additional Observations

### Path Efficiency
Online RL methods consistently achieve the highest path efficiency (0.90-0.97) across all densities, despite lower success rates. This indicates that when online RL agents do reach the goal, they take near-optimal paths. IL and offline RL methods show larger path efficiency drops as density increases.

### Command Smoothness
Online RL methods have significantly higher command variation (0.13-0.18) compared to IL methods (0.006-0.078) and offline RL (0.008-0.080). This reflects the more reactive, high-frequency control strategy of online RL vs the smoother planned trajectories of IL/offline RL. IQL Attention is the smoothest functional method across all densities.

### PIL Control Attention - Complete Failure
PIL Control Attention achieves 0% success at all densities with 93-100% timeouts. This indicates a fundamental training or architecture failure specific to the control + attention combination. The robot simply does not move toward goals. This contrasts sharply with PIL Trajectory Attention which is the best-performing method at low densities.

### Crossover Point
IL/offline RL methods outperform online RL at densities 0.01-0.08, but at 0.16, online RL methods take the lead. The crossover occurs between densities 0.08 and 0.16 for most methods. This suggests different approaches may be optimal depending on the expected operating density:
- **Low-density environments (0.01-0.04):** PIL Trajectory Attention is optimal
- **Medium-density (0.08):** PIL Trajectory Attention still leads, but the gap narrows
- **High-density (0.16):** Pure RL is optimal
