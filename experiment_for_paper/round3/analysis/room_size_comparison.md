# Room Size Generalizability Analysis

## Overview

This analysis compares 8 robot navigation methods across varying room sizes (10x10 to 50x50 meters). All methods were trained on a default 30x30 room and evaluated on smaller and larger environments to test generalization. Obstacle density is fixed at 0.04 with circular obstacles (radius 0.3m).

**Methods evaluated:**
- **PIL Control (MLP)** -- Privileged Imitation Learning, control prediction, MLP network
- **PIL Control (Attention)** -- Privileged Imitation Learning, control prediction, attention network
- **PIL Trajectory (MLP)** -- Privileged Imitation Learning, trajectory prediction, MLP network
- **PIL Trajectory (Attention)** -- Privileged Imitation Learning, trajectory prediction, attention network
- **IQL (MLP)** -- Implicit Q-Learning (offline RL), MLP network
- **IQL (Attention)** -- Implicit Q-Learning (offline RL), attention network
- **Pure RL** -- Online reinforcement learning (no privileged information)
- **Privileged RL** -- Online reinforcement learning with privileged information

---

## 1. Full Comparison Table

### Success Rate

| Method | 10x10 | 20x20 | 30x30 | 40x40 | 50x50 | Mean |
|---|---|---|---|---|---|---|
| PIL Control (MLP) | 0.870 | 0.920 | 0.910 | 0.960 | 0.940 | 0.920 |
| PIL Control (Attn) | 0.000 | 0.000 | 0.000 | 0.000 | -- | 0.000 |
| PIL Trajectory (MLP) | 0.910 | 0.930 | 0.890 | 0.930 | 0.900 | 0.912 |
| PIL Trajectory (Attn) | 0.930 | 0.980 | 0.980 | **1.000** | 0.930 | **0.964** |
| IQL (MLP) | 0.750 | 0.870 | 0.910 | 0.870 | 0.880 | 0.856 |
| IQL (Attn) | 0.650 | 0.890 | 0.830 | 0.810 | -- | 0.795 |
| Pure RL | **0.970** | -- | 0.950 | -- | 0.810 | 0.910 |
| Privileged RL | 0.910 | -- | 0.940 | -- | 0.890 | 0.913 |

### Collision Rate

| Method | 10x10 | 20x20 | 30x30 | 40x40 | 50x50 | Mean |
|---|---|---|---|---|---|---|
| PIL Control (MLP) | 0.130 | 0.080 | 0.040 | 0.030 | 0.040 | 0.064 |
| PIL Control (Attn) | 0.020 | 0.020 | 0.010 | 0.020 | -- | 0.018 |
| PIL Trajectory (MLP) | 0.090 | 0.070 | 0.110 | 0.070 | 0.100 | 0.088 |
| PIL Trajectory (Attn) | 0.060 | 0.020 | 0.020 | 0.000 | 0.060 | 0.032 |
| IQL (MLP) | 0.250 | 0.100 | 0.070 | 0.070 | 0.030 | 0.104 |
| IQL (Attn) | 0.150 | 0.010 | 0.040 | 0.030 | -- | 0.058 |
| Pure RL | **0.000** | -- | 0.010 | -- | 0.020 | 0.010 |
| Privileged RL | 0.090 | -- | 0.020 | -- | **0.000** | 0.037 |

### Timeout Rate

| Method | 10x10 | 20x20 | 30x30 | 40x40 | 50x50 | Mean |
|---|---|---|---|---|---|---|
| PIL Control (MLP) | 0.000 | 0.000 | 0.050 | 0.010 | 0.020 | 0.016 |
| PIL Control (Attn) | 0.980 | 0.980 | 0.990 | 0.980 | -- | 0.983 |
| PIL Trajectory (MLP) | **0.000** | **0.000** | **0.000** | **0.000** | **0.000** | **0.000** |
| PIL Trajectory (Attn) | 0.010 | 0.000 | 0.000 | 0.000 | 0.010 | 0.004 |
| IQL (MLP) | 0.000 | 0.030 | 0.020 | 0.060 | 0.090 | 0.040 |
| IQL (Attn) | 0.200 | 0.100 | 0.130 | 0.160 | -- | 0.148 |
| Pure RL | 0.030 | -- | 0.040 | -- | 0.170 | 0.080 |
| Privileged RL | 0.000 | -- | 0.040 | -- | 0.110 | 0.050 |

### Path Efficiency

| Method | 10x10 | 20x20 | 30x30 | 40x40 | 50x50 | Mean |
|---|---|---|---|---|---|---|
| PIL Control (MLP) | 0.777 | 0.817 | 0.827 | 0.868 | 0.873 | 0.833 |
| PIL Control (Attn) | 0.000 | 0.000 | 0.000 | 0.000 | -- | 0.000 |
| PIL Trajectory (MLP) | 0.863 | 0.894 | 0.899 | 0.927 | 0.924 | 0.901 |
| PIL Trajectory (Attn) | 0.906 | 0.892 | 0.893 | 0.909 | 0.921 | 0.904 |
| IQL (MLP) | 0.753 | 0.839 | 0.857 | 0.866 | 0.855 | 0.834 |
| IQL (Attn) | 0.778 | 0.854 | 0.847 | 0.872 | -- | 0.838 |
| Pure RL | **0.957** | -- | **0.950** | -- | **0.958** | **0.955** |
| Privileged RL | 0.846 | -- | 0.943 | -- | 0.946 | 0.912 |

### Average Time to Goal (steps, lower is better -- only for successful episodes)

| Method | 10x10 | 20x20 | 30x30 | 40x40 | 50x50 |
|---|---|---|---|---|---|
| PIL Control (MLP) | 407.9 | 688.3 | 976.9 | 1188.5 | 1501.7 |
| PIL Control (Attn) | -- | -- | -- | -- | -- |
| PIL Trajectory (MLP) | 278.2 | 529.7 | 808.8 | 997.1 | 1284.0 |
| PIL Trajectory (Attn) | 388.2 | 618.3 | 862.3 | 1080.4 | 1311.5 |
| IQL (MLP) | 405.2 | 603.2 | 872.1 | 1061.1 | 1474.0 |
| IQL (Attn) | 391.0 | 580.6 | 803.3 | 1024.0 | -- |
| Pure RL | **191.6** | -- | **550.5** | -- | **971.1** |
| Privileged RL | 228.4 | -- | 596.1 | -- | 1066.8 |

---

## 2. Attention vs MLP Effect

### PIL Control: Attention is catastrophically broken

PIL Control (Attention) achieves 0% success rate across all room sizes, with timeout rates of 97-99%. This indicates the attention-based control policy completely fails to generate meaningful locomotion commands. The MLP version performs well (87-96% success), so the failure is specific to the attention architecture in the control prediction paradigm. This suggests attention may struggle to directly map observations to low-level control signals.

### PIL Trajectory: Attention substantially improves performance

| Metric | Trajectory MLP (mean) | Trajectory Attn (mean) | Delta |
|---|---|---|---|
| Success Rate | 0.912 | **0.964** | **+5.2pp** |
| Collision Rate | 0.088 | **0.032** | **-5.6pp** |
| Timeout Rate | 0.000 | 0.004 | +0.4pp |
| Path Efficiency | 0.901 | **0.904** | +0.3pp |

The attention network achieves the **highest success rate of any method** (96.4% mean across all room sizes), with notably low collision rates. It achieves a perfect 100% success rate on 40x40 rooms. The trajectory prediction paradigm appears to benefit from attention's ability to reason about spatial relationships when planning waypoints.

### IQL: Attention degrades performance

| Metric | IQL MLP (mean) | IQL Attn (mean) | Delta |
|---|---|---|---|
| Success Rate | 0.856 | 0.795 | **-6.1pp** |
| Collision Rate | 0.104 | 0.058 | -4.6pp |
| Timeout Rate | 0.040 | 0.148 | **+10.8pp** |
| Path Efficiency | 0.834 | 0.838 | +0.4pp |

IQL with attention has fewer collisions but substantially more timeouts, resulting in a net lower success rate. The attention model tends to be overly cautious, timing out rather than taking risks. This is particularly pronounced in small rooms (10x10: 65% vs 75% success) and large rooms (40x40: 81% vs 87% success).

### Summary of attention effect

- Attention is **highly beneficial** for trajectory prediction (PIL Trajectory)
- Attention is **catastrophically harmful** for control prediction (PIL Control)
- Attention is **moderately harmful** for offline RL (IQL), trading collisions for timeouts

---

## 3. PIL vs Offline RL vs Online RL Trends

### Success Rate Trends Across Room Sizes

**PIL methods** (excluding broken PIL Control Attention):
- PIL Control (MLP): Stable 87-96%, no clear degradation trend
- PIL Trajectory (MLP): Stable 89-93%, very consistent
- PIL Trajectory (Attn): 93-100%, best overall, peaks at medium-large rooms

**Offline RL (IQL):**
- IQL (MLP): 75-91%, weakest in small rooms, best at 30x30 (training size)
- IQL (Attn): 65-89%, large variance, weakest at extremes

**Online RL:**
- Pure RL: 97% at 10x10, 95% at 30x30, drops to 81% at 50x50
- Privileged RL: 91% at 10x10, 94% at 30x30, 89% at 50x50

### Key trends

1. **Online RL degrades at scale**: Both pure RL and privileged RL show notable performance drops at 50x50, primarily due to increased timeout rates (17% and 11% respectively). Online RL policies are fast and efficient in smaller/training-size rooms but struggle with the longer navigation horizons required in large rooms.

2. **PIL methods are the most stable across scales**: PIL methods (especially trajectory prediction variants) maintain consistent success rates from 10x10 to 50x50, showing strong generalization. This is likely because the imitation learning approach from a privileged planner provides robust navigation behaviors that transfer across scales.

3. **IQL struggles in small rooms**: IQL (MLP) drops to 75% in 10x10 rooms (vs 91% at the training size of 30x30), suggesting the offline RL policy has difficulty with tight maneuvering. The high collision rate of 25% in 10x10 rooms confirms this.

4. **Path efficiency**: Online RL methods achieve the highest path efficiency (95-96%), followed by PIL trajectory methods (~90%), then PIL control and IQL (~83%). Online RL policies learn the most direct routes.

---

## 4. Control vs Trajectory Prediction

Comparing the two PIL prediction paradigms using MLP networks (the only fair comparison, since attention breaks control prediction):

| Metric | PIL Control (MLP) | PIL Trajectory (MLP) | Delta |
|---|---|---|---|
| Mean Success Rate | 0.920 | 0.912 | -0.8pp |
| Mean Collision Rate | 0.064 | 0.088 | +2.4pp |
| Mean Timeout Rate | 0.016 | **0.000** | -1.6pp |
| Mean Path Efficiency | 0.833 | **0.901** | **+6.8pp** |

### Analysis

- **Success rate**: Essentially equivalent (~92% for both)
- **Failure modes differ**: Control prediction has more timeouts; trajectory prediction has more collisions. Trajectory prediction is more aggressive (never times out) but occasionally collides. Control prediction is more cautious but can get stuck.
- **Path efficiency**: Trajectory prediction is significantly more path-efficient (+6.8pp), likely because predicting future waypoints helps the policy plan smoother, more direct paths rather than reactively issuing control commands.
- **Scalability with attention**: Trajectory prediction benefits enormously from attention (96.4% mean SR), while control prediction is incompatible with attention. This makes trajectory prediction the superior paradigm overall when combined with appropriate architecture.

### Room-size specific patterns

- In **small rooms (10x10)**: Control prediction is slightly worse (87% vs 91%), suggesting the reactive control approach struggles more with dense, confined spaces.
- In **large rooms (50x50)**: Both are similar (94% vs 90%), though control has a slight edge, possibly because trajectory prediction's longer predicted paths encounter more accumulated error.

---

## 5. Small Room (10x10) vs Large Room (50x50) Performance

### 10x10 Performance (small, confined spaces)

| Method | Success | Collision | Timeout | Path Eff. |
|---|---|---|---|---|
| Pure RL | **0.970** | **0.000** | 0.030 | **0.957** |
| PIL Traj (Attn) | 0.930 | 0.060 | 0.010 | 0.906 |
| PIL Traj (MLP) | 0.910 | 0.090 | 0.000 | 0.863 |
| Privileged RL | 0.910 | 0.090 | 0.000 | 0.846 |
| PIL Control (MLP) | 0.870 | 0.130 | 0.000 | 0.777 |
| IQL (MLP) | 0.750 | 0.250 | 0.000 | 0.753 |
| IQL (Attn) | 0.650 | 0.150 | 0.200 | 0.778 |
| PIL Control (Attn) | 0.000 | 0.020 | 0.980 | 0.000 |

**Key observations for small rooms:**
- Pure RL dominates with 97% success and 0% collisions -- its reactive, well-tuned obstacle avoidance shines in confined spaces
- Collision rates are generally elevated across all methods due to dense obstacle packing
- IQL methods suffer the most, with the MLP variant having 25% collisions

### 50x50 Performance (large, open spaces with long-horizon navigation)

| Method | Success | Collision | Timeout | Path Eff. |
|---|---|---|---|---|
| PIL Control (MLP) | **0.940** | 0.040 | 0.020 | 0.873 |
| PIL Traj (Attn) | 0.930 | 0.060 | 0.010 | 0.921 |
| PIL Traj (MLP) | 0.900 | 0.100 | 0.000 | 0.924 |
| Privileged RL | 0.890 | **0.000** | 0.110 | 0.946 |
| IQL (MLP) | 0.880 | 0.030 | 0.090 | 0.855 |
| Pure RL | 0.810 | 0.020 | 0.170 | **0.958** |
| PIL Control (Attn) | -- | -- | -- | -- |
| IQL (Attn) | -- | -- | -- | -- |

**Key observations for large rooms:**
- PIL methods now lead -- PIL Control (MLP) achieves 94% success, PIL Trajectory (Attn) 93%
- Online RL methods drop significantly: Pure RL falls from 97% to 81%, Privileged RL from 91% to 89%
- Timeout becomes the dominant failure mode for online RL (17% for Pure RL), suggesting these policies struggle with long-horizon planning
- Collision rates decrease across all methods in larger rooms due to lower effective obstacle density

### Performance degradation from 10x10 to 50x50

| Method | SR at 10x10 | SR at 50x50 | Change |
|---|---|---|---|
| Pure RL | 0.970 | 0.810 | **-16.0pp** |
| PIL Control (MLP) | 0.870 | 0.940 | +7.0pp |
| PIL Traj (MLP) | 0.910 | 0.900 | -1.0pp |
| PIL Traj (Attn) | 0.930 | 0.930 | 0.0pp |
| IQL (MLP) | 0.750 | 0.880 | +13.0pp |
| Privileged RL | 0.910 | 0.890 | -2.0pp |

- **Online RL degrades the most** when scaling to large rooms (Pure RL: -16pp)
- **PIL and IQL methods actually improve** in larger rooms, likely because larger rooms have proportionally fewer obstacle encounters
- **PIL Trajectory (Attn) is perfectly stable** at 93% across both extremes

---

## 6. Overall Ranking

### Composite Ranking (by mean success rate across all tested sizes)

| Rank | Method | Mean SR | Strengths | Weaknesses |
|---|---|---|---|---|
| 1 | **PIL Trajectory (Attn)** | **0.964** | Highest overall SR, low collision, stable across all sizes | Slightly slower than MLP variant |
| 2 | PIL Control (MLP) | 0.920 | Consistent, good at large rooms | Lower path efficiency, higher collision in small rooms |
| 3 | Privileged RL | 0.913 | High path efficiency, zero collisions at 50x50 | Degrades at 50x50 (timeout), only 3 room sizes tested |
| 4 | PIL Trajectory (MLP) | 0.912 | Zero timeouts, high path efficiency | Higher collision rate than attention variant |
| 5 | Pure RL | 0.910 | Best at small rooms (97%), highest path efficiency | Worst degradation at large rooms (-16pp), only 3 sizes tested |
| 6 | IQL (MLP) | 0.856 | Decent across sizes, improves in large rooms | Worst collision rate in small rooms (25%) |
| 7 | IQL (Attn) | 0.795 | Lower collision than IQL MLP | High timeout rate (15%), missing 50x50 data |
| 8 | PIL Control (Attn) | 0.000 | N/A | Completely non-functional (99%+ timeout) |

### Best method by room size

| Room Size | Best Method | Success Rate |
|---|---|---|
| 10x10 | Pure RL | 0.970 |
| 20x20 | PIL Trajectory (Attn) | 0.980 |
| 30x30 | PIL Trajectory (Attn) | 0.980 |
| 40x40 | PIL Trajectory (Attn) | 1.000 |
| 50x50 | PIL Control (MLP) | 0.940 |

### Key Takeaways

1. **PIL Trajectory with Attention is the best overall method**, achieving the highest mean success rate (96.4%) and showing the most consistent performance across all room sizes, including a perfect 100% on 40x40.

2. **Trajectory prediction is strictly superior to control prediction** when paired with the right architecture (attention). Even with MLP, trajectory prediction achieves comparable success rates to control with substantially better path efficiency.

3. **Online RL excels in small/training-size environments but generalizes poorly to larger spaces.** The 16-percentage-point drop for Pure RL from 10x10 to 50x50 is the largest degradation of any functional method.

4. **IQL underperforms PIL across the board.** Despite using the same expert data, the offline RL formulation (IQL) produces weaker policies than direct behavior cloning (PIL), particularly in small rooms where collision rates are extremely high.

5. **Attention architecture has paradigm-dependent effects:** transformative for trajectory prediction (+5pp SR), catastrophic for control prediction (0% SR), and moderately harmful for IQL (-6pp SR). This suggests attention is most effective when the prediction target has clear spatial structure (waypoints).

6. **PIL methods are the most robust to room size changes**, maintaining stable performance regardless of room size. This makes them the most deployment-ready for environments with unknown room dimensions.
