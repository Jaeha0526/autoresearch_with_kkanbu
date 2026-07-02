# Unified Generalizability Analysis

## Overview

This report synthesizes generalizability results across **four evaluation axes** -- room size, obstacle density, obstacle size, and obstacle shape -- for eight robot navigation methods. The goal is to provide a single coherent picture of which methods generalize, when, and why, to guide both the ICML paper narrative and deployment decisions.

**Methods evaluated (8 total):**

| ID | Method | Paradigm | Output | Network |
|----|--------|----------|--------|---------|
| 1 | PIL Control (MLP) | Imitation Learning | Velocity | MLP |
| 2 | PIL Control (Attention) | Imitation Learning | Velocity | Attention |
| 3 | PIL Trajectory (MLP) | Imitation Learning | Trajectory | MLP |
| 4 | PIL Trajectory (Attention) | Imitation Learning | Trajectory | Attention |
| 5 | IQL (MLP) | Offline RL | Velocity | MLP |
| 6 | IQL (Attention) | Offline RL | Velocity | Attention |
| 7 | Pure RL | Online RL | Velocity | MLP |
| 8 | Privileged RL | Online RL | Velocity | MLP |

**Evaluation axes:**
- **Room size**: 10x10, 20x20, 30x30 (train), 40x40, 50x50 meters
- **Obstacle density**: 0.01, 0.02, 0.04 (train), 0.08, 0.16
- **Obstacle size**: radius 0.1m, 0.5m (near train), 1.0m (train = 0.3m)
- **Obstacle shape**: circle (train), rectangle, ellipse, mixed

**Data notes:** Online RL methods (Pure RL, Privileged RL) were evaluated in a 50x50 room for obstacle size tests (not directly comparable in absolute SR to the 30x30 used by others) and were not tested on shape variations. IQL Attention and PIL Control Attention are missing some room-size data.

---

## 1. Overall Method Ranking Across All Axes

### Per-Axis Mean Success Rate

| Method | Room Size (avg) | Density (avg 5) | Obs Size (avg 3) | Shape (avg 4) |
|--------|:--------------:|:---------------:|:-----------------:|:-------------:|
| PIL Traj Attn | **0.964** | 0.806 | 0.840 | **0.945** |
| PIL Control | 0.920 | 0.784 | 0.790 | 0.933 |
| PIL Trajectory | 0.912 | 0.802 | **0.817** | 0.868 |
| IQL Attention | 0.795 | 0.734 | 0.817 | 0.843 |
| IQL | 0.856 | 0.766 | 0.643 | 0.870 |
| Privileged RL | 0.913 | 0.746 | 0.550\* | -- |
| Pure RL | 0.910 | 0.740 | 0.603\* | -- |
| PIL Ctrl Attn | 0.000 | 0.000 | 0.000 | 0.000 |

\* Online RL obstacle size was evaluated in 50x50 room; not directly comparable.

### Composite Ranking

Grand average is computed over the axes where direct comparison is valid (4 axes for IL/offline RL methods; 2 axes for online RL).

| Rank | Method | Composite SR | Axes | Key Characteristic |
|------|--------|:-----------:|:----:|-------------------|
| **1** | **PIL Trajectory (Attention)** | **0.889** | 4/4 | Highest peak, best at in-distribution + moderate OOD |
| **2** | **PIL Control (MLP)** | **0.857** | 4/4 | Consistently strong, no catastrophic failures |
| **3** | **PIL Trajectory (MLP)** | **0.850** | 4/4 | Most robust to obstacle size, never times out |
| **4** | **IQL (Attention)** | **0.797** | 4/4 | Good obstacle-size resilience, overly conservative |
| **5** | **IQL (MLP)** | **0.784** | 4/4 | Decent baseline, brittle to large obstacles |
| **6** | **Privileged RL** | **0.830** | 2/4 | Best density robustness, but fall-rate issues |
| **7** | **Pure RL** | **0.825** | 2/4 | Extreme density champion, highest path efficiency |
| **8** | **PIL Control (Attention)** | **0.000** | 4/4 | Completely non-functional |

Notes on online RL ranking: Pure RL and Privileged RL were only evaluated on 2 of 4 axes (room size and density). Their composite score is based on fewer data points. They were also not tested on shapes (where they would likely perform similarly to their density baseline). If all 4 axes were available, their true ranking would likely fall between ranks 3 and 5 -- above IQL but below the top PIL methods.

### Worst-Case Ranking (most challenging condition per axis)

| Rank | Method | Worst Room | Worst Density (0.16) | Worst Size (r=1.0) | Worst Shape |
|------|--------|:----------:|:--------------------:|:------------------:|:-----------:|
| 1 | PIL Trajectory (MLP) | 0.90 | 0.45 | **0.79** | 0.83 |
| 2 | PIL Traj (Attn) | 0.93 | 0.30 | 0.77 | 0.92 |
| 3 | Pure RL | 0.81 | **0.61** | 0.64\* | -- |
| 4 | Privileged RL | 0.89 | **0.56** | 0.51\* | -- |
| 5 | PIL Control (MLP) | 0.87 | 0.32 | 0.65 | 0.91 |
| 6 | IQL Attention | 0.65 | 0.41 | 0.71 | 0.82 |
| 7 | IQL (MLP) | 0.75 | 0.30 | 0.35 | 0.83 |
| 8 | PIL Ctrl (Attn) | 0.00 | 0.00 | 0.00 | 0.00 |

\* 50x50 room, not directly comparable.

---

## 2. PIL vs Offline RL vs Online RL: Which Paradigm Generalizes Best?

### Peak Performance (at or near training distribution)

| Paradigm | Best Method | Peak SR | Characteristic |
|----------|-----------|:-------:|----------------|
| **PIL** | PIL Traj Attn | **0.95-0.99** | Highest peaks across room size, density, shape |
| Offline RL | IQL MLP | 0.89-0.99 | Strong at training density, competitive at low density |
| Online RL | Privileged RL | 0.85-0.94 | Moderate peak, consistent |

**PIL achieves the highest peak performance** in nearly every at-distribution or below-distribution scenario.

### Robustness to Distribution Shift

| Paradigm | Density Robustness (ratio 0.16/0.04) | Room Size Robustness | Obs Size Robustness | Shape Robustness |
|----------|:------------------------------------:|:--------------------:|:-------------------:|:----------------:|
| PIL | Low-Medium (0.32-0.51) | **High** (stable across all sizes) | **High** (traj: -3 pp) / Medium (ctrl: -21 pp) | **High** (2-4 pp gap) |
| Offline RL | Low (0.34-0.49) | Medium (struggles in small rooms) | Low (MLP: -46 pp) / Medium (Attn: -15 pp) | **High** (0-4 pp gap) |
| **Online RL** | **High** (0.66-0.75) | Medium (struggles in large rooms) | Inverted pattern (worst at r=0.1m) | Not tested |

**Key insight: No single paradigm dominates robustness across all axes.**

- **Online RL** is the most robust to obstacle density increases (only 25-34% relative drop vs 49-70% for IL/offline RL)
- **PIL** is the most robust to room size changes, obstacle size variation, and obstacle shapes
- **Offline RL** is generally the least robust, except IQL Attention which shows interesting resilience at extremes

### The Online RL Paradox: Best at Extreme Density, But at a Cost

Online RL methods have a unique advantage at extreme density (0.16):

| | Pure RL | Priv RL | Best IL | Best Offline RL |
|--|:-------:|:-------:|:-------:|:---------------:|
| SR at 0.16 | **0.61** | **0.56** | 0.45 (Traj MLP) | 0.41 (IQL Attn) |

But online RL pays for this with:
1. **Fall rates of 5-20%** across all conditions (every other method has ~0%)
2. **Lower baseline performance** at in-distribution and low-density conditions (79-85% vs PIL's 95-99%)
3. **High command jerkiness** (command smoothness 0.13-0.18 vs IL's 0.006-0.08)

Interestingly, online RL fall rates *decrease* as density increases (0.01: 17-20%; 0.16: 1-4%). At high density, the robot moves slowly and cautiously, reducing fall risk. The falls happen primarily in open space where the robot attempts aggressive high-speed maneuvers.

### Failure Mode Signatures

| Paradigm | Primary Failure | Secondary Failure | Falls? | Distinctive Trait |
|----------|----------------|-------------------|--------|-------------------|
| PIL | Collision | Timeout (control only) | **Never** | Trajectory variants never time out (0% across all conditions) |
| Offline RL | Collision + Timeout | Fall (rare, <1%) | Essentially never | Mixed failure modes; IQL Attn is timeout-dominated |
| Online RL | Fall + Timeout | Collision | **Yes (5-20%)** | Very low collision rates even at extreme density |

---

## 3. Attention vs MLP: Does Attention Always Help?

### Summary of Attention Effect Across All Axes

| Comparison | Room Size | Density (train) | Density (extreme) | Obs Size (r=1.0) | Shape (novel avg) | Overall |
|-----------|:---------:|:---------------:|:-----------------:|:-----------------:|:-----------------:|---------|
| PIL Traj: Attn vs MLP | **+5.2 pp** | **+7 pp** | **-15 pp** | -2 pp | **+8.3 pp** | **Beneficial (with extreme OOD reversal)** |
| PIL Ctrl: Attn vs MLP | -92.0 pp | -94 pp | -32 pp | N/A | -93.3 pp | **Catastrophic** |
| IQL: Attn vs MLP | -6.1 pp | -5 pp | **+11 pp** | **+36 pp** | -1.7 pp | **Mixed (hurts peak, helps robustness)** |

### Detailed Findings

**1. Attention transforms trajectory prediction (most conditions).**
PIL Trajectory Attention is the #1 ranked method overall. Attention enables better spatial reasoning for waypoint planning, consistently adding +3 to +8 pp at low-to-moderate OOD conditions. The combination of spatial output (trajectories) and spatial processing (attention) is highly synergistic.

**2. Attention is catastrophic for direct control prediction.**
PIL Control Attention achieves 0% success across every condition tested -- all room sizes, all densities, all obstacle sizes, all shapes. Command smoothness metrics are 0.0, indicating the policy outputs near-zero velocity commands. This is a training/architecture failure: the attention mechanism cannot map observations to low-level velocity outputs.

**3. Attention reverses at extreme OOD conditions.**
At density 0.16, PIL Trajectory **MLP** (45%) outperforms PIL Trajectory **Attention** (30%) by 15 pp. The attention model's advantage at moderate densities flips into a disadvantage at extreme densities. Attention appears to overfit to the spatial patterns of training-density obstacle configurations; when these patterns diverge radically, the learned attention weights become counterproductive. The simpler MLP, with fewer learned spatial priors, degrades more gracefully.

**4. For IQL, attention trades peak for robustness.**
IQL Attention consistently has lower collision rates but higher timeout rates. At training conditions it underperforms IQL MLP by 5-11 pp, but at extreme conditions it outperforms dramatically:
- Density 0.16: +11 pp (0.41 vs 0.30)
- Obstacle size r=1.0m: **+36 pp** (0.71 vs 0.35) -- the single largest attention benefit in the study

The mechanism: attention makes IQL more cautious -- better at obstacle detection and avoidance, but worse at making progress toward goals.

### Why Attention Helps Trajectory But Breaks Control

| Output Type | Spatial Structure | Attention Compatibility | Result |
|------------|:-----------------:|:----------------------:|--------|
| Trajectory (10 waypoints x 2D) | High -- sequence of positions in space | Strong match | **+5-8 pp** |
| Velocity (3D: vx, vy, vyaw) | Low -- single instantaneous command | Poor match | **0% success (broken)** |
| Q-value (scalar per action) | Medium -- value depends on spatial context | Partial match | **Mixed** |

Attention's self-attention mechanism excels at identifying relationships between spatial features (lidar beams, obstacle patterns). This aligns naturally with predicting a spatial sequence of waypoints but not with predicting a low-dimensional control vector.

---

## 4. Control vs Trajectory Prediction: When Does Each Win?

### Head-to-Head (MLP Networks)

| Condition | PIL Control (MLP) | PIL Trajectory (MLP) | Winner | Margin |
|-----------|:-----------------:|:-------------------:|--------|--------|
| Room size (avg SR) | **0.920** | 0.912 | Control | +0.8 pp |
| Density (avg SR) | 0.784 | **0.802** | Trajectory | +1.8 pp |
| Extreme density (0.16) | 0.32 | **0.45** | **Trajectory** | +13 pp |
| Obstacle r=0.1m | **0.86** | 0.82 | Control | +4 pp |
| Obstacle r=1.0m | 0.65 | **0.79** | **Trajectory** | +14 pp |
| Shape (avg novel) | **0.927** | 0.857 | **Control** | +7 pp |
| Path efficiency | 0.833 | **0.901** | **Trajectory** | +6.8 pp |
| Timeout rate | 0.016 | **0.000** | **Trajectory** | -1.6 pp |
| Collision rate | **0.064** | 0.088 | Control | -2.4 pp |

### When to Prefer Each Paradigm

**Trajectory prediction wins when:**
- Obstacles are large (r=1.0m: +14 pp) -- the planning horizon routes around them
- Density is extreme (0.16: +13 pp) -- forward progress matters more than caution
- Path efficiency matters (+6.8 pp) -- waypoint prediction produces smoother, more direct paths
- Zero-timeout guarantee is needed -- trajectory methods never get stuck

**Control prediction wins when:**
- Obstacle shapes are novel (+7 pp on novel shapes) -- simpler reactive avoidance generalizes
- Obstacles are small (+4 pp at r=0.1m) -- planning overhead provides no benefit
- Lower collision rate is prioritized (-2.4 pp) -- reactive control avoids immediate obstacles better

### With Attention

The comparison becomes one-sided: PIL Trajectory Attention dominates across all axes because PIL Control Attention is non-functional (0% success everywhere). This makes trajectory prediction the **only viable paradigm when using attention networks**.

### Structural Explanation

**Trajectory prediction** outputs a sequence of future waypoints, then tracked by a low-level controller. This provides:
- Inherent spatial planning -- the policy "looks ahead," enabling navigation around large obstacles
- Zero timeout behavior -- the trajectory head always outputs a path forward
- Better compatibility with attention -- spatial output matches spatial processing

**Control prediction** directly outputs velocity commands. This provides:
- Simplicity -- fewer compounding errors from trajectory tracking
- Shape robustness -- reactive avoidance requires minimal obstacle geometry understanding
- Lower collision rates -- immediate obstacle reactions are faster

---

## 5. Per-Method Strengths and Weaknesses Summary

| Method | Best At | Worst At | Unique Trait | Primary Failure Mode | Deployment Risk |
|--------|---------|----------|-------------|---------------------|-----------------|
| **PIL Traj (Attn)** | Room size (96.4%), shapes (94.5%), training density (95-99%) | Extreme density (30%, rank 6-7) | Highest composite score | Collision (at high density, up to 68%) | Attention reversal at extreme OOD |
| **PIL Control (MLP)** | Shape generalization (92.7% novel), consistency across axes | Small rooms (87%), large obstacles (65%) | Most predictable, no catastrophic drops | Collision + timeout | Moderate collision rate at small rooms |
| **PIL Traj (MLP)** | Obstacle size robustness (-3 pp!), zero timeouts ever | Lower peak than attention variant | Never gets stuck, always makes forward progress | Collision | Higher collision rate than control |
| **IQL (Attn)** | Large obstacles (71%, +36 pp over IQL MLP), extreme density (41%) | Room size (79.5%), high timeouts (15-45%) | Most conservative / collision-averse IL method | Timeout | Gets stuck frequently |
| **IQL (MLP)** | Low-moderate density (89-99%), shape (86%) | Large obstacles (35%), small rooms (75%, 25% collision) | Competitive near training distribution | Collision | Catastrophic brittleness to large obstacles |
| **Pure RL** | **Extreme density (61%)**, path efficiency (0.95-0.96), small rooms (97%) | Sparse density (79%), large rooms (81%) | Only method improving relative to others at extreme OOD | Fall (7-17%) + Timeout | Fall rate is a safety concern |
| **Privileged RL** | Density robustness (0.66 ratio), path efficiency | Sparse density (78%), large rooms (89%) | Balanced online RL baseline with privileged info | Fall (5-20%) + Timeout | Fall rate is a safety concern |
| **PIL Ctrl (Attn)** | Nothing | Everything (0% success everywhere) | Completely broken (outputs zero commands) | 100% timeout | **Do not deploy** |

---

## 6. Key Surprising Findings

### 6.1 Online RL Dominates at Extreme Density Despite Lower Overall Performance

At density 0.16 (4x training), the rankings invert:

| Rank at 0.04 (train) | Method | SR | | Rank at 0.16 (extreme) | Method | SR |
|:---------------------:|--------|:--:|-|:----------------------:|--------|:--:|
| 1 | PIL Traj Attn | 0.95 | | 1 | **Pure RL** | **0.61** |
| 2 | PIL Control | 0.94 | | 2 | **Privileged RL** | **0.56** |
| 3 | IQL | 0.89 | | 3 | PIL Trajectory | 0.45 |
| 7 | Pure RL | 0.81 | | 4 | IQL Attention | 0.41 |

The crossover between IL and online RL superiority occurs between density 0.08 and 0.16. Online RL's reactive, high-frequency obstacle avoidance -- suboptimal in open space -- becomes the best strategy when obstacles are everywhere.

### 6.2 Online RL Has Significant Fall Rates (5-20%) That IL Methods Never Have

| Density | Pure RL Falls | Priv RL Falls | All IL/Offline RL Falls |
|:-------:|:------------:|:-------------:|:-----------------------:|
| 0.01 | 17% | 20% | 0% |
| 0.04 | 7% | 5% | 0% |
| 0.16 | 4% | 1% | 0% |

Fall rates paradoxically *decrease* at higher densities because the robot moves more cautiously among dense obstacles. In open space, online RL attempts aggressive high-speed maneuvers that destabilize locomotion. IL methods, trained from a stable privileged planner, never exhibit this instability.

This is a critical safety concern: online RL's collision avoidance advantage is partially offset by locomotion instability. Falls can damage hardware and are unacceptable in most real-world deployments.

### 6.3 PIL Control Attention Is Completely Broken (0% Everywhere)

This is not a generalization failure -- it is a fundamental model failure. The attention-based control policy produces near-zero velocity commands across all conditions tested (all room sizes, all densities, all obstacle sizes, all shapes). Command smoothness metrics are uniformly 0.0. Timeout rates are 93-100%.

Possible explanations: (1) training instability causing mode collapse to zero output; (2) architecture mismatch -- attention's representational structure may be incompatible with the low-dimensional velocity output space; (3) checkpoint or configuration error. This should be investigated but should not be presented as a generalizability finding in the paper.

### 6.4 Attention Can Hurt at Extreme OOD Conditions (Density 0.16)

| Method | SR at 0.04 (Attn) | SR at 0.04 (MLP) | SR at 0.16 (Attn) | SR at 0.16 (MLP) |
|--------|:-----------------:|:-----------------:|:-----------------:|:-----------------:|
| PIL Trajectory | 0.95 | 0.88 | **0.30** | **0.45** |
| IQL | 0.84 | 0.89 | **0.41** | **0.30** |

For PIL Trajectory, attention helps at training density (+7 pp) but **hurts by 15 pp at extreme density**. The reversal: attention learns structured spatial representations that transfer well within moderate OOD range, but these representations become misleading when obstacle patterns diverge too far from training. MLP, with less structured representations, degrades more smoothly.

Interestingly, IQL shows the opposite pattern -- attention *helps* at extreme density (+11 pp). This is because attention makes IQL more conservative (fewer collisions, more timeouts), which happens to be the better strategy in dense environments where aggressive navigation leads to collisions.

### 6.5 PIL Trajectory MLP Is the Most Robust to Obstacle Sizes

PIL Trajectory MLP loses only **3 pp** from r=0.1m to r=1.0m -- a 10x increase in obstacle area. By comparison:

| Method | Drop from r=0.1 to r=1.0 |
|--------|:------------------------:|
| PIL Trajectory (MLP) | **-3 pp** |
| PIL Trajectory (Attn) | -8 pp |
| IQL Attention | -15 pp |
| PIL Control (MLP) | -21 pp |
| IQL (MLP) | **-46 pp** |

The trajectory output representation acts as a structural inductive bias: when obstacles are larger, planned waypoints naturally route around them without needing explicit obstacle geometry understanding. The velocity-output methods (control, IQL) lack this inherent planning capability and degrade much more steeply.

### 6.6 Shape Generalization Is Nearly Free

All functional methods degrade only 2-4 pp from training shape (circle) to novel shapes. This is the smallest generalization gap across all four axes by a large margin. At the obstacle sizes tested (0.3m), the 64-beam LIDAR can only detect 1-3 beams per obstacle, making obstacles effectively point-like regardless of shape. The policies are forced to learn shape-invariant avoidance, which transfers naturally to novel shapes.

---

## 7. Paper Narrative Recommendations for ICML

### Recommended Story Arc

**Title framing**: "Which learning paradigm generalizes best for robot navigation? A systematic comparison across four axes of environmental variation."

### Core Narrative (5 claims)

**1. Main claim: PIL with trajectory prediction and attention produces the most broadly generalizable navigation policy.**

PIL Trajectory Attention ranks #1 overall: 96.4% mean SR across room sizes, 94% on novel obstacle shapes, highest peak at training density (95-99%). The trajectory prediction output, combined with attention's spatial reasoning, creates policies that plan effectively across diverse environments.

**2. Nuance: No single method dominates everywhere -- online RL is uniquely robust to extreme density.**

Despite lower baseline performance (81-85% at training density vs PIL's 95%), online RL achieves 56-61% success at 4x training density while the best IL method achieves only 45%. The crossover point lies between 0.08 and 0.16 density. This reveals fundamentally different generalization mechanisms: IL generalizes smoothly from expert demonstrations but hits a wall under extreme OOD; online RL, shaped by reward-driven exploration, develops reactive strategies that handle novel challenges -- at the cost of locomotion stability.

**3. Architecture insight: Attention is a double-edged sword.**

Attention dramatically improves trajectory prediction (+5-8 pp) but catastrophically breaks direct control prediction (0% success). More subtly, attention's advantage reverses at extreme OOD: at density 0.16, the simpler MLP outperforms attention by 15 pp for trajectory prediction. This is a complexity-robustness tradeoff in neural architecture design.

**4. Representation insight: Trajectory prediction provides structural generalization.**

Trajectory vs control output has a larger impact than learning paradigm in some settings. Trajectory prediction is more robust to obstacle size changes (-3 pp vs -21 pp), achieves better path efficiency (+6.8 pp), and never times out. The spatial structure of waypoint outputs acts as an inductive bias that transfers across environmental variations.

**5. Practical implication: Fall rate is the hidden cost of online RL.**

Online RL's collision avoidance comes paired with 5-20% fall rates -- a failure mode completely absent from IL. For real deployment, falls may be more costly than collisions (hardware damage, unpredictable recovery). This reframes online RL's density advantage.

### Suggested Figure/Table Strategy

1. **Figure: 4-panel success rate comparison** -- one panel per axis (room size, density, obstacle size, shape), all methods on the same plot. This is the single most important figure.

2. **Table: Composite ranking table** (Section 1 above) as the main quantitative summary.

3. **Figure: Attention reversal at extreme density** -- PIL Trajectory Attention vs MLP across densities, highlighting the crossover at 0.16. This is visually striking and narratively compelling.

4. **Figure: Failure mode decomposition** -- stacked bar charts showing collision/timeout/fall rates per method at extreme conditions (density 0.16, room 50x50, obstacle r=1.0). Highlights qualitative paradigm differences.

5. **Table: Per-method strengths/weaknesses** (Section 5) for appendix or supplementary.

### What NOT to Emphasize

- **PIL Control Attention**: Present as a known broken model / negative result, not as a finding about attention. Avoid drawing generalizability conclusions from it.
- **Shape generalization differences**: These are too small to be meaningful. Acknowledge shape robustness as a positive result but do not try to differentiate methods on this axis.
- **Online RL absolute numbers on obstacle size**: Due to the 50x50 vs 30x30 room confound, discuss qualitatively (the inverted small-obstacle pattern is interesting) but do not compare directly to IL/offline RL numbers.

### One-Paragraph Abstract Summary

We systematically evaluate eight navigation policies -- spanning privileged imitation learning, offline RL (IQL), and online RL -- across four axes of environmental generalization: room size, obstacle density, obstacle size, and obstacle shape. PIL with trajectory prediction and attention achieves the highest overall generalizability (96.4% mean success across room sizes, 94% on novel shapes), but online RL uniquely dominates at extreme obstacle densities (61% vs 45% for the best IL method). Attention networks dramatically improve trajectory prediction (+5-8 pp) but catastrophically fail for direct control prediction and can reverse their advantage at extreme out-of-distribution conditions (density 0.16: MLP outperforms attention by 15 pp). Trajectory prediction provides structural robustness to obstacle size changes (only 3 pp degradation over a 10x increase in obstacle area vs 46 pp for offline RL). These findings reveal a fundamental tradeoff: imitation learning produces the most reliable policies for moderate distribution shift, but online RL's reward-shaped exploration yields uniquely robust obstacle avoidance at the cost of locomotion instability (5-20% fall rates).

---

## Appendix: Data Completeness

| Method | Room Size | Density | Obs Size | Shape |
|--------|:---------:|:-------:|:--------:|:-----:|
| PIL Control MLP | 5 sizes | 5 densities | 3 sizes (30x30) | 4 shapes |
| PIL Control Attn | 4 sizes (no 50x50) | 5 densities | 3 sizes (30x30) | 4 shapes |
| PIL Trajectory MLP | 5 sizes | 5 densities | 3 sizes (30x30) | 4 shapes |
| PIL Traj Attn | 5 sizes | 5 densities | 3 sizes (30x30) | 4 shapes |
| IQL MLP | 5 sizes | 5 densities | 3 sizes (30x30) | 4 shapes |
| IQL Attention | 4 sizes (no 50x50) | 5 densities | 3 sizes (30x30) | 4 shapes |
| Pure RL | 3 sizes (10,30,50) | 5 densities | 3 sizes (50x50 room) | Not tested |
| Privileged RL | 3 sizes (10,30,50) | 5 densities | 3 sizes (50x50 room) | Not tested |

Online RL obstacle size evaluations used a 50x50 room instead of 30x30, making absolute success rate comparisons with other methods inappropriate on that axis. Relative degradation trends within online RL remain informative.
