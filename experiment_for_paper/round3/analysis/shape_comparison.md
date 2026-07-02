# Obstacle Shape Generalizability Analysis

## Experimental Setup

All models were trained with **circle** obstacles only (radius=0.3). At evaluation, obstacle shapes are varied:
- **Circle** (training distribution) - 100% circle obstacles
- **Rectangle** (novel) - 100% rectangle obstacles (0.3 x 0.3)
- **Ellipse** (novel) - 100% ellipse obstacles (semi-major=0.3, semi-minor=0.4)
- **Mixed** (novel) - ~33% each of circle, rectangle, ellipse

Environment: 30x30 room, intensity=0.04, 64 LIDAR beams, max_range=10, 100 episodes per condition.

Methods tested: PIL Control (MLP), PIL Control Attention, PIL Trajectory (MLP), PIL Trajectory Attention, IQL (MLP), IQL Attention. Pure RL and Privileged RL do not have shape tests.

---

## 1. Full Comparison Table

### Success Rate (%)

| Method                     | Circle (train) | Rectangle | Ellipse | Mixed | Avg Novel | Drop from Circle |
|----------------------------|:--------------:|:---------:|:-------:|:-----:|:---------:|:----------------:|
| PIL Control (MLP)          |     95.0       |   94.0    |  93.0   | 91.0  |   92.7    |      -2.3        |
| PIL Control Attention      |      0.0       |    0.0    |   0.0   |  0.0  |    0.0    |       0.0        |
| PIL Trajectory (MLP)       |     90.0       |   83.0    |  87.0   | 87.0  |   85.7    |      -4.3        |
| PIL Trajectory Attention   |     96.0       |   92.0    |  96.0   | 94.0  |   94.0    |      -2.0        |
| IQL (MLP)                  |     90.0       |   88.0    |  83.0   | 87.0  |   86.0    |      -4.0        |
| IQL Attention              |     84.0       |   84.0    |  87.0   | 82.0  |   84.3    |      +0.3        |

### Collision Rate (%)

| Method                     | Circle (train) | Rectangle | Ellipse | Mixed |
|----------------------------|:--------------:|:---------:|:-------:|:-----:|
| PIL Control (MLP)          |      4.0       |    5.0    |   5.0   |  6.0  |
| PIL Control Attention      |      0.0       |    0.0    |   1.0   |  1.0  |
| PIL Trajectory (MLP)       |     10.0       |   17.0    |  13.0   | 12.0  |
| PIL Trajectory Attention   |      4.0       |    8.0    |   4.0   |  6.0  |
| IQL (MLP)                  |      7.0       |   10.0    |   9.0   |  7.0  |
| IQL Attention              |      3.0       |    1.0    |   1.0   |  2.0  |

### Timeout Rate (%)

| Method                     | Circle (train) | Rectangle | Ellipse | Mixed |
|----------------------------|:--------------:|:---------:|:-------:|:-----:|
| PIL Control (MLP)          |      1.0       |    1.0    |   2.0   |  3.0  |
| PIL Control Attention      |    100.0       |  100.0    |  99.0   | 99.0  |
| PIL Trajectory (MLP)       |      0.0       |    0.0    |   0.0   |  1.0  |
| PIL Trajectory Attention   |      0.0       |    0.0    |   0.0   |  0.0  |
| IQL (MLP)                  |      3.0       |    2.0    |   8.0   |  6.0  |
| IQL Attention              |     13.0       |   15.0    |  12.0   | 16.0  |

### Path Efficiency (mean)

| Method                     | Circle (train) | Rectangle | Ellipse | Mixed |
|----------------------------|:--------------:|:---------:|:-------:|:-----:|
| PIL Control (MLP)          |     0.828      |   0.845   |  0.816  | 0.825 |
| PIL Control Attention      |     0.000      |   0.000   |  0.000  | 0.000 |
| PIL Trajectory (MLP)       |     0.898      |   0.934   |  0.892  | 0.905 |
| PIL Trajectory Attention   |     0.887      |   0.907   |  0.879  | 0.895 |
| IQL (MLP)                  |     0.854      |   0.895   |  0.844  | 0.858 |
| IQL Attention              |     0.849      |   0.869   |  0.825  | 0.860 |

### Mean Time to Goal (steps, lower is better; successful episodes only)

| Method                     | Circle (train) | Rectangle | Ellipse | Mixed |
|----------------------------|:--------------:|:---------:|:-------:|:-----:|
| PIL Control (MLP)          |      984       |    947    |  1007   |  970  |
| PIL Control Attention      |       --       |     --    |   --    |  --   |
| PIL Trajectory (MLP)       |      816       |    752    |   797   |  776  |
| PIL Trajectory Attention   |      805       |    779    |   820   |  795  |
| IQL (MLP)                  |      897       |    789    |   851   |  886  |
| IQL Attention              |      788       |    771    |   847   |  770  |

---

## 2. Training Shape (Circle) vs Novel Shapes -- Generalization Gap

**Excluding PIL Control Attention** (which completely fails at 0% success on all shapes including the training shape, indicating a fundamental training issue rather than a shape generalization issue):

| Method                     | Circle SR | Avg Novel SR | Gap (pp) | Interpretation         |
|----------------------------|:---------:|:------------:|:--------:|------------------------|
| PIL Control (MLP)          |   95.0    |     92.7     |  -2.3    | Minimal degradation    |
| PIL Trajectory (MLP)       |   90.0    |     85.7     |  -4.3    | Small degradation      |
| PIL Trajectory Attention   |   96.0    |     94.0     |  -2.0    | Minimal degradation    |
| IQL (MLP)                  |   90.0    |     86.0     |  -4.0    | Small degradation      |
| IQL Attention              |   84.0    |     84.3     |  +0.3    | No degradation         |

All functional methods show remarkably small generalization gaps (0 to 4.3 pp). This is the strongest shape-invariance result across all generalizability tests. The small gaps are consistent with noise levels given the 100-episode evaluation.

---

## 3. Attention vs MLP Effect for Each Paradigm

### PIL Control: Attention is catastrophically broken

- **PIL Control MLP**: 95.0% / 94.0% / 93.0% / 91.0% across shapes
- **PIL Control Attention**: 0.0% / 0.0% / 0.0% / 0.0% across shapes

The attention variant of PIL Control **completely fails on all shapes, including the training shape (circle)**. This is 100% timeout rate with zero successes. This is not a shape generalization problem -- the PIL Control Attention model is fundamentally non-functional. The model appears to output zero or near-zero velocity commands (all command smoothness metrics are 0.0). This likely indicates a training failure, checkpoint loading issue, or architecture incompatibility specific to the control+attention combination.

### PIL Trajectory: Attention substantially helps

- **PIL Trajectory MLP**: 90.0 / 83.0 / 87.0 / 87.0 (avg novel: 85.7%)
- **PIL Trajectory Attention**: 96.0 / 92.0 / 96.0 / 94.0 (avg novel: 94.0%)

Attention improves the training-shape performance by +6.0 pp and novel-shape performance by +8.3 pp. Notably, attention also cuts collision rate roughly in half (MLP: 10-17%, Attention: 4-8%). The attention mechanism helps the trajectory policy better interpret LIDAR patterns for obstacle avoidance.

### IQL: Attention shows no clear benefit

- **IQL MLP**: 90.0 / 88.0 / 83.0 / 87.0 (avg novel: 86.0%)
- **IQL Attention**: 84.0 / 84.0 / 87.0 / 82.0 (avg novel: 84.3%)

IQL Attention actually performs slightly *worse* overall (-6.0 pp on circle, -1.7 pp on avg novel). While IQL Attention has very low collision rates (1-3%), it has much higher timeout rates (12-16% vs 2-8%), suggesting the attention-based IQL is overly conservative -- it avoids obstacles well but fails to make progress toward goals.

---

## 4. PIL Control vs PIL Trajectory Comparison

Comparing only the functional methods (excluding PIL Control Attention):

| Metric               | PIL Control MLP | PIL Traj MLP | PIL Traj Attn |
|----------------------|:---------------:|:------------:|:-------------:|
| Circle SR            |      95.0       |     90.0     |     96.0      |
| Avg Novel SR         |      92.7       |     85.7     |     94.0      |
| Circle Collision     |       4.0       |     10.0     |      4.0      |
| Avg Novel Collision  |       5.3       |     14.0     |      6.0      |
| Circle Timeout       |       1.0       |      0.0     |      0.0      |
| Avg Novel Timeout    |       2.0       |      0.3     |      0.0      |

**PIL Control MLP vs PIL Trajectory MLP**: PIL Control has a clear advantage in success rate (+4.3 to +7.0 pp) and significantly lower collision rates. PIL Trajectory MLP has more collisions but virtually no timeouts, suggesting it is more aggressive in its navigation approach.

**PIL Control MLP vs PIL Trajectory Attention**: Very similar performance. PIL Trajectory Attention edges ahead on circle (+1 pp) but trails slightly on average novel shapes (-1.3 pp). Both achieve comparable collision and timeout rates.

The control paradigm (predicting velocity commands) appears to generalize to novel shapes as well as or better than the trajectory paradigm (predicting waypoints), at least in the MLP variant. However, when trajectory prediction is combined with attention, it matches the control approach.

---

## 5. PIL vs IQL Comparison

Comparing the imitation learning (PIL) methods against offline RL (IQL):

| Metric               | Best PIL (Traj Attn) | Best IQL (MLP) | IQL Attention |
|----------------------|:--------------------:|:--------------:|:-------------:|
| Circle SR            |        96.0          |      90.0      |     84.0      |
| Avg Novel SR         |        94.0          |      86.0      |     84.3      |
| Generalization Gap   |        -2.0          |      -4.0      |     +0.3      |
| Circle Collision     |         4.0          |       7.0      |      3.0      |
| Circle Timeout       |         0.0          |       3.0      |     13.0      |

**PIL methods outperform IQL methods on shape generalizability.** The best PIL variant (Trajectory Attention) achieves 94.0% average novel success vs 86.0% for the best IQL variant (MLP). PIL methods have both lower collision rates and lower timeout rates (except for the broken PIL Control Attention).

IQL Attention has the smallest generalization gap (+0.3 pp, effectively zero) but this is because its baseline on circles is already relatively low (84.0%).

IQL methods tend to have higher timeout rates, particularly IQL Attention (12-16%), suggesting they develop more conservative policies that struggle to make progress in the presence of obstacles.

---

## 6. Which Shapes Are Hardest?

Averaging across all functional methods (excluding PIL Control Attention):

| Shape      | Avg Success Rate | Avg Collision Rate | Avg Timeout Rate |
|------------|:----------------:|:------------------:|:----------------:|
| Circle     |      91.0        |       5.6          |       3.4        |
| Rectangle  |      88.2        |       8.2          |       3.6        |
| Ellipse    |      89.2        |       6.4          |       4.4        |
| Mixed      |      88.2        |       6.6          |       5.2        |

**Difficulty ranking** (hardest to easiest by success rate):
1. **Rectangle / Mixed** (tied at 88.2%) -- hardest
2. **Ellipse** (89.2%)
3. **Circle** (91.0%) -- easiest (training shape)

Rectangles are the most challenging novel shape, primarily because they increase collision rates more than other shapes. The flat surfaces and sharp corners of rectangles create collision geometries that differ most from the training distribution of circles. However, the differences between shapes are small (2.8 pp range), confirming that shape has a minor effect on navigation difficulty.

**Mixed shapes** match rectangle difficulty, likely because the inclusion of rectangles in the mix drives the difficulty up while the inclusion of circles partially compensates.

---

## 7. LIDAR and Shape Information: Implications

### LIDAR Does Not Capture Shape Directly

The LIDAR sensor used in these experiments consists of 64 beams returning scalar distance values (max range 10m). Each beam returns only the distance to the nearest obstacle surface along that beam direction. Critically:

- LIDAR beams cannot distinguish between a circle, rectangle, or ellipse at a single point of reflection
- The obstacle "shape" only manifests as different *patterns of distances across beams*
- For small obstacles (radius/dimensions ~0.3m), the angular extent subtended is small relative to the beam spacing, making shape differences in LIDAR returns even more subtle
- At the obstacle sizes used (0.3m), the LIDAR resolution (64 beams over 360 degrees = ~5.6 degrees per beam) means only 1-3 beams typically intersect each obstacle at typical detection ranges

### Why Shape Generalization Is Strong

The strong shape generalization observed (2-4 pp gaps) is explained by the LIDAR's shape-agnostic nature:

1. **Information bottleneck**: Since LIDAR only returns distances, the policy cannot overfit to shape-specific features. It must learn shape-invariant avoidance strategies based on "something is nearby at distance X in direction Y."

2. **Small obstacle regime**: At 0.3m dimensions, obstacles are close to point obstacles relative to the LIDAR resolution. The LIDAR signature of a 0.3m circle vs a 0.3x0.3 rectangle vs a 0.3x0.4 ellipse is nearly indistinguishable at most approach angles and distances.

3. **Reactive avoidance**: All methods appear to have learned reactive avoidance policies (turn away when obstacle is detected nearby) rather than shape-dependent strategies (navigate around left side of rectangle). This is the correct inductive bias given the sensor modality.

### Contrasting Implications

The fact that shape barely matters is a **positive result for real-world deployment**: physical obstacles come in arbitrary shapes, and these policies will handle that diversity. However, it also means that **these experiments cannot test whether the policies understand obstacle geometry** -- a test that would require larger obstacles, higher LIDAR resolution, or vision-based sensing.

The collision rate increase with rectangles (+2.6 pp average) is the one detectable shape effect and may be because rectangles can present longer flat surfaces that are harder to detect at glancing approach angles (a beam parallel to a rectangle face might pass close without triggering a strong distance signal).

---

## 8. Summary of Key Findings

1. **Shape generalization is strong across all functional methods** (2-4 pp degradation), the best generalizability result among all tested axes (shape, size, density, room size).

2. **PIL Control Attention is completely non-functional** (0% success on all shapes including training shape), indicating a training or architecture issue unrelated to shape generalization.

3. **PIL Trajectory Attention is the best overall method** for shape generalizability: 96% on circle, 94% average on novel shapes, with low collision and timeout rates.

4. **Attention helps PIL Trajectory substantially** (+8.3 pp on novel shapes) but **hurts IQL** (-1.7 pp on novel shapes) and **catastrophically breaks PIL Control**.

5. **LIDAR's shape-agnostic nature** is the primary reason for strong shape generalization -- the sensor fundamentally cannot distinguish small obstacles of different shapes.

6. **Rectangles are the hardest shape** primarily due to increased collision rates, consistent with the geometric properties of flat surfaces relative to LIDAR beam angles.

7. **PIL methods outperform IQL methods** on shape generalizability, with PIL Trajectory Attention achieving the highest success rates across all shapes.
