# Obstacle Size Generalizability Analysis

All methods were trained with **0.3m radius** circular obstacles. Evaluation uses obstacle radii of **0.1m** (0.33x training), **0.5m** (1.67x training), and **1.0m** (3.33x training) at constant density 0.04 in a 30x30 room.

**Important note on online RL methods**: Pure RL and Privileged RL were evaluated in a **50x50 room** (not 30x30), meaning their absolute success rates are lower due to longer goal distances. Their relative degradation patterns across obstacle sizes remain informative, but absolute success rates should not be directly compared to the IL/offline RL methods.

---

## 1. Full Comparison Table: Success Rate (%)

| Method                    | Paradigm       | Network   | r=0.1m | r=0.5m | r=1.0m | Drop (0.1->1.0) |
|--------------------------|----------------|-----------|--------|--------|--------|------------------|
| PIL Control              | PIL (velocity) | MLP       | 86.0   | 86.0   | 65.0   | -21.0 pp         |
| PIL Control Attention    | PIL (velocity) | Attention | 0.0    | 0.0    | 0.0    | N/A (broken)     |
| PIL Trajectory           | PIL (traj)     | MLP       | 82.0   | 84.0   | 79.0   | -3.0 pp          |
| PIL Trajectory Attention | PIL (traj)     | Attention | 85.0   | 90.0   | 77.0   | -8.0 pp          |
| IQL                      | Offline RL     | MLP       | 81.0   | 77.0   | 35.0   | -46.0 pp         |
| IQL Attention            | Offline RL     | Attention | 86.0   | 88.0   | 71.0   | -15.0 pp         |
| Pure RL *                | Online RL      | MLP       | 36.0   | 81.0   | 64.0   | +28.0 pp         |
| Privileged RL *          | Online RL      | MLP       | 34.0   | 80.0   | 51.0   | +17.0 pp         |

\* Evaluated in 50x50 room (others in 30x30). Not directly comparable in absolute terms.

---

## 2. Collision Rate (%)

| Method                    | r=0.1m | r=0.5m | r=1.0m | Change (0.1->1.0) |
|--------------------------|--------|--------|--------|--------------------|
| PIL Control              | 12.0   | 8.0    | 26.0   | +14.0 pp           |
| PIL Control Attention    | 1.0    | 3.0    | 4.0    | +3.0 pp            |
| PIL Trajectory           | 18.0   | 16.0   | 21.0   | +3.0 pp            |
| PIL Trajectory Attention | 15.0   | 10.0   | 23.0   | +8.0 pp            |
| IQL                      | 19.0   | 17.0   | 42.0   | +23.0 pp           |
| IQL Attention            | 1.0    | 3.0    | 14.0   | +13.0 pp           |
| Pure RL *                | 49.0   | 4.0    | 11.0   | -38.0 pp           |
| Privileged RL *          | 59.0   | 4.0    | 18.0   | -41.0 pp           |

---

## 3. Timeout Rate (%)

| Method                    | r=0.1m | r=0.5m | r=1.0m | Change (0.1->1.0) |
|--------------------------|--------|--------|--------|--------------------|
| PIL Control              | 2.0    | 6.0    | 9.0    | +7.0 pp            |
| PIL Control Attention    | 99.0   | 97.0   | 96.0   | -3.0 pp            |
| PIL Trajectory           | 0.0    | 0.0    | 0.0    | 0.0 pp             |
| PIL Trajectory Attention | 0.0    | 0.0    | 0.0    | 0.0 pp             |
| IQL                      | 0.0    | 6.0    | 23.0   | +23.0 pp           |
| IQL Attention            | 13.0   | 9.0    | 15.0   | +2.0 pp            |
| Pure RL *                | 15.0   | 15.0   | 25.0   | +10.0 pp           |
| Privileged RL *          | 7.0    | 16.0   | 31.0   | +24.0 pp           |

---

## 4. Path Efficiency (mean)

| Method                    | r=0.1m | r=0.5m | r=1.0m |
|--------------------------|--------|--------|--------|
| PIL Control              | 0.879  | 0.789  | 0.744  |
| PIL Control Attention    | N/A    | N/A    | N/A    |
| PIL Trajectory           | 0.953  | 0.879  | 0.827  |
| PIL Trajectory Attention | 0.934  | 0.877  | 0.824  |
| IQL                      | 0.920  | 0.824  | 0.833  |
| IQL Attention            | 0.883  | 0.836  | 0.820  |
| Pure RL *                | 0.979  | 0.923  | 0.888  |
| Privileged RL *          | 0.975  | 0.922  | 0.872  |

---

## 5. Analysis

### 5.1 Performance Degradation as Obstacles Get Larger

Among the methods evaluated in the same 30x30 room (enabling direct comparison):

- **PIL Trajectory (MLP)** is the most robust to obstacle size changes, losing only **3 percentage points** (82% -> 79%) from the smallest to the largest obstacles. This is a remarkably small drop for a 10x increase in obstacle area.
- **PIL Trajectory Attention** degrades moderately (-8 pp: 85% -> 77%), still maintaining strong performance at r=1.0m.
- **PIL Control (MLP)** degrades significantly (-21 pp: 86% -> 65%), primarily driven by increased collisions (+14 pp) and timeouts (+7 pp) at r=1.0m.
- **IQL (MLP)** suffers the most dramatic degradation (-46 pp: 81% -> 35%), with collision rates doubling from 19% to 42% and timeouts rising to 23%. This is a catastrophic failure mode.
- **IQL Attention** degrades substantially less (-15 pp: 86% -> 71%), demonstrating that attention provides a meaningful benefit for offline RL obstacle generalizability.
- **PIL Control Attention** is completely non-functional (0% success at all sizes), indicating a fundamental training or model issue unrelated to obstacle size.

### 5.2 Attention vs MLP Effect

The attention mechanism shows mixed effects depending on the paradigm:

**PIL Trajectory**: Attention provides no clear advantage. At r=0.1m, attention is slightly better (85% vs 82%); at r=1.0m, MLP is slightly better (79% vs 77%). The difference is within noise. Both are highly robust.

**PIL Control**: Attention is catastrophically broken (0% everywhere) while MLP achieves 65-86% success. This is not an obstacle size effect but a fundamental model failure.

**IQL (Offline RL)**: Attention provides a major benefit. At r=0.1m, both are comparable (81% vs 86%). At r=1.0m, attention (71%) dramatically outperforms MLP (35%). The 36 percentage point gap at large obstacles is the most striking attention effect in this study. IQL Attention achieves this by keeping collision rates much lower (14% vs 42%) at r=1.0m.

**Key finding**: Attention helps most where the base model struggles most (IQL with large obstacles), suggesting attention networks better extract spatial relationships from lidar when obstacles are large enough to create complex patterns.

### 5.3 Collision vs Timeout Patterns with Large Obstacles

At r=1.0m, failure modes differ systematically by method:

- **Collision-dominated failures**: IQL MLP (42% collision, 23% timeout), PIL Control (26% collision, 9% timeout), PIL Trajectory MLP/Attention (~21-23% collision, 0% timeout). These methods attempt to navigate but crash.
- **Timeout-dominated failures**: PIL Control Attention (4% collision, 96% timeout), IQL Attention (14% collision, 15% timeout -- balanced). Timeout-dominant methods become overly cautious or stuck.
- **PIL Trajectory methods never time out** (0% at all sizes), meaning they always make progress toward the goal or collide. This is a distinctive behavioral characteristic.

### 5.4 PIL vs Offline RL vs Online RL

**PIL (Privileged Imitation Learning)**:
- PIL Trajectory variants are the most robust paradigm for obstacle size generalization.
- PIL Control MLP is moderately robust; PIL Control Attention is broken.
- The trajectory output representation appears to confer a structural advantage: by outputting a full trajectory rather than a single velocity command, the policy naturally plans around obstacles.

**Offline RL (IQL)**:
- IQL MLP shows the worst degradation of any functional method (-46 pp), suggesting that offline RL policies are more brittle to out-of-distribution obstacle geometries.
- IQL Attention substantially mitigates this (-15 pp), indicating that attention can help offline RL generalize.
- The high collision rate at r=1.0m (42% for MLP) suggests the IQL policy fails to perceive or react to the larger obstacle footprints.

**Online RL** (50x50 room -- not directly comparable):
- Both Pure RL and Privileged RL show an *unusual inverted pattern*: they perform worst at r=0.1m (34-36%) and best at r=0.5m (80-81%), with moderate performance at r=1.0m (51-64%).
- The poor r=0.1m performance is driven by extremely high collision rates (49-59%), likely because very small obstacles in a large room are hard to perceive with 64-beam lidar at the trained resolution. The lidar beams may pass between tiny obstacles.
- At r=0.5m (close to the 0.3m training size), both online RL methods show strong performance, suggesting good generalization near the training distribution.
- At r=1.0m, performance drops due to a mix of increased collisions and timeouts, with timeouts becoming the larger factor (25-31%).

### 5.5 Which Paradigm Handles Large Obstacles Best?

Ranking by success rate at r=1.0m (30x30 room methods only):

1. **PIL Trajectory MLP**: 79% -- best overall
2. **PIL Trajectory Attention**: 77% -- close second
3. **IQL Attention**: 71% -- strong showing for offline RL with attention
4. **PIL Control MLP**: 65% -- moderate
5. **IQL MLP**: 35% -- poor
6. **PIL Control Attention**: 0% -- broken

**PIL Trajectory is the clear winner for obstacle size robustness.** Its trajectory-based output provides inherent planning capability that allows it to route around large obstacles with minimal performance loss. The attention mechanism provides the largest benefit for IQL (offline RL), where it doubles success rate at the most challenging obstacle size.

---

## 6. Summary

| Finding | Detail |
|---------|--------|
| Most robust method | PIL Trajectory (MLP): only -3 pp degradation from r=0.1m to r=1.0m |
| Worst degradation | IQL (MLP): -46 pp drop, with collision rate reaching 42% at r=1.0m |
| Biggest attention benefit | IQL: attention improves r=1.0m success from 35% to 71% (+36 pp) |
| Trajectory vs Control | Trajectory output consistently outperforms velocity control for large obstacles |
| Broken method | PIL Control Attention: 0% success at all obstacle sizes |
| Online RL caveat | Evaluated in 50x50 room; inverted pattern (worst at small r) due to lidar detection limits |
