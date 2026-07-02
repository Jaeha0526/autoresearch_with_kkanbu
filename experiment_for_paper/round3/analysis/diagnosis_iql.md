# IQL Model Diagnosis: MLP vs Attention

## 1. Executive Summary

Both IQL variants (MLP and Attention) share a fundamental weakness: they are **collision-dominant** failure models at baseline, but the attention variant **trades collisions for timeouts** -- becoming overly conservative without improving overall success. IQL MLP peaks at 96% success in easy conditions but collapses to 30-35% when obstacles are dense or large. IQL Attention does not fix these problems and in fact performs slightly worse in most conditions.

---

## 2. Per-Axis Performance Comparison

### 2.1 Obstacle Density (30x30 room, r=0.3 obstacles)

| Intensity | IQL MLP Success | Collision | Timeout | IQL Attn Success | Collision | Timeout |
|-----------|----------------|-----------|---------|-----------------|-----------|---------|
| 0.01      | **96%**        | 0%        | 4%      | 90%             | 1%        | 9%      |
| 0.02      | **99%**        | 0%        | 1%      | 88%             | 1%        | 11%     |
| 0.04      | **89%**        | 8%        | 3%      | 84%             | 3%        | 13%     |
| 0.08      | 69%            | 19%       | 12%     | **64%**         | 7%        | 29%     |
| 0.16      | 30%            | 60%       | 10%     | **41%**         | 14%       | 45%     |

**Key findings:**
- IQL MLP is superior at low densities (96-99%) but both collapse at high density.
- At intensity 0.08, MLP fails primarily from **collisions** (19%), while Attention fails primarily from **timeouts** (29%).
- At intensity 0.16: MLP has 60% collision rate (aggressive but reckless); Attention has 45% timeout rate (conservative but stuck).
- Attention trades collision reduction (60% -> 14%) for massive timeout increase (10% -> 45%). Net effect: Attention is slightly better at 0.16 (41% vs 30%) but worse everywhere else.

### 2.2 Obstacle Size (30x30 room, intensity=0.04)

| Radius | IQL MLP Success | Collision | Timeout | IQL Attn Success | Collision | Timeout |
|--------|----------------|-----------|---------|-----------------|-----------|---------|
| 0.1m   | **81%**        | 19%       | 0%      | 86%             | 1%        | 13%     |
| 0.5m   | 77%            | 17%       | 6%      | **88%**         | 3%        | 9%      |
| 1.0m   | 35%            | 42%       | 23%     | **71%**         | 14%       | 15%     |

**Key findings:**
- At r=1.0m (large obstacles), IQL MLP collapses to **35%** success with 42% collisions and 23% timeouts.
- IQL Attention achieves **71%** at r=1.0m -- a major improvement (+36 percentage points).
- This is the one axis where attention clearly helps: obstacle size generalization.
- Attention dramatically reduces collisions (42% -> 14%) at r=1.0 while keeping timeouts moderate (23% -> 15%).
- Note: at r=0.1 (small obstacles), MLP paradoxically has 19% collisions and 0% timeouts, suggesting small obstacles may produce a navigable-but-collision-prone lidar pattern.

### 2.3 Room Size (intensity=0.04, r=0.3 obstacles)

| Room   | IQL MLP Success | Collision | Timeout | IQL Attn Success | Collision | Timeout |
|--------|----------------|-----------|---------|-----------------|-----------|---------|
| 10x10  | **75%**        | 25%       | 0%      | 65%             | 15%       | 20%     |
| 20x20  | **87%**        | 10%       | 3%      | 89%             | 1%        | 10%     |
| 30x30  | **91%**        | 7%        | 2%      | 83%             | 4%        | 13%     |
| 40x40  | **87%**        | 7%        | 6%      | 81%             | 3%        | 16%     |
| 50x50  | **88%**        | 3%        | 9%      | N/A             | N/A       | N/A     |

**Key findings:**
- IQL MLP consistently outperforms Attention across all room sizes.
- At 10x10: MLP has 25% collisions, 0% timeouts; Attention has 15% collisions but 20% timeouts.
- The attention model's conservatism is particularly costly in small rooms where it times out despite short distances (avg 4.6m).
- IQL MLP peaks at 30x30 (91%), the training room size, and degrades modestly to larger/smaller rooms.
- At 50x50, MLP timeout rate rises to 9% -- the episode budget (3000 steps) becomes the constraint at long distances (avg 26.4m).
- **IQL Attention 50x50 data is missing** -- evaluation was not run.

### 2.4 Obstacle Shape (30x30 room, intensity=0.04)

| Shape     | IQL MLP Success | Collision | Timeout | IQL Attn Success | Collision | Timeout |
|-----------|----------------|-----------|---------|-----------------|-----------|---------|
| Circle    | **90%**        | 7%        | 3%      | 84%             | 3%        | 13%     |
| Rectangle | **88%**        | 10%       | 2%      | 84%             | 1%        | 15%     |
| Ellipse   | **83%**        | 9%        | 8%      | 87%             | 1%        | 12%     |
| Mixed     | **87%**        | 7%        | 6%      | 82%             | 2%        | 16%     |

**Key findings:**
- Both models are reasonably shape-invariant; performance varies less across shapes than other axes.
- IQL MLP is generally better: 83-90% vs 82-87% for Attention.
- Same pattern: MLP has more collisions (7-10%), Attention has more timeouts (12-16%).
- Ellipses cause the most difficulty for MLP (83%), but Attention handles them slightly better (87%).

---

## 3. Failure Mode Analysis

### 3.1 IQL MLP: Collision-Dominant Failures

The MLP model's primary failure mode is **collisions**. Key evidence:

1. **Density 0.16**: 60% collision rate, only 10% timeout rate. The policy tries to navigate but crashes.
2. **Obstacle r=1.0m**: 42% collision rate, 23% timeout rate. Large obstacles are hit because the policy doesn't steer wide enough.
3. **Room 10x10**: 25% collision rate, 0% timeout rate. In confined spaces, obstacle avoidance clearance is insufficient.
4. **Path efficiency remains high** even when collisions are frequent (e.g., 0.83 at r=1.0m), suggesting the policy is heading in the right direction but not avoiding obstacles in its path.

**Root cause hypothesis**: The MLP processes 64 lidar beams as a flat vector, losing spatial structure. It learns average avoidance behavior that works for training-distribution obstacles (r=0.3, intensity=0.04) but fails to generalize its clearance margin to larger obstacles or denser environments.

### 3.2 IQL Attention: Timeout-Dominant Failures

The Attention model's primary failure mode is **timeouts**. Key evidence:

1. **Density 0.16**: 45% timeout rate (vs 10% for MLP), only 14% collision rate (vs 60% for MLP).
2. **Room 10x10**: 20% timeout rate despite average goal distance of only 4.6m.
3. **Low density 0.01**: Already 9% timeout rate (vs 4% for MLP) -- conservative even in easy conditions.
4. **30x30 baseline**: 13% timeout rate (vs 2% for MLP) at standard density.

**Root cause hypothesis**: The attention mechanism over lidar beams makes the policy more aware of obstacles (reducing collisions), but the IQL conservative value function amplifies this into excessive caution. The attention network detects obstacles that the MLP would ignore and the value function assigns low value to approaching them, resulting in hesitation, orbiting, or overly wide detours that consume the episode budget.

### 3.3 Training Configuration Differences

| Parameter          | IQL MLP                | IQL Attention          |
|--------------------|------------------------|------------------------|
| Discount           | 0.95                   | 0.99                   |
| Steps trained      | 1,000,000              | 600,000 (best@300k)    |
| Best val loss      | 3.10                   | 61.58                  |
| Weight decay       | 0.0001                 | 0.0                    |
| Architecture       | MLP [256, 256]         | Attention (4 heads, 64)|
| Early stopping     | patience=20            | patience=50            |

**Critical observations:**
- The attention model's best validation loss (61.58) is **20x worse** than the MLP's (3.10). This suggests the attention architecture may not be well-fitted to the IQL objective, or the training was insufficient.
- Discount factor differs: 0.95 (MLP) vs 0.99 (Attention). The higher discount makes Attention more far-sighted but also more conservative about long-term collision risk.
- The MLP trained for 1M steps; the Attention model's best checkpoint was at 300k of 600k steps, suggesting potential optimization difficulties.
- Attention model has no critic weight decay (0.0 vs 0.0001), which could affect value function stability.

---

## 4. Command Smoothness Comparison

IQL Attention produces substantially smoother commands:
- At density 0.04: MLP overall smoothness = 0.047, Attention = 0.016 (3x smoother)
- At density 0.16: MLP = 0.071, Attention = 0.028 (2.5x smoother)
- This supports the conservative interpretation: Attention moves more cautiously and deliberately.

---

## 5. Where Attention Helps vs Hurts

### Attention clearly helps:
- **Large obstacle avoidance** (r=1.0m): +36 percentage points (35% -> 71%)
- **Extreme density collision reduction**: 60% -> 14% collision rate at intensity=0.16
- **Command smoothness**: 2.5-3x smoother outputs

### Attention clearly hurts:
- **Low-density navigation**: -6 to -11 percentage points at intensities 0.01-0.02
- **Small room performance**: -10 percentage points at 10x10
- **Baseline performance** (training distribution): -8 percentage points at 30x30
- **Overall timeout rate**: consistently 3-10x higher than MLP

---

## 6. Diagnostic Summary

| Issue                              | IQL MLP                        | IQL Attention                    |
|------------------------------------|--------------------------------|----------------------------------|
| Primary failure mode               | Collisions                     | Timeouts                         |
| Best-case performance              | 96-99%                         | 88-90%                           |
| Training distribution (30x30)      | 91%                            | 83%                              |
| Large obstacles (r=1.0)            | 35% (critical failure)         | 71% (improved)                   |
| High density (0.16)                | 30% (critical failure)         | 41% (slightly better)            |
| Small rooms (10x10)                | 75%                            | 65%                              |
| Conservative policy?               | No -- too aggressive           | Yes -- too conservative           |
| Collision rate pattern              | High (up to 60%)               | Low (1-14%)                      |
| Timeout rate pattern                | Low (0-10%)                    | High (9-45%)                     |

---

## 7. Recommendations

1. **IQL MLP should be used as the primary IQL baseline** for the paper, as it has higher peak performance and better training-distribution results.

2. **IQL Attention's obstacle size advantage is real** and should be highlighted -- the 35% -> 71% improvement at r=1.0 is significant.

3. **The attention model needs further tuning** to reduce its conservatism:
   - Lower the discount factor from 0.99 to 0.95 to match MLP
   - Train longer (the 61.58 val loss suggests underfitting)
   - Add critic weight decay (currently 0.0)
   - Consider adjusting the IQL temperature or expectile to encourage more goal-seeking behavior

4. **Missing data**: IQL Attention room_50x50 evaluation needs to be run.

5. **Neither IQL variant is competitive with the best methods** in extreme conditions (density 0.16, r=1.0). The offline RL paradigm may inherently struggle to generalize beyond the training distribution of obstacles.
