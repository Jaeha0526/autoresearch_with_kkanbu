# PIL Trajectory Models Diagnosis: MLP and Attention

## 1. Executive Summary

Both PIL Trajectory models use behavioral cloning to predict 10-step trajectory waypoints from lidar+goal observations, with an A* planner providing expert demonstrations. The **Attention model achieves significantly better performance** in low-to-moderate difficulty conditions (96-99% vs 88-95% for MLP) but **collapses more catastrophically at extreme density** (30% vs 45% at density 0.16). The MLP model is consistently weaker but degrades more gracefully. Both models share a common failure mode: **collision is the dominant and nearly exclusive cause of failure** across all conditions. Neither model ever falls, and timeouts are essentially zero.

## 2. Model Architecture Comparison

| Property | MLP | Attention |
|----------|-----|-----------|
| Architecture | 3-layer MLP [512, 256, 128] | Lidar attention (4 heads) + goal MLP [64,64] + fusion MLP [512,256,128] |
| Parameters | 202,644 | 291,285 |
| Best val loss | 0.0750 | 0.0466 |
| Training steps | 340K (early stopped at 300K) | 140K (early stopped at 130K) |
| Dataset | astar_demos_30x30_v2_trajectories_h10.hdf5 | Same dataset |
| Output | 20-dim (10 waypoints x 2D) | Same output |
| Trajectory scale | 5.0 | 5.0 |
| LR | 0.005 | 0.001 |

Key insight: The attention model achieves **38% lower validation loss** (0.0466 vs 0.0750), converges faster (130K vs 300K steps), and uses only 44% more parameters. This substantially better trajectory prediction explains its higher baseline performance but does not prevent catastrophic failure at extreme density.

## 3. Performance by Condition

### 3.1 Obstacle Density (both models tested)

| Density | MLP SR | MLP Collision | Attn SR | Attn Collision | MLP Eff | Attn Eff |
|---------|--------|---------------|---------|----------------|---------|----------|
| 0.01 | 95% | 5% | 99% | 1% | 0.944 | 0.935 |
| 0.02 | 95% | 5% | 98% | 2% | 0.941 | 0.930 |
| 0.04 | 88% | 12% | 95% | 5% | 0.908 | 0.888 |
| 0.08 | 78% | 22% | 81% | 19% | 0.805 | 0.780 |
| **0.16** | **45%** | **55%** | **30%** | **68%** | **0.774** | **0.740** |

**Critical finding**: At density 0.16, the attention model (30%) performs 15 percentage points WORSE than MLP (45%). This is a reversal of the typical ordering. The attention model's collision rate of 68% (plus 2% timeout) is the highest of any condition tested.

### 3.2 Obstacle Size (MLP only -- attention data missing)

| Radius | MLP SR | MLP Collision | Path Efficiency |
|--------|--------|---------------|-----------------|
| 0.1 | 82% | 18% | 0.953 |
| 0.5 | 84% | 16% | 0.879 |
| 1.0 | 79% | 21% | 0.827 |

MLP degrades modestly with obstacle size. At radius 1.0, success drops by 13% vs radius 0.1 default, but the path efficiency decrease (0.953 -> 0.827) shows the model struggles more with detour planning around large obstacles.

### 3.3 Room Size (MLP only -- attention data missing)

| Room | MLP SR | MLP Collision | Path Efficiency | Avg TTG |
|------|--------|---------------|-----------------|---------|
| 10x10 | 91% | 9% | 0.863 | 278 |
| 20x20 | 93% | 7% | 0.894 | 530 |
| 30x30 | 89% | 11% | 0.899 | 809 |
| 40x40 | 93% | 7% | 0.927 | 997 |
| 50x50 | 90% | 10% | 0.924 | 1284 |

MLP shows remarkably stable performance across room sizes (89-93%), with collisions as the sole failure mode. The 10x10 room has slightly higher collision (9%) likely due to proportionally denser obstacle coverage relative to room area.

### 3.4 Obstacle Shape (both models tested)

| Shape | MLP SR | MLP Collision | Attn SR | Attn Collision |
|-------|--------|---------------|---------|----------------|
| Circle | 90% | 10% | 96% | 4% |
| Rectangle | 83% | 17% | 92% | 8% |
| Ellipse | 87% | 13% | 96% | 4% |
| Mixed | 87% | 12% | 94% | 6% |

Both models handle circles best and rectangles worst. Attention maintains a consistent ~6-9 percentage point advantage. Rectangles are harder because the lidar signatures have sharper angular discontinuities that the trajectory predictor must handle.

## 4. Failure Mode Analysis

### 4.1 Collision is the Universal Failure Mode

Across ALL conditions for both models:
- **100% of failures are collisions** (with 2 timeout exceptions in attention at density 0.16)
- **Zero falls** in any condition
- **Zero timeouts** (except the 2 above)

This indicates the trajectory planning is fundamentally sound for path-finding, but the models lack sufficient obstacle clearance margins when navigating through tight gaps.

### 4.2 Distance-Dependent Failure at High Density

At density 0.16:

**MLP**: Success drops from 60% (0-5m) to 44% (15-20m) to 18.8% (20-25m), with an anomalous spike to 66.7% at 25-30m (small sample n=3).

**Attention**: Success drops monotonically from 60% (0-5m) to 44% (5-10m) to 23.8% (10-15m) to 20% (15-20m) to 18.8% (20-25m) to **0% (25-30m)**. The decay is steeper and more systematic than MLP.

This pattern shows that longer trajectories through dense environments compound collision probability -- each additional obstacle encounter adds cumulative collision risk.

### 4.3 Trajectory Behavior from Individual Episodes

**Episode 15 (density 0.16, 10.9m initial distance)**:
- Both MLP and Attention: COLLISION. The trajectory barely moves at all -- the robot starts near the top-right corner and immediately collides with nearby obstacles. Final distances of 12.28m (MLP) and 11.34m (Attn) are actually GREATER than or close to the initial distance, meaning the robot moved away or sideways before colliding.
- Diagnosis: In extremely dense local obstacle configurations, neither model can find even a starting direction.

**Episode 36 (density 0.16, 21.9m initial distance)**:
- Both: COLLISION. The robot starts at (-8, 8.5) heading toward goal at (-13, -13). Both take similar initial paths curving left/down but collide mid-route. MLP gets closer (final dist 6.84m) than Attention (11.81m).
- Diagnosis: At long distances through dense obstacles, the attention model collides earlier, consistent with its steeper distance-dependent decline.

**Episode 59 (density 0.16, 13.6m)**:
- MLP: COLLISION (final dist 5.83m) -- takes a direct path toward goal but collides on approach.
- **Attention: SUCCESS** (1226 steps, final dist 0.49m) -- takes a wide detour south through less dense areas, demonstrating superior path-planning when it works.
- Diagnosis: Attention's trajectory predictions sometimes find creative detour routes, but the aggressive maneuvering also leads to more collisions in other cases.

**Episode 78 (density 0.16, 19.1m)**:
- MLP: COLLISION (final dist 4.88m) -- takes a relatively straight path but collides near the obstacle cluster.
- Attention: COLLISION (final dist 8.43m) -- shows distinctive **looping behavior** around obstacles, circling in place before eventually colliding. The loop pattern indicates the trajectory predictor getting trapped in local minima between obstacles.
- Diagnosis: Attention shows more complex but sometimes counterproductive maneuvering.

**Episode 96 (density 0.16, 18.8m)**:
- MLP: COLLISION (final dist 4.19m) -- navigates substantially toward goal but collides in the last stretch.
- **Attention: SUCCESS** (1668 steps) -- takes a very wide detour, arcing far north before coming back down to the goal, successfully avoiding all obstacles.

## 5. Command Distribution Analysis

At density 0.16:

**MLP**: Forward velocity mean=0.930, std=0.268. Notable bimodal distribution with a secondary peak around 0.3 (slow creeping) alongside the primary peak near 1.05-1.1. Angular velocity std=0.516 with a fairly flat spread.

**Attention**: Forward velocity mean=0.979, std=0.214. More concentrated around high speeds (peak at 1.1) with fewer low-speed instances. Angular velocity std=0.475, slightly narrower.

Key difference: **Attention maintains higher speeds** even in dense environments, which contributes to both its efficiency when successful AND its higher collision rate. The MLP's greater tendency to slow down (visible in the bimodal vx distribution) provides more reaction time to avoid obstacles.

## 6. Root Cause Analysis

### 6.1 Why Attention Fails Worse at Extreme Density

The attention model's advantage (better trajectory prediction from lidar attention patterns) becomes a liability at extreme density because:

1. **Overconfidence in trajectory predictions**: Lower training loss (0.0466 vs 0.0750) means the model learned to predict expert A* trajectories more accurately, but these trajectories assume perfect execution. At extreme density, small execution errors compound.

2. **Higher speed maintenance**: The attention model keeps higher forward velocity even in dense areas (mean vx 0.979 vs 0.930), giving less reaction time.

3. **More aggressive maneuvering**: The episode-level analysis shows attention taking wider detours and more complex trajectories. When these work, they achieve success; when the gaps are too tight, the aggressive turns cause collision.

4. **Looping failure mode**: Attention uniquely exhibits circular looping behavior when trapped between obstacles (episode 78), wasting time and eventually colliding.

### 6.2 Why MLP Fails Less Catastrophically at Extreme Density

1. **Simpler, more conservative trajectories**: The MLP's higher validation loss means rougher trajectory predictions, but these tend to be more direct and less aggressive.
2. **Speed modulation**: The bimodal vx distribution shows MLP sometimes slows significantly, providing more collision avoidance margin.
3. **Shorter committed trajectories**: Without the attention mechanism's confident detour planning, MLP attempts more direct paths with fewer turns, reducing the per-maneuver collision risk.

### 6.3 Common Limitations (Both Models)

1. **No lidar safety layer**: Both configs show `use_lidar_safety: false`, meaning there is no reactive collision avoidance override. The trajectory predictor is the sole controller.
2. **Training distribution mismatch**: Expert demos were collected in 30x30 rooms with default density (0.04). Density 0.16 is 4x the training density -- the A* planner can still find paths, but the learned trajectory predictor has never seen such dense configurations.
3. **No lateral velocity**: Both models output vy=0 always. The robot cannot sidestep, limiting evasive maneuvering in tight spaces.
4. **Fixed lookahead**: `lookahead_index: 5` with `trajectory_horizon: 10` means the controller follows the 5th waypoint. In dense environments, this may commit to paths that become blocked by the time execution reaches that point.

## 7. Attention Data Gaps

The attention model is **missing generalizability data for obstacle_size and room_size**. Only density and shape experiments were run. This limits head-to-head comparison. The MLP data suggests these conditions are relatively benign (79-93% success), so the attention model would likely perform well there too, but the data gap should be filled.

## 8. Key Takeaways

1. **PIL Trajectory Attention is the stronger model overall** for low-to-moderate difficulty (94-99% success rate), with ~6-9 percentage points advantage over MLP.

2. **The critical weakness is extreme obstacle density** (0.16), where both models collapse but attention fails worse (30% vs 45%). This is the single biggest vulnerability.

3. **All failures are collisions** -- the models never fall or timeout, indicating the core path-planning logic works but obstacle clearance is insufficient.

4. **Enabling lidar safety** could be a straightforward intervention to reduce collision rates, especially in dense environments where the trajectory predictions are unreliable.

5. **The attention model trades robustness for performance**: Its more confident, aggressive trajectories yield better results when obstacles are manageable but cause more catastrophic failure when obstacle density exceeds training distribution.

6. **Training data augmentation with higher densities** would likely improve both models' extreme-density performance, as the current training set only covers density 0.04 environments.
