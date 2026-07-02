# Diagnosis: Online RL Models (Pure RL and Privileged RL)

## 1. Executive Summary

Both Pure RL and Privileged RL achieve 96% success on their training distribution (30x30 room, intensity 0.04, circle radius 0.3) but exhibit three systematic failure patterns: (1) degradation in large rooms driven by timeout and fall failures at long distances, (2) catastrophic failure on small obstacles (radius 0.1) driven overwhelmingly by collisions, and (3) moderate degradation at high density (intensity 0.16). Privileged RL's waypoint-following advantage provides a meaningful boost in large rooms (89% vs 81%) but offers no help -- and slightly hurts -- on small obstacle avoidance.

## 2. Models Under Analysis

| Model | Strategy | Waypoint Reward | Training Room | Training Intensity | Training Radius |
|-------|----------|-----------------|---------------|--------------------|-----------------|
| Pure RL | pure_rl | waypoint_progress=0 | 30x30 | 0.04 | 0.3 |
| Privileged RL | privileged_rl | waypoint_progress=10 | 30x30 | 0.04 | 0.3 |

**Key architectural difference**: Privileged RL uses an A* planner to generate waypoints and receives a waypoint_progress reward (scale=10) for following them. Pure RL navigates solely from its 66D observation (lidar + proprioception + goal direction) with no planner guidance.

## 3. Default Performance (30x30, intensity 0.04, radius 0.3)

| Metric | Pure RL | Privileged RL |
|--------|---------|---------------|
| Success Rate | 96.0% | 96.0% |
| Collision Rate | 1.0% | 2.0% |
| Fall Rate | 3.0% | 0.0% |
| Timeout Rate | 3.0% | 2.0% |
| Mean Time to Goal | 561 steps | 600 steps |
| Path Efficiency | 0.952 | 0.944 |
| Command Smoothness | 0.095 | 0.079 |

**Observation**: On the training distribution, both models perform identically in success rate. Pure RL is slightly faster (561 vs 600 steps) and more path-efficient, but Privileged RL produces smoother commands and has zero falls. Privileged RL trades speed for stability.

## 4. Room Size Generalizability

### 4.1 Success Rates

| Room Size | Pure RL | Privileged RL | Delta (Priv - Pure) |
|-----------|---------|---------------|---------------------|
| 10x10 | **97.0%** | 91.0% | -6.0% |
| 30x30 | 95.0% | 94.0% | -1.0% |
| 50x50 | 81.0% | **89.0%** | +8.0% |

### 4.2 Failure Mode Breakdown

| Condition | Model | Collisions | Falls | Timeouts |
|-----------|-------|------------|-------|----------|
| 10x10 | Pure RL | 0 | 1 | 3 |
| 10x10 | Privileged RL | **9** | 0 | 0 |
| 50x50 | Pure RL | 2 | 7 | **17** |
| 50x50 | Privileged RL | 0 | 6 | **11** |

### 4.3 Diagnosis: Room Size

**Pure RL at 10x10 (97%)**: Near-perfect. Short distances (mean 4.6m, max 9.2m) are well within the training horizon. Only ~14 obstacles in 10x10 at intensity 0.04. The 3% failure is from timeouts (possibly wall-hugging behavior near boundaries) and 1 fall.

**Privileged RL at 10x10 (91%)**: Notably worse than Pure RL. All 9 failures are collisions, zero timeouts. The A* planner generates waypoints in a small room where obstacles are relatively close to boundaries. The robot follows waypoints that may lead it through tight gaps near obstacles, whereas Pure RL's reactive lidar-based avoidance handles small, obstacle-light rooms more nimbly. The Privileged RL's path efficiency drops significantly (0.846 vs 0.957 for Pure RL), indicating it takes circuitous waypoint-following paths that bring it close to obstacles unnecessarily in confined spaces.

**Pure RL at 50x50 (81%)**: The dominant failure mode is **timeouts** (17/26 failures = 65%). With mean initial distance of 26.4m and max of 55.5m, many episodes require traveling 30-40m+ through obstacles. The success-by-distance curve shows clear degradation: 100% at 0-15m, then drops to 67% at 15-20m and 30-35m. The 3000-step (60s) episode length becomes insufficient for long traversals through dense obstacle fields. Falls (7) also increase, suggesting locomotion instability during extended navigation. Command smoothness worsens substantially (vyaw variation: 0.312 vs 0.038 in 10x10), indicating frequent course corrections that destabilize the robot.

**Privileged RL at 50x50 (89%)**: Better than Pure RL by 8 percentage points. The A* planner provides a clear advantage at long distances: it maintains 100% success out to 25m (vs Pure RL's 67% drop at 15-20m). The planner gives the agent a global path to follow, avoiding the "lost wandering" that causes Pure RL timeouts. However, degradation still occurs beyond 30m (83% at 30-35m, 73% at 35-40m, 60% at 45-50m). Timeouts remain the dominant failure (11/11 non-fall failures).

**Root cause -- large rooms**: The training environment is 30x30 with max distances around 32m. In a 50x50 room, distances up to 55m are encountered -- far outside the training distribution. Both models suffer from:
1. **Episode length ceiling**: 3000 steps (60s) at max speed 1.5 m/s = 90m theoretical, but obstacle avoidance adds substantial detours. For 40m+ distances, this becomes tight.
2. **Accumulated error over long horizons**: Small heading errors compound over longer trajectories, leading to wandering (Pure RL) or suboptimal waypoint tracking (Privileged RL).
3. **Locomotion fatigue**: Fall rates increase in large rooms (7% Pure RL, 6% Privileged RL vs 1-3% at 30x30), suggesting the low-level controller degrades during prolonged high-speed navigation with frequent turning.

## 5. Obstacle Density Generalizability

**Important confound**: All intensity tests are evaluated in **50x50 rooms**, not 30x30. This means density results are confounded with the large-room degradation analyzed in Section 4.

### 5.1 Success Rates (50x50 room)

| Intensity | Pure RL | Privileged RL | Notes |
|-----------|---------|---------------|-------|
| 0.01 | 79.0% | 78.0% | Sparse obstacles |
| 0.02 | 78.0% | 80.0% | |
| 0.04 (default) | 81.0% | 85.0% | Training density |
| 0.08 | 71.0% | 74.0% | |
| 0.16 | 61.0% | 56.0% | Very dense |

### 5.2 Failure Mode Analysis

**Low density (0.01-0.02)**: Both models achieve only ~78-80% despite very few obstacles. This confirms the large-room problem is the primary bottleneck -- even with almost no obstacles, the 50x50 room causes ~20% failure. Fall rates are highest at low density (Pure RL: 17% at 0.01, Privileged RL: 20% at 0.01), suggesting the robot runs at high speed in open spaces and destabilizes. Without obstacles forcing deceleration, the agent overshoots or falls during long-distance high-speed runs.

**Medium density (0.04)**: Matches room-size 50x50 evaluation. Both models' peak performance at training density is a sign of distribution match.

**High density (0.08-0.16)**: Collision rates spike dramatically -- Pure RL 12% at 0.08, 17% at 0.16; Privileged RL 11% at 0.08, **28% at 0.16**. Privileged RL's collision rate exceeds Pure RL's at the highest density, a reversal. The A* planner generates paths through gaps that exist in the abstract grid but may be too tight for the physical robot (robot_radius=0.3, grid_resolution=0.2). Pure RL's reactive lidar avoidance is more conservative.

**Interesting pattern**: Fall rates decrease as density increases (Pure RL: 17% at 0.01 -> 4% at 0.16). Obstacles force slower, more cautious navigation that actually stabilizes locomotion.

### 5.3 True Density Signal (Controlling for Room Size)

Comparing intensity 0.04 in 30x30 vs 50x50 rooms isolates the room-size effect:
- Pure RL: 95% (30x30) vs 81% (50x50) = -14% from room size alone
- Privileged RL: 94% (30x30) vs 85% (50x50) = -9% from room size alone

The density sweep from 0.04 to 0.16 within 50x50 adds another -20% (Pure RL) or -29% (Privileged RL) from density alone.

## 6. Obstacle Size (Circle Radius) Generalizability

### 6.1 Success Rates (50x50 room, intensity 0.04)

| Radius | Pure RL | Privileged RL | Notes |
|--------|---------|---------------|-------|
| 0.1 (small) | **36.0%** | **34.0%** | Catastrophic failure |
| 0.3 (default) | 81.0% | 85.0% | Training size |
| 0.5 | 81.0% | 80.0% | |
| 1.0 (large) | 64.0% | 51.0% | |

### 6.2 The Small Obstacle Catastrophe (radius=0.1)

This is the most dramatic failure across both models. At radius 0.1:

**Failure breakdown**:
- Pure RL: 49 collisions, 15 falls, 15 timeouts (out of 100 episodes)
- Privileged RL: 59 collisions, 7 falls, 7 timeouts (out of 100 episodes)

**Collision dominates overwhelmingly** -- 62% of all failures for Pure RL, 81% for Privileged RL.

**Root cause analysis**:

1. **Lidar resolution vs obstacle size**: The lidar has 64 beams over 360 degrees = 5.625 degrees per beam. At the lidar max range of 10m, the angular resolution means each beam covers ~1m of arc width. An obstacle of radius 0.1m (diameter 0.2m) at 5m distance subtends only ~2.3 degrees -- it could easily fit between two lidar beams entirely undetected. Even at 2m, the obstacle subtends only 5.7 degrees, roughly one beam width. The lidar literally cannot reliably see these obstacles.

2. **Obstacle count explosion**: At intensity 0.04 in a 50x50 room with radius 0.1, the formula yields ~3,183 obstacles, but the max_obstacles cap is 300. Even with the cap, 300 tiny obstacles densely scattered across 2500 sq meters create a minefield that the sparse lidar cannot map.

3. **Training distribution mismatch**: The model was trained exclusively on radius=0.3 obstacles, which are 3x larger and always detectable by the 64-beam lidar.

4. **Distance-dependent collapse**: Success drops from 100% at 0-10m to 33% at 15-20m and 0% at 40m+. Every additional meter of travel through the invisible minefield compounds collision probability.

### 6.3 Large Obstacles (radius=1.0)

| Failure Type | Pure RL | Privileged RL |
|-------------|---------|---------------|
| Collisions | 11 | 18 |
| Falls | 1 | 0 |
| Timeouts | **25** | **31** |

Large obstacles (radius=1.0) cause a different failure mode: **timeouts dominate** (69% for Pure RL, 63% for Privileged RL). With 0.04 intensity, large obstacles block more physical space, creating maze-like configurations. The A* planner path becomes longer and more convoluted. Privileged RL actually performs worse (51% vs 64%) because the planner may generate paths that are technically valid on the grid but require many waypoint transitions, and the 3000-step budget runs out. Collision rates also increase because the robot's 0.3m radius must navigate around 1.0m radius obstacles -- the gap tolerance is smaller relative to the obstacle size.

## 7. Pure RL vs Privileged RL: Comparative Analysis

### 7.1 Where Privileged RL Wins

| Scenario | Advantage | Mechanism |
|----------|-----------|-----------|
| 50x50 room | +8% (89 vs 81%) | A* planner prevents wandering at long distances |
| Fall prevention | Consistently lower | Waypoint following produces smoother, more stable locomotion |
| Command smoothness | ~17% smoother overall | Waypoint targets reduce oscillatory corrections |

### 7.2 Where Pure RL Wins

| Scenario | Advantage | Mechanism |
|----------|-----------|-----------|
| 10x10 room | +6% (97 vs 91%) | Reactive avoidance handles confined spaces better than planner |
| High density (0.16) | +5% (61 vs 56%) | Reactive lidar avoidance more conservative than planner at tight gaps |
| Large obstacles (r=1.0) | +13% (64 vs 51%) | Not dependent on planner paths that become long/complex |
| Speed | ~7% faster mean time | No waypoint overhead |

### 7.3 Fundamental Tradeoff

Privileged RL's A* planner provides a **global planning advantage** that helps at long distances (large rooms) where the reactive Pure RL agent gets lost. However, the planner becomes a **liability** when:
- The environment is small/confined (10x10): planner paths are unnecessarily complex
- Obstacles are very dense (0.16): planner routes through gaps that are physically passable on the grid but risky for the real robot
- Obstacles are large (r=1.0): planner paths become very long, exceeding the episode budget
- Obstacles are tiny (r=0.1): both fail equally because the fundamental lidar sensing limitation affects both

## 8. Summary of Root Causes

### 8.1 Primary Failure: Long-Distance Navigation (Large Rooms)

**Cause**: Both models trained on 30x30 rooms (max ~32m distances). In 50x50 rooms with distances up to 55m, accumulated errors, episode timeout, and locomotion instability cause 10-20% degradation.

**Evidence**:
- Pure RL success drops from 100% (0-15m) to 67% (15-20m) in 50x50
- Privileged RL maintains 100% to 25m but drops to 60% at 45-50m
- Timeout is the dominant failure mode (65% of failures in Pure RL 50x50)

### 8.2 Primary Failure: Small Obstacle Detection

**Cause**: 64-beam lidar cannot reliably detect obstacles with radius 0.1m (smaller than a single beam's angular resolution at moderate range).

**Evidence**:
- 49% collision rate (Pure RL) at radius 0.1 vs 2% at radius 0.3
- Both models fail equally (~35%), confirming this is a sensing limitation, not a planning limitation
- Success-by-distance shows compounding collision probability with travel distance

### 8.3 Secondary Failure: High-Density Collision Avoidance

**Cause**: Training density (0.04) provides moderate obstacle spacing. At 4x density (0.16), narrow passages exceed the models' avoidance capabilities. Privileged RL's planner is especially vulnerable because grid-based paths do not account for the robot's dynamic constraints.

**Evidence**:
- Privileged RL collision rate jumps to 28% at intensity 0.16 (vs 2% at 0.04)
- Pure RL collision rate at 17% is lower, suggesting reactive avoidance is more conservative

### 8.4 Secondary Failure: Locomotion Instability at Speed

**Cause**: In sparse environments (low density, small rooms), the agent runs at sustained high speed without deceleration cues from obstacles. Extended high-speed locomotion with rapid turning causes the low-level controller to fall.

**Evidence**:
- Fall rates are highest at low density (17-20% at intensity 0.01) and lowest at high density (1-4% at intensity 0.16)
- Pure RL has higher fall rates than Privileged RL across the board (waypoint following moderates speed)

## 9. Recommendations

1. **Increase episode length for large rooms**: Scale episode budget proportionally to room diagonal (e.g., 5000 steps for 50x50)
2. **Train on varied room sizes**: Include 10x10 to 50x50 rooms during training for distribution coverage
3. **Higher lidar resolution for small obstacles**: 128+ beams would improve detection of r=0.1 obstacles; alternatively, train with varied obstacle sizes
4. **Speed regularization**: Add a reward penalty for sustained high speed without nearby obstacles to reduce falls in open spaces
5. **Planner-aware collision margin**: Increase the grid resolution or robot radius buffer in the A* planner to prevent routing through tight physical gaps
