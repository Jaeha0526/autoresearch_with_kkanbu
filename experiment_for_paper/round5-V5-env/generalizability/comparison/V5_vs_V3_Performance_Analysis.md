# V5 vs V3 Performance Analysis: Unexpected Performance Regression

## Executive Summary

**CRITICAL FINDING**: V5 environment shows a significant **18.9% performance degradation** compared to V3, despite theoretical improvements including velocity smoothness penalties and action history observations.

- **V3 Pure RL**: 95.0% success rate  
- **V5 Pure RL (Best)**: 77.0% success rate
- **Performance Drop**: -18.9% success rate

## Environment Differences: V3 → V5

### Key Changes in V5 Environment

#### 1. **Velocity Smoothness Penalty**
V5 introduces a velocity smoothness reward term to encourage smoother navigation:

```
velocity_smoothness_penalty = -λ * Σ|v_t - v_{t-1}|²
```

Where:
- `λ` = smoothness penalty weight (1.0 in V5)
- `v_t` = velocity command at timestep t  
- `v_{t-1}` = previous velocity command
- Penalty applied to all three velocity components: [v_x, v_y, v_yaw]

**Goal**: Reduce jerky, oscillatory motions for more human-like navigation.

#### 2. **Action History in Observations**
V5 expands observations to include previous actions for temporal awareness:

```
Observation Space:
V3: 66D → [LIDAR (64D), goal_info (2D)]
V5: 75D → [LIDAR (64D), goal_info (2D), action_history (9D)]
```

Where:
- `action_history = [a_{t-1}, a_{t-2}, a_{t-3}]` 
- Each action `a_i = [v_x, v_y, v_yaw]` (3D)
- Total action history: 3 actions × 3 components = 9D

**Goal**: Enable policy to consider recent actions for better temporal consistency and planning.

#### 3. **Combined Impact**
- **Observation complexity**: 66D → 75D (+14% dimensionality)
- **Reward structure**: Added velocity smoothness term to existing rewards
- **Expected benefits**: Smoother trajectories + temporal awareness = better performance

## Detailed Performance Comparison (30×30 Room)

### Success Rates by Algorithm

| Algorithm | Environment | Success Rate | Training Date | Checkpoint Steps |
|-----------|-------------|--------------|---------------|------------------|
| **V3 Pure RL** | V3 (66D obs) | **95.0%** | Earlier baseline | - |
| **V3 Privileged RL** | V3 (66D obs) | **93.0%** | Earlier baseline | - |
| V5 Pure RL | V5 (75D obs) | 77.0% | Apr 9 01:49 | 402,739,200 steps |
| V5 Pure RL | V5 (75D obs) | 71.0% | **Apr 9 07:52** | 298,188,800 **(+402M from base)** |
| V5 Privileged RL | V5 (75D obs) | 74.0% | Apr 9 07:29 | 506,880,000 steps |

**Note**: The Apr 9 07:52 Pure RL model received extended training (continuing from the Apr 9 01:49 checkpoint), making it the most extensively trained V5 Pure RL model (~700M total steps).

### Core Safety & Performance Metrics

| Metric | V3 Pure RL | V5 Pure RL (Best) | Change |
|--------|------------|------------------|---------|
| **Success Rate** | 95.0% | 77.0% | **-18.9%** ⚠️ |
| **Collision Rate** | 1.0% | 17.0% | **+1600%** ⚠️ |
| **Fall Rate** | 4.0% | 6.0% | +50% |
| **Time to Goal** | 565s | 503s | **-11%** ✅ |
| **Path Efficiency** | 95.0% | 88.2% | **-7.2%** ⚠️ |

## Command Smoothness Analysis

**✅ V5 ACHIEVED ITS GOAL**: Velocity smoothness penalty worked as intended.

| Smoothness Metric | V3 Pure RL | V5 Pure RL | Improvement |
|-------------------|------------|------------|-------------|
| **Overall Smoothness** | 0.096 | 0.042 | **56% smoother** ✅ |
| **VX Variation** | 0.027 | 0.019 | 30% smoother |
| **VY Variation** | 0.080 | 0.034 | 58% smoother |
| **Vyaw Variation** | 0.181 | 0.072 | **60% smoother** |

## Key Findings & Hypotheses

### 🔍 What Worked in V5
1. **Velocity Smoothness**: 56% improvement in command smoothness
2. **Speed**: 11% faster time to goal  
3. **Action History**: Successfully integrated 3 previous actions into observations

### ⚠️ What Failed in V5
1. **Success Rate**: Massive 18.9% drop despite improvements
2. **Safety**: 1600% increase in collision rate (1% → 17%)
3. **Path Quality**: 7.2% drop in path efficiency
4. **Robustness**: Worse performance across all V5 variants

### 🤔 Root Cause Hypotheses

#### 1. **Velocity Smoothness Penalty Too Aggressive**
- **Evidence**: 56% smoother commands but 1600% more collisions
- **Theory**: Smoothness constraint prevents necessary evasive maneuvers
- **Impact**: Robot becomes overly conservative, unable to dodge obstacles effectively

#### 2. **Action History Information Overload**
- **Evidence**: V5 uses 75D observations (V3: 66D) including 3 previous actions
- **Theory**: Policy struggles to process additional temporal information
- **Impact**: Delayed or confused responses to immediate threats

#### 3. **Training Duration Paradox**
- **Evidence**: Most extensively trained V5 Pure RL model (~700M total steps, Apr 9 07:52) has **worse** performance (71%) than the base training model (77%, Apr 9 01:49)
- **Theory**: **Overtraining** or fundamental design issues prevent improvement with more training
- **Impact**: Extended training actually **degrades** performance, suggesting architectural/reward problems

#### 4. **Environment/Hyperparameter Misalignment**
- **Evidence**: All V5 algorithms (pure & privileged) underperform V3 counterparts despite >400M training steps
- **Theory**: Learning rates, network architecture, or training schedule not optimized for expanded observation space
- **Impact**: Suboptimal policy learning across all training approaches

#### 5. **Observation Space Dimensionality Curse**
- **Evidence**: 66D → 75D observation space expansion with worse performance despite more training
- **Theory**: Higher dimensional space requires different architecture, not just more training time
- **Impact**: Architectural mismatch for expanded observation space

### 📊 Performance by Distance Analysis

Success rates by goal distance show V3 consistently outperforms V5:

| Distance Range | V3 Pure RL | V5 Pure RL | Gap |
|----------------|------------|------------|-----|
| 0-5m | 100% | 100% | 0% |
| 5-10m | 100% | 80% | -20% |
| 10-15m | 88% | 82% | -6% |
| 15-20m | 96% | 77% | -19% |
| 20-25m | 90% | 64% | -26% |
| 25-30m | 100% | 25% | **-75%** |

**Pattern**: V5 degrades rapidly with distance, especially beyond 20m.

## Recommendations

### 🔧 Immediate Actions

1. **Reduce Velocity Smoothness Penalty**
   - Current penalty may be preventing necessary obstacle avoidance
   - Test with 50% reduced smoothness weight

2. **Action History Ablation Study**  
   - Train V5 without action history (back to 66D)
   - Isolate impact of temporal information vs smoothness penalty

3. **Hyperparameter Retuning**
   - Learning rate adjustment for expanded observation space
   - Network architecture optimization for 75D inputs

### 🔬 Deeper Investigation

1. **Policy Visualization**
   - Compare V3 vs V5 navigation paths around obstacles
   - Analyze decision-making differences at collision points

2. **Training Curve Analysis**
   - Check if V5 models fully converged
   - Compare sample efficiency between V3 and V5

3. **Observation Utilization Analysis**
   - Verify if action history is being used by the policy
   - Gradient/attention analysis on historical action components

### 🎯 Alternative Approaches

1. **Gradual Smoothness Introduction**
   - Start with V3 performance, gradually increase smoothness penalty
   - Use curriculum learning for smoothness constraints

2. **Separate Smoothness Post-Processing**
   - Train policy without smoothness penalty
   - Apply smoothing as post-processing filter

3. **Hybrid Architecture**
   - Separate networks for immediate navigation vs trajectory planning
   - Combine reactive (V3-like) with planned (smooth) behaviors

## Conclusions

The V5 environment **successfully achieved its design goal** of smoother navigation (56% improvement) but at an **unacceptable cost** to safety and success rates (-18.9% success, +1600% collisions).

**Key Insight**: The trade-off between smoothness and performance is **not favorable**. The velocity smoothness penalty appears to fundamentally compromise the robot's ability to navigate safely around obstacles.

**Next Steps**: Focus on understanding why smoothness and obstacle avoidance are incompatible in the current formulation, and develop approaches that can achieve both goals simultaneously.

---

*Report Generated: April 9, 2026*  
*Analysis Period: V3 vs V5 Environment Comparison*  
*Data Sources: experiment_for_paper/round4-V3-env & round5-V5-env*