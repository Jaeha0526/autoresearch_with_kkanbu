# MAF0 Oscillatory Indecision: Problem Analysis & Proposed Solutions

## Background

We introduced `min_alignment_factor=0.0` (MAF0) to allow in-place rotation during
evaluation. The original value (MAF=0.3) forces at least 30% forward speed even
when the robot is misaligned with the goal, preventing it from stopping to turn.

MAF0 was motivated by the observation that in dense obstacle fields, the robot
sometimes needs to turn sharply without drifting forward into obstacles.

## The Problem: Oscillatory Indecision at High Density

### Observation

At high obstacle density (0.08-0.16 trees/m^2), the MAF0 policy exhibits a
pathological oscillatory behavior: the robot stops (vx -> 0) and rapidly alternates
between turning left and right, making no progress.

Quantitative analysis from `analyze/rotation_analysis.json`:

| Density | Time in In-Place Rotation | % Oscillatory (of in-place) | Success Rate |
|---------|--------------------------|----------------------------|--------------|
| 0.01    | 4.2%                     | 46%                        | 96%          |
| 0.02    | 4.6%                     | 51%                        | 98%          |
| 0.08    | 12.2%                    | **89%**                    | 84%          |
| 0.16    | 24.5%                    | **97%**                    | 38%          |

At density 0.16, the robot spends ~25% of its time in near-zero-speed rotation,
and 97% of that is oscillatory rather than deliberate. Failed episodes average
28.2% in-place time with 82.5% oscillatory, vs successful episodes at 5.4%.

The original MAF=0.3 does not exhibit this problem because the forced forward
motion naturally breaks the oscillation cycle.

### Failure Mode Shift

MAF0 trades collision failures for timeout failures:

| Density 0.16 | Original (MAF=0.3) | MAF0 (MAF=0.0) |
|-------------|---------------------|-----------------|
| Success     | 42%                 | 38%             |
| Collision   | **57%**             | 39%             |
| Timeout     | 1%                  | **23%**         |

MAF0 does reduce collisions (-18pp) by allowing the robot to stop, but converts
that into timeouts from oscillatory indecision, with no net success improvement.

### Root Cause

The oscillation is a **feedback loop** caused by three interacting factors:

1. **Symmetric obstacle configurations**: At high density, the robot frequently
   encounters situations where paths to the left and right are roughly equally
   viable. The trajectory predictor marginalizes between them.

2. **Memoryless policy**: The `LIDARAttentionTrajectoryNetwork` takes only the
   current 66D observation (2D goal + 64D LIDAR). It has no memory of its
   previous prediction or action. Each timestep is an independent decision.

3. **Ability to stop (MAF=0)**: When the robot stops (vx -> 0), its position
   barely changes, so the LIDAR readings remain nearly identical. The policy
   receives almost the same input and makes another marginal decision — this time
   possibly in the opposite direction.

With MAF=0.3, the robot is forced to move forward ~0.2-0.3 m/s. This changes
the robot's position enough that the LIDAR input changes meaningfully each step,
naturally breaking symmetry. The robot "commits" to whichever direction it was
leaning by physically moving past the ambiguous zone.

**Analogy**: Buridan's donkey starving between two equidistant bales of hay.
MAF=0.3 gives the donkey a constant push forward, so it inevitably gets closer
to one bale.

### Where It Happens in Code

The pure pursuit controller (`src/navigation/planning/pure_pursuit_expert_vmap.py`,
lines 93-105) computes forward speed as:

```python
vx_normal = desired_speed * jnp.maximum(alignment, min_alignment_factor)
```

With `min_alignment_factor=0.0`, `alignment = cos(yaw_error)` can drive vx to 0
when the robot faces perpendicular to the goal. The trajectory predictor's
waypoints determine the lookahead goal, and when they oscillate, the alignment
oscillates, and vx repeatedly drops to zero.

---

## Proposed Solutions

We want to keep in-place rotation capability (MAF=0.0) while eliminating the
oscillatory indecision. Two approaches are outlined below: a lightweight
post-hoc fix (no retraining) and a principled architectural fix (requires
retraining).

---

### Option 1: Exponential Moving Average (EMA) on Commands

**Effort**: No retraining. ~10 lines in pure pursuit controller.

**Idea**: Apply temporal smoothing to the vyaw command output, adding inertia
that prevents rapid direction changes.

```python
# In the evaluation loop (evaluator.py), after pure_pursuit_action():
alpha = 0.15  # smoothing factor (0 = no smoothing, 1 = no memory)
vyaw_smoothed = alpha * vyaw_new + (1 - alpha) * vyaw_prev
```

**How it resolves oscillation**: Once the robot starts turning left (positive
vyaw), the EMA resists switching to right. The robot commits to one direction
for several timesteps, during which the LIDAR input changes enough (even at
low speed) to resolve the ambiguity.

**Parameters to tune**:
- `alpha` (smoothing factor): Lower = more inertia, slower response. Range 0.05-0.3.
  - alpha=0.05: very smooth, ~20-step lag (~0.4s). May be too sluggish for
    obstacle avoidance.
  - alpha=0.15: moderate smoothing, ~7-step effective window (~0.14s).
    Good starting point.
  - alpha=0.30: light smoothing, ~3-step window. May not fully prevent oscillation.
- Could also smooth vx for additional stability.

**Pros**:
- Zero retraining cost
- Trivial to implement and tune
- Preserves in-place rotation capability (just prevents rapid flipping)

**Cons**:
- Introduces lag in legitimate turning maneuvers (delayed obstacle response)
- Fixed smoothing parameter may be too aggressive in some scenarios and too
  weak in others
- Doesn't address the root cause (memoryless policy)

**Implementation location**: `src/navigation/evaluation/evaluator.py`, in the
evaluation step loop where commands are applied. Add a state variable for
`prev_vyaw` and apply EMA before sending to the locomotion controller.

---

### Option 2: Observation History (Recurrent/Stacked Input)

**Effort**: Requires retraining. Moderate code changes to network and data pipeline.

**Idea**: Augment the policy's observation with recent history, so it can learn
temporal consistency. Two sub-approaches:

#### Option 2a: Frame Stacking

Stack the last K observations (LIDAR + goal) as input:

```
Current input:  [goal_2D, lidar_64D]                    = 66D
Stacked (K=3):  [goal_2D, lidar_64D_t, lidar_64D_t-1, lidar_64D_t-2] = 194D
```

Or more efficiently, stack LIDAR only (goal doesn't change much):

```
Stacked:  [goal_2D, lidar_64D_t, lidar_64D_t-1, lidar_64D_t-2] = 194D
```

**Changes required**:
- Data pipeline: Convert HDF5 dataset to include observation history
  (`convert_to_trajectory_dataset_from_positions.py` or a wrapper)
- Network: Modify `LIDARAttentionFeatureExtractor` input size, or add a
  temporal conv layer before the attention mechanism
- Evaluation: Maintain observation buffer during inference

#### Option 2b: Action History

Append recent commands to the observation:

```
Current input:  [goal_2D, lidar_64D]                    = 66D
With history:   [goal_2D, lidar_64D, cmd_3D_t-1, cmd_3D_t-2, cmd_3D_t-3] = 75D
```

**Changes required**:
- Data pipeline: Compute and append previous-step commands to each observation
- Network: Increase input dimension (minimal change)
- Evaluation: Track command history during inference

#### Option 2c: Recurrent Policy (GRU/LSTM)

Replace or augment the MLP with a recurrent layer:

```
[goal_2D, lidar_64D] -> LIDARAttention -> GRU(hidden=128) -> Trajectory head
```

**Changes required**:
- Network: Add `nn.GRUCell` or `nn.LSTMCell` after feature extraction
- Training: Use sequence-level training (BPTT) instead of i.i.d. samples
- Data pipeline: Load episodes as sequences, not shuffled timesteps
- Evaluation: Maintain hidden state across timesteps

**How it resolves oscillation**: The policy can see what it did recently. When
facing a symmetric obstacle configuration, it observes "I was turning left last
step" and learns to continue turning left. The temporal context breaks the
symmetry that the memoryless policy cannot resolve.

**Recommended sub-option**: **2b (action history)** is the best effort/impact
tradeoff:
- Minimal data pipeline change (just shift and concatenate commands)
- Minimal network change (+9D input for 3-step history)
- The policy directly sees its recent decisions
- No need for sequence training (unlike GRU)

**Pros**:
- Addresses the root cause (memoryless policy)
- Policy can learn when to commit vs. when to genuinely change direction
- No hand-tuned smoothing parameters — learned from data
- Generalizes: works for any density, not just a fixed smoothing constant

**Cons**:
- Requires retraining (data processing + training run)
- Observation history may not be sufficient for long-horizon consistency
  (GRU would be better but more expensive)
- Frame stacking increases input dimension significantly
- Need to regenerate or augment the training dataset

---

## Recommendation

| Criterion              | Option 1 (EMA) | Option 2 (History) |
|------------------------|:--------------:|:-----------------:|
| Implementation effort  | Trivial        | Moderate          |
| Retraining needed      | No             | Yes               |
| Addresses root cause   | No             | Yes               |
| Tuning difficulty      | Low (1 param)  | Low (learned)     |
| Risk of side effects   | Low            | Low               |
| Long-term scalability  | Limited        | Good              |

**Short-term**: Try Option 1 (EMA, alpha=0.15) first. It's minimal code and
can be evaluated immediately on existing checkpoints. If it improves density
0.08-0.16 results without hurting 0.01-0.02, it's a quick win.

**Long-term / for the paper**: Option 2b (action history) is the principled fix.
It requires one retraining run but produces a policy that can learn to handle
ambiguity rather than having it papered over by post-hoc smoothing.

---

## Files Referenced

- Analysis: `analyze/rotation_analysis.json`, `analyze/rotation_behavior_summary.png`
- Pure pursuit (eval): `src/navigation/planning/pure_pursuit_expert_vmap.py`
- Attention network: `src/navigation/networks/student_policy_network.py`
- Evaluator: `src/navigation/evaluation/evaluator.py`
- Eval config: `src/navigation/configs/Go1NavigationForestEnvV3/generalizability/pil_trajectory_attention_maf0/eval_generalizability.py`
