# Summary So Far — Stream `d09` (totally-new, anchorless), Batch 2

## Current state relevant to this stream

d09 is the anchorless paradigm-discovery stream (`anchor_reference=null`); the bar
is the per-card `expected_falsification`, not a composite anchor. Substrate is a
**BC velocity student** (plain MLP core `(512,256,128)`, k=0 / 66D obs) trained on
the canonical V5 demos (`data/imitation/forest/v5_clean.hdf5`), train δ=0.04,
evaluated over the immutable six-density sweep (OOD-up-weighted composite, denom 9.0).

**Batch-1 result** (`experiment_cards/d09/batch_1/B1.json`, paired A/B, 3 seeds):
treatment B = a **λ=1.0 density-invariance CONSISTENCY penalty** —
`L = L_BC(clean) + λ·MSE(stop_grad(π(clean)), π(aug))` where `aug` is an on-the-fly
LIDAR density-shifted view (per-sample occlude/clear of ~10-30% of 64 beams + range
jitter). Headline: **B−A = +1.98 pp composite, 95% CI [-0.83, +4.06] -> SPANS 0**
(seed_2 reverses). Verdict: FAVORABLE-but-INCONCLUSIVE (mirrors pil_control).

**Decisive mechanism (B1 parts 6-7, weight-level confirmed):** the penalty is a
**LIDAR-DESENSITIZER / control-law STABILIZER, NOT an OOD-competence lift.**
- It HALVES the LIDAR->command Jacobian gain (vyaw 2.20->1.07, vx 0.37->0.19),
  concentrated in **steering**, while PRESERVING goal->command gain (goal-gain B/A~1.0).
- The entire +1.98 pp is **open-space oscillation-freeze removal** (the §13.6 yaw-flip
  / decision-flip failure: memoryless policy re-deciding on unchanged LIDAR), at every
  density (frozen_open d04 4.7->1.7, d12 6.0->2.3). Plus a seed-variance collapse
  (composite sd 0.51 vs 2.07).
- **Obstacle-avoidance competence gain ~ ZERO**: collisions unchanged at every density,
  and WORSE at δ=0.08 (10.3->14.0%) -- the same uniform gain cut that removes spurious
  open-space reactivity also blunts genuine near-obstacle steering. Collisions are the
  dominant high-density (OOD) failure (fall_rate=0 everywhere); the "collision wall" is
  the true OOD ceiling and is invisible to a global consistency penalty.

## Batch-2 direction (from B1 part 7)

Do NOT push λ harder (refuted: more desensitization -> worse collisions). Instead:
1. **PROXIMITY-GATED / ASYMMETRIC consistency penalty**: apply the regularization to
   **OPEN-SPACE samples only** (nearest beam beyond a clutter threshold) where freeze
   happens, while PRESERVING the near-obstacle LIDAR->yaw gain that avoidance needs.
   Predicted: keep the freeze-removal win AND erase the δ=0.08 collision regression.
2. **COMBINE** the cheap stabilizing penalty with a **collision-targeting competence
   lever** (the two address disjoint failure modes: freeze vs collide; should be additive).

## Relevant prior websearch (batch_1 report.md)

Batch-1 search seeded the density-invariance-regularization paradigm itself (DrAC/SVEA
consistency-loss precedent, Random-Beams/Learnable-Point-Drop LIDAR aug, PointNet set
invariance, ILA/TARL test-time adaptation). That established that input-space consistency
IS a regularizer (not env-density change). Batch-2 must now go one level deeper:
**state-dependent / gated** application of such regularizers, and pairing stability with
competence -- topics batch-1 did not search.

## Known open questions (for batch-2 search)

- Is there published precedent for **state-dependent / gated / asymmetric** smoothness or
  consistency regularization in RL/IL -- regularize some states (open space) but not others
  (near obstacles)? How is the gate defined and does it avoid the uniform-desensitization
  failure we hit?
- How do others remove **oscillation / decision-flip / chattering** in a policy WITHOUT
  desensitizing the obstacle response (i.e. temporal-smoothness or hysteresis levers that
  are competence-preserving)?
- How to **preserve input sensitivity where it matters** (near obstacles / safety-critical
  states) while smoothing elsewhere -- saliency/sensitivity-weighted regularization, CBF/
  safety-gated smoothness, Lipschitz-by-region?
- How to **combine a stability regularizer with a collision-avoidance competence objective**
  in BC -- e.g. hard-negative near-obstacle mining, collision-cost-weighted BC, additive
  auxiliary objectives that target disjoint failure modes without interference.
