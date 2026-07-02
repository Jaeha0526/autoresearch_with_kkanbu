# Iteration 2 — Stream `d09`, Batch 2

## Search rationale
Iteration 1 covered the GATED/LOCAL smoothness leg. Iteration 2 covers the other two B1
part-7 directions: (a) the collision-TARGETING competence lever to pair with the stabilizer
(how does one raise near-obstacle avoidance competence in BC?), and (b) removing the
oscillation/decision-flip WITHOUT desensitizing reactivity (the temporal/hysteresis axis,
since our B1 penalty was a spatial-smoothness lever only). Both feed the "combine two levers
for disjoint failure modes (freeze vs collide)" arm.

## Search terms used
1. "behavior cloning hard negative mining collision avoidance navigation weighted imitation loss safety-critical states"
2. "removing oscillation chattering robot navigation policy decision flipping hysteresis commitment without losing reactivity"
3. "combining auxiliary regularizer with collision avoidance objective imitation learning disjoint failure modes additive"

## Findings

### Term 1: collision-competence levers in BC
- [SAFE-GIL, 2024] "SAFEty Guided Imitation Learning" — improves BC obstacle avoidance by injecting HJ-reachability adversarial disturbance DURING DATA COLLECTION so the expert visits safety-critical (near-obstacle) states and demonstrates recovery; the learner captures near-obstacle recovery behavior that is otherwise absent. **CAVEAT (verified by fetch): requires NEW demonstration data; does NOT reweight a fixed dataset.** Under d09 §5 (no re-collection, canonical V5 demos) this must be ADAPTED to a fixed-dataset form (reweight/hard-negative-mine the existing near-obstacle samples). URL: https://arxiv.org/pdf/2404.05249
- [ADR-BC] "Adversarial Density Weighted Regression" — weights the BC loss by an expert/suboptimal density ratio, a single-step regression that down-weights bad regions; a fixed-dataset loss-reweighting precedent. (via search summary)
- [2025] "Mining the Long Tail: Data-Centric Criticality Metrics for Robust Offline RL" — criticality/importance metrics to upweight rare safety-critical samples in a FIXED dataset. URL: https://arxiv.org/html/2508.18397v2

### Term 2: oscillation/decision-flip removal without losing reactivity
- [2026] "The Irrational Machine" — names our exact failure: "policy oscillation occurs in regimes where the chosen route flips because the policy itself changes... when state-dependent weights cross small thresholds." Prescribes a "SMOOTH-THEN-COMMIT" escape: temporal smoothing (EMA/low-pass) of policy, HYSTERESIS bands around critical thresholds, and a DWELL-TIME/commit window (execute K steps before reconsidering). **CAVEAT: these are TEST-TIME controller mechanisms; d09 eval pipeline is immutable, so they are conceptual framing, not eval-time edits — but a TEMPORAL-consistency training penalty is the in-spec analog.** URL: https://arxiv.org/pdf/2510.10823
- CAPS TEMPORAL smoothness term (consecutive actions similar) is the training-time, in-spec lever that targets oscillation directly — complementary to our B1 spatial penalty. URL: https://arxiv.org/abs/2012.06644

### Term 3: combining a regularizer with a collision objective in IL
- [NovaDrive, 2025] "Goal-Based Vision-Language Driving" — composite IL loss = imitation error + smoothness loss + COLLISION penalty; precedent that an additive (smoothness + collision) multi-term IL objective is standard and trainable. URL: https://arxiv.org/pdf/2507.23042
- [CIMRL, 2024] "Combining IMitation and RL for Safe Autonomous Driving" — handles CONFLICTING objectives (imitation vs safety) via Recovery-RL-style separate safety policy; relevant to whether the freeze-lever and collide-lever interfere or stay additive. URL: https://arxiv.org/html/2406.08878v2

## Interpretation
The combine-arm has clean precedent: additive (smoothness + collision) IL losses are standard
(NovaDrive), and the two failure modes we want to target (freeze vs collide) are the same
disjoint split others handle. Critical §5 constraint surfaced: the strongest collision lever
(SAFE-GIL) needs NEW data — forbidden here — so the brainstormer must use a FIXED-DATASET
collision lever instead (criticality/near-obstacle SAMPLE REWEIGHTING or a collision-cost-weighted
BC term, à la ADR-BC / long-tail criticality). For the oscillation axis, the literature's
"smooth-then-commit" is test-time (eval immutable), so the in-spec analog is a TEMPORAL-consistency
training penalty (CAPS temporal term) rather than the spatial-only penalty B1 used.
