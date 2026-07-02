# Iteration 2 — Stream `d07`, Batch 2

## Search rationale

Iteration 1 established that reweighting recovers rare-but-present behaviors and is
support-bounded. This turn pursues (a) the concrete §5-legal IMPLEMENTATION of
reweighting under a continuous (velocity-regression) BC loss — focal-regression /
hard-example mining for continuous targets, since d07's student is an MSE velocity
regressor not a classifier — and (b) whether the driving-IL community has a precedent
for upweighting near-collision/near-obstacle frames and what it buys, plus which
variants require new (forbidden) data vs only loss reshaping over the fixed dataset.

## Search terms used
1. "focal loss regression hard example mining imbalanced continuous targets long-tail regression reweighting"
2. "end-to-end driving imitation learning upweight near-collision near-obstacle frames safety-critical sampling representation"
3. (only 2 terms run this turn)

## Findings

### Term 1: "focal loss regression hard example mining imbalanced continuous targets..."
- [FocalR family] "Focal Regression (FocalR)" — adaptively reweights regression
  errors to concentrate gradient on HARD/informative samples and downweight easy/
  saturated ones; most beneficial under sample imbalance or "regimes where rare
  examples dominate metric performance (edge cases, dense canopy voxels)." Directly
  maps to d07: the rare near-obstacle frames dominate the up-weighted OOD tail
  metric. URL: https://www.emergentmind.com/topics/focal-regression-focalr
- [BCFL] "Balanced Continuous Focal Loss" — addresses data imbalance AND focuses on
  hard examples for continuous-target regression with skewed target distributions.
  A §5-legal loss-reshaping route that does NOT touch the dataset. URL: https://www.emergentmind.com/topics/focal-regression-focalr
- [survey] "A survey and taxonomy of loss functions in ML" — situates focal/hard-
  example reweighting among reshaped losses. URL: https://arxiv.org/pdf/2301.05579
- NOTE / mechanism: focal-style gradient focusing on near-obstacle velocity targets
  would up-weight precisely the frames where the expert's yaw-steering primitive is
  active — the recoverable channel from iteration 1.

### Term 2: "end-to-end driving imitation learning upweight near-collision near-obstacle frames..."
- [BeyondDrive 2026] "Beyond Imitation: Learning Safe End-to-End Autonomous Driving
  from Hard Negatives" — diagnoses the SAME objective mismatch d07 hit: MSE imitation
  "implicitly assumes spatial proximity implies behavioral safety," so trajectories
  with near-identical imitation loss can have drastically different safety outcomes.
  CAVEAT: its fix SYNTHESIZES negative/failed trajectories (flow-matching generator)
  -> that is new-data generation, FORBIDDEN under d07 §5. URL: https://arxiv.org/html/2605.19771v1
- [DriveDPO 2025] — emergency-braking deviations in different directions have
  different safety implications but MSE penalizes them equally, "failing to reflect
  the asymmetry of driving risks." Motivates ASYMMETRIC / risk-weighted loss over the
  same data (legal) rather than symmetric MSE. URL: https://arxiv.org/pdf/2509.17940
- [Good Data Is All Imitation Learning Needs 2024] — data-quality/weighting framing
  for IL. URL: https://arxiv.org/html/2409.17605v1
- [CF-Driver counterfactual] — samples near decision boundaries for safety-critical
  coverage (but generates samples -> watch §5). URL: from search synthesis.

## Interpretation (1-3 sentences)

The §5-legal implementation of the iteration-1 lever is a focal-regression / hard-
example reweighting of the EXISTING velocity-BC MSE — FocalR/BCFL — which up-weights
the rare near-obstacle frames where the expert's clutter-conditioned yaw primitive
fires, without touching the dataset. The driving-IL literature confirms both the
diagnosis (symmetric MSE is blind to risk asymmetry — exactly d07's straight-in
collision mode) AND a sharp §5 boundary: the high-performing fixes that SYNTHESIZE
hard negatives (BeyondDrive, CF-Driver) are forbidden, leaving loss-reshaping /
reweighting over the fixed V5 demos as the admissible variant.
