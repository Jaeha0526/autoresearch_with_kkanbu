# Iteration 3 — Stream `offline_rl`, Batch 4

## Search rationale
Iter 2 surfaced the linchpin: bounding the output head can ITSELF cause the constant
collapse B3 fears, so I needed the magnitude-PRESERVING mechanisms. I targeted (a) PopArt's
exact "preserve outputs while rescaling targets" property — does it bound the value scale
AND keep discrimination?, and (b) the §12.3 framing: is the BC ceiling intrinsic to
expert-only / limited-coverage data even with a working critic (so the brainstormer knows
the realistic upside if the critic is fixed).

## Search terms used
1. "PopArt adaptively rescaling targets preserving outputs precisely value normalization last layer weights"
2. "offline RL critic underestimation policy collapse to behavior cloning expert-only data limited coverage advantage zero"

## Findings

### Term 1: "PopArt preserving outputs precisely adaptively rescaling targets"
- [van Hasselt et al. 2016, NeurIPS] "Learning values across many orders of magnitude" /
  DeepMind "Preserving Outputs Precisely while Adaptively Rescaling Targets" — PopArt
  estimates running mean μ and spread σ of the TD targets, normalizes targets to unit scale
  BEFORE the network update (ART), and SIMULTANEOUSLY re-parameterizes the output affine
  head (W,b) in the opposite direction whenever (μ,σ) change so the raw prediction is
  UNCHANGED (POP). Net effect: the learned scalar the head must fit is held at unit scale
  (kills the ~r̄/(1-γ) inflation pressure) WHILE relative outputs across states/actions are
  preserved exactly → does NOT induce constant collapse. URL: https://deepmind.google/blog/preserving-outputs-precisely-while-adaptively-rescaling-targets/
  Secondary: https://hadovanhasselt.com/2016/08/17/learning-values-across-many-orders-of-magnitude/ ; https://xlnwel.github.io/blog/reinforcement%20learning/PopArt/
  → This is the cleanest single lever that addresses B3 rung-1 (scale at the head) and the
  rung-4 discrimination gate AT ONCE; functionally an automatic, adaptive reward/value
  normalization applied where the leak is.

### Term 2: "offline RL collapse to BC expert-only limited coverage advantage zero"
- [Wang et al. 2020, CRR] "Critic Regularized Regression" — advantage-weighted BC (AWR
  cousin): prefers dataset actions with high value; degenerates toward BC when the critic
  provides no discriminating advantage — same mechanism B3 found. URL: https://arxiv.org/pdf/2006.15134
- General offline-RL synthesis: distribution shift + bootstrapped overestimation cause
  exploding Q with no online correction (matches the self-excitation root); BC fails on the
  OOD tail when the induced trajectory leaves dataset support — consistent with §12.3's
  "expert-only demos limit offline RL beyond BC" and the anchor's OOD-tail score loss.
- [Adaptive Scaling of Policy Constraints, 2025] state-adaptive constraint strength. URL: https://arxiv.org/pdf/2508.19900

## ENOUGH — reason
I now have mechanism-matched, evidence-backed options for every rung of B3's B4 ladder
(head-norm bounding incl. the magnitude-preserving caveat; reward/value scaling via
PARS/PopArt; the required action-discrimination gate; the DR3 alt) plus the §12.3 ceiling
context. The brainstormer has what it needs to propose the slot; further searching would
be redundant.

## Interpretation (1-3 sentences)
PopArt is the standout co-lever: it adaptively normalizes the bootstrap-target SCALE at the
head (removing the inflation pressure B3 traced to unnormalized reward and the unbounded
head) while provably PRESERVING relative outputs, so unlike a naive weight-norm/ℓ2 clip it
cannot by itself drive the constant-Q collapse. The realistic-upside caveat for the
brainstormer: even a fixed, discriminating critic may not clear the anchor CI on the OOD
tail because the limit there is expert-only data coverage (§12.3), not just critic scale.
