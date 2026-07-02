# Iteration 2 — Stream `offline_rl`, Batch 4

## Search rationale
Iter 1 established reward scaling (PARS) as a co-lever and spectral/Lipschitz control as
endorsed, but left the surgical question open: B3 says OFN already bounds the PENULTIMATE
body and the leak is in the LAST (output) head. So I needed (a) the Gogianu "which layer"
evidence to check whether the field's spectral-norm target overlaps or differs from our
head, (b) weight-normalization / fixed-scale OUTPUT-head methods specifically, and (c) the
DR3 alt rung from B3's ladder.

## Search terms used
1. "Gogianu spectral normalization deep RL which layer penultimate optimisation perspective"
2. "weight normalization output layer value head fixed scale prevent Q value growth deep RL"
3. "DR3 implicit regularization feature rank collapse offline RL TD learning penultimate"

## Findings

### Term 1: "Gogianu spectral normalization deep RL which layer"
- [Gogianu et al. 2021, ICML] "Spectral Normalisation for Deep RL: an Optimisation Perspective"
  — KEY: constraining the Lipschitz constant of a SINGLE layer suffices; the PENULTIMATE
  layer (SN[-2]) has the LARGEST spectral norm and normalizing only it lifts C51 to Rainbow.
  Effect is mostly via modulating parameter-update magnitudes. URL: https://arxiv.org/pdf/2105.05246
  → IMPLICATION for us: Gogianu's effective target (penultimate) is exactly the body OFN
  ALREADY normalizes; our residual leak is one layer further out (the output head), so we
  must apply the constraint to the LAST layer, not the penultimate.
- [Bjorck et al. 2021, NeurIPS] "Towards Deeper Deep RL with Spectral Normalization." URL: https://proceedings.neurips.cc/paper/2021/file/4588e674d3f0faf985047d4c3f13ed0d-Paper.pdf

### Term 2: "weight normalization output layer value head prevent Q growth"
- HEADLINE CONFIRMATION (search synthesis): "Most of the Q-value scaling happens in the
  LAST layer when using OFN. Weight normalization projects each weight vector onto the
  unit-norm sphere after each gradient step" → counteracts uncontrolled weight growth that
  inflates Q variance under bootstrapping. This is precisely B3's carrier.
- [SimbaV2, 2025] "Hyperspherical Normalization for Scalable Deep RL" — fetched. Projects
  ALL weights incl. OUTPUT head onto unit sphere via ℓ2-norm after each step (W←ℓ2Norm(W−η∇)).
  Prevents unbounded param growth; Fig.4 shows stable feature/weight/grad norms where the
  unconstrained baseline diverges. CRUCIAL nuance: naive ℓ2 could collapse magnitude info,
  so they add a SHIFT coordinate (concat positive const c_shift, then ℓ2-norm) whose extra
  dim "encodes the original norm," preserving magnitude → discrimination. URL: https://arxiv.org/html/2502.15280v1
- [PopArt, 2018] "Multi-task Deep RL with PopArt" — adaptive output normalization of value
  targets, rescales last-layer W,b to preserve outputs. URL: https://arxiv.org/pdf/1809.04474 (PDF body did not parse; mechanism confirmed in iter 3)
- [Return-based Scaling, 2021] "Yet Another Normalisation Trick for Deep RL." URL: https://arxiv.org/pdf/2105.05347
- [CrossQ+WN, review] "Scaling CrossQ with Weight Normalization" — weight norm counters
  growth in weight norms in off-policy critics. URL: https://www.themoonlight.io/en/review/scaling-crossq-with-weight-normalization

### Term 3: "DR3 feature rank collapse offline RL"
- [Kumar et al. 2021, DR3] "Value-Based Deep RL Requires Explicit Regularization" — explicit
  penultimate-feature regularizer counters implicit TD co-adaptation; alleviates effective-
  rank collapse. URL: https://arxiv.org/pdf/2112.04716
- [Gulcehre et al. 2022] "An Empirical Study of Implicit Regularization in Deep Offline RL"
  — effective-rank of penultimate feature collapses during offline TD training, hurting
  final performance; bootstrapping alone insufficient to explain it. URL: https://arxiv.org/pdf/2207.02099

## Interpretation (1-3 sentences)
The field directly confirms B3's localization: under output-feature normalization the value
scale concentrates in the LAST layer, and weight-normalizing that layer (project to unit
sphere / norm √d) is the documented fix — Gogianu's spectral-norm target (penultimate) is
the body OFN already handles, so the head is the correct residual target. The pivotal NEW
caution: naively normalizing the head can ITSELF cause the constant collapse B3 fears, so
the magnitude-preserving variants (SimbaV2 shift-coordinate; PopArt adaptive rescale) are
the safe way to bound scale WHILE keeping action-discrimination for AWR.
