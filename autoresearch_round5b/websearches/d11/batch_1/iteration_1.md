# Iteration 1 — Stream `d11`, Batch 1

## Search rationale

d11 tunes a data-driven BC paradigm (pil_control) for OOD density generalization,
in the regularization/normalization knob family (distinct from a likely d10 RL
optimization-schedule grind). Turn 1 probes the three highest-value, tuning-legal
levers for closing a covariate-shift / generalization gap: (a) regularization for
BC covariate shift, (b) weight averaging (EMA) as a free generalization add-on,
(c) observation normalization for RL/learned-policy robustness (§5 explicitly
allows "change normalization").

## Search terms used
1. "behavior cloning covariate shift regularization weight decay generalization"
2. "exponential moving average weight averaging EMA improves policy generalization deep RL"
3. "observation normalization deep reinforcement learning robustness generalization"

## Findings

### Term 1: "behavior cloning covariate shift regularization weight decay generalization"
- Covariate shift is THE BC failure mode: small action errors push the agent into
  states under-represented in expert data, errors compound. Directly matches d11's
  δ=0.04->0.16 collapse. URL: https://www.emergentmind.com/topics/behavior-cloning-bc
- [Stable-BC 2024] penalizes the spectral radius of the error-dynamics Jacobian for
  provable covariate-shift robustness WITHOUT extra data — but a Jacobian penalty is
  a NEW LOSS (out of tuning scope per §5). URL: https://www.researchgate.net/publication/387784113_Stable-BC_Controlling_Covariate_Shift_With_Stable_Behavior_Cloning
- Lipschitz regularization (bound output change for bounded input perturbation) and
  distributionally-robust BC formulations reduce covariate shift; weight-norm-style
  regularization and latent compression improve generalization. URL: https://openreview.net/pdf?id=lHcvjsQFQq
- Caveat for d11: spectral/Jacobian/Lipschitz *penalties* are losses → forbidden.
  The tuning-legal residue is plain weight decay / latent compression via width
  (core MLP fixed) and weight-norm constraints expressible as optimizer settings.

### Term 2: "exponential moving average ... EMA improves policy generalization deep RL"
- [EMA-of-weights 2024, arXiv:2411.18704] EMA of weights produces smoother loss
  landscapes, finds wider optima, and generalizes better; also improves robustness
  to noisy labels, calibration, transfer. Implicit regularization; needs less LR
  decay. URL: https://arxiv.org/abs/2411.18704
- EMA is a simple model-merging add-on (decaying weighted average of past params) —
  NO new loss, NO architecture change → tuning-legal. Eval the EMA weight copy.
  URL: https://www.emergentmind.com/topics/exponential-moving-average-regularization

### Term 3: "observation normalization deep reinforcement learning robustness generalization"
- [SimBa 2024/ICLR25, arXiv:2410.09754] RSNorm (running-statistics observation
  normalization tracking running mean/var per input dim) is a key driver of
  scaling+generalization in deep RL. URL: https://arxiv.org/pdf/2410.09754
- [Normalization Enhances Generalization in Visual RL, AAMAS24] normalization
  (batch-norm, weight regularization, info-bottleneck) imported from supervised
  learning improves observational generalization. CrossNorm/SelfNorm help under
  distribution shift. URL: https://arxiv.org/pdf/2306.00656
- Min-Max vs RMS/EMA-of-statistics normalization are the two common observation-norm
  choices — a directly tunable knob for a LIDAR policy whose input stats shift with
  density.

## Interpretation
The covariate-shift framing is exactly d11's OOD gap. The cleanly tuning-legal
levers (no new loss/arch) are: weight decay, EMA weight averaging, and observation
normalization (RSNorm / running-stats vs min-max). Stable-BC/Lipschitz are
attractive but their Jacobian/spectral *penalties* are new losses — out of scope.
