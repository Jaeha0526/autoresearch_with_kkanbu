# Iteration 2 — Stream `d11`, Batch 1

## Search rationale

Turn 1 surfaced the right knob families; turn 2 pulls **concrete settings and
effect directions** so the brainstormer can propose a defensible grid. Three
probes: (a) SimBa specifics — separate RSNorm (a tuning-legal normalization knob)
from its residual blocks (an ARCHITECTURE change, forbidden by §5); (b) concrete
weight-decay/dropout values used in offline-RL ablations + their interactions;
(c) the batch-size / LR / flat-vs-sharp-minima relationship, since pil_control's
default batch=1024 + LR=1e-3 cosine is a prime tuning target for the generalization
gap.

## Search terms used
1. "SimBa simplicity bias RSNorm weight decay layer normalization reinforcement learning OOD scaling results"
2. "weight decay dropout offline reinforcement learning generalization hyperparameter ablation"
3. "batch size learning rate generalization gap large batch sharp minima"

## Findings

### Term 1: "SimBa ... RSNorm weight decay layer normalization ... OOD scaling"
- [SimBa, ICLR 2025, arXiv:2410.09754] three components: RSNorm (running-stats obs
  normalization), Residual Feedforward Blocks, Post-LayerNorm. Simplicity bias lets
  overparameterized nets avoid overfitting; improves sample efficiency across
  off-policy/on-policy/unsupervised RL. URL: https://arxiv.org/html/2410.09754v1
- **§5 scope flag**: only RSNorm (observation normalization) is tuning-legal for
  d11. Residual blocks + post-LN are ARCHITECTURE changes around the core MLP — the
  core (512,256,128) is immutable; adding residual/LN structure is an architectural
  change, NOT a hyperparameter. So extract RSNorm, drop the blocks.
  URL: https://www.cs.utexas.edu/~pstone/Papers/bib2html-links/iclr25simba.pdf

### Term 2: "weight decay dropout offline RL generalization hyperparameter ablation"
- Concrete ablation grid from offline-RL literature: **dropout p searched over
  {0.1, 0.2}; weight decay over {1e-4, 1e-5, 1e-6, 1e-7}; chosen p=0.1, wd=1e-6.**
  A ready-made starting grid for a BC regularization sweep.
  URL: https://www.linkedin.com/advice/1/how-can-you-use-dropout-weight-decay-optimize-3k9zc
- **Interaction caution (RL):** dropout does NOT combine well with weight decay +
  data augmentation simultaneously; info-bottleneck regularization *does* synergize
  with weight decay. URL: https://arxiv.org/pdf/1910.12911
- [Sparse-Reg, arXiv:2506.17155] sparsity/regularization improves offline-RL sample
  complexity & mitigates overfitting on limited data — relevant if pil_control demos
  are the binding constraint. URL: https://arxiv.org/pdf/2506.17155

### Term 3: "batch size learning rate generalization gap large batch sharp minima"
- [Keskar 2016, arXiv:1609.04836] large-batch training converges to SHARP minima ->
  worse generalization; small-batch gradient noise finds FLAT minima -> better
  generalization. pil_control default batch=1024 may sit in the large-batch regime.
  URL: https://arxiv.org/abs/1609.04836
- Mitigations: linear LR-scaling with batch size, or reduce batch to inject gradient
  noise. URL: https://arxiv.org/pdf/1705.08741
- Debate: sharp minima can still generalize under ReLU reparam invariance (Dinh) —
  so treat batch size as an empirical knob, not a guaranteed win.

## Interpretation
Concrete starting grid is now in hand: weight decay {1e-4..1e-7} (try 1e-4/1e-5
first for a stronger generalization pull), dropout {0.1, 0.2} (but do NOT stack
with weight decay + augmentation), batch size down from 1024 (or LR-scaled), RSNorm
observation normalization. The dropout×weight-decay anti-synergy is an important
design constraint for the sweep — vary them on separate arms, not jointly.
