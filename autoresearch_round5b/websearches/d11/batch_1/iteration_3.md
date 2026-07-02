# Iteration 3 — Stream `d11`, Batch 1

## Search rationale

Turn 3 closes the remaining open questions: (a) domain-specific evidence — how
learned LIDAR-navigation policies are made density/obstacle-robust, to ground the
abstract regularization signal in the project's actual modality; (b) SWA as a
concrete, decay-free weight-averaging recipe (companion to EMA from turn 1) with a
specific LR-schedule prescription; (c) whether training-time input-noise
augmentation closes BC covariate shift WITHOUT re-collection/DAgger (which would be
a new data-collection paradigm, out of tuning scope per §5).

## Search terms used
1. "LIDAR robot navigation learned policy generalization obstacle density domain randomization"
2. "stochastic weight averaging SWA flat minima improves generalization wide optima"
3. "input noise injection regularization imitation learning robustness covariate shift DART"

## Findings

### Term 1: "LIDAR robot navigation ... generalization obstacle density domain randomization"
- Domain randomization (randomize obstacle positions/numbers/noise per episode)
  improves nav-policy generalization by forcing task-relevant feature extraction.
  **§5 flag:** randomizing training obstacle *density/positions across steps* would
  be curriculum / training-distribution change — FORBIDDEN (training δ fixed at
  0.04). But **observation-level noise randomization (LIDAR noise) is tuning-legal**
  and gives much of the robustness benefit. URL: https://www.sciencedirect.com/science/article/pii/S0957417424000678
- Min-pooled LIDAR + local-frame encoding is a common robust representation; LIDAR
  transfers/generalizes better than vision. Supports normalization/representation
  knobs as high-leverage for this modality. URL: https://arxiv.org/pdf/1804.10500

### Term 2: "stochastic weight averaging SWA flat minima ... generalization"
- [SWA, PyTorch] averaging SGD snapshots finds flatter/wider minima -> better
  generalization. **Concrete recipe:** decaying LR for first ~75% of training, then
  a constant moderate LR for the last ~25% while averaging weights. Drop-in, no new
  loss/arch. URL: https://pytorch.org/blog/stochastic-weight-averaging-in-pytorch/
- [SWAD, NeurIPS21, arXiv:2102.08604] dense SWA explicitly framed as DOMAIN
  GENERALIZATION by seeking flat minima — directly the OOD-gap objective d11 targets.
  URL: https://arxiv.org/abs/2102.08604
- SWA vs SAM: both seek flat minima; SWA is the cheaper, hyperparameter-light option.
  URL: https://arxiv.org/abs/2202.00661v3

### Term 3: "input noise injection ... imitation learning covariate shift DART"
- [DART, CoRL 2017] inject calibrated noise into the supervisor during data
  collection so demos cover boundary/recovery states -> reduces BC covariate shift,
  beats vanilla BC, parity with on-policy DAgger. URL: http://proceedings.mlr.press/v78/laskey17a/laskey17a.pdf
- **§5 flag:** DART proper re-collects noisy demos (a data-collection change, risky
  vs "no new paradigm"). The tuning-legal residue: add Gaussian noise to
  observations/LIDAR at BC *training* time on the EXISTING dataset — captures much of
  the covariate-shift-robustness benefit with NO re-collection (a regularization
  hyperparameter). URL: https://www.emergentmind.com/papers/1703.09327

## Interpretation
Modality evidence confirms normalization + representation robustness matter for
LIDAR nav, and that the legal slice of domain randomization is observation-noise
(not training-density change). SWA gives a concrete flat-minima recipe (last-25%
constant-LR averaging) explicitly validated for domain generalization. DART's idea
survives in tuning-legal form as training-time obs-noise injection on the existing
demos. Field context is now sufficient for the brainstormer (ENOUGH): the legal
knob menu and concrete starting values are established. Stopping at iteration 3.
