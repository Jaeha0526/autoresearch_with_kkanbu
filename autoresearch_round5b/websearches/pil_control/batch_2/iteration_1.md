# Iteration 1 — Stream `pil_control`, Batch 2

## Search rationale
Batch-2 is a TRAINING-PROTOCOL fix. The three pillars from B1 part 7 to inform
with literature: (a) does augmented/noisy-input BC need LONGER training to
converge than clean BC; (b) early-stop PATIENCE calibration under augmentation;
(c) whether val-loss is a reliable early-stop signal for imitation -- the single
most load-bearing question, since B1 found composite tracks training-length, NOT
clean-val quality (corr +0.758 vs -0.433). Ran all three in parallel.

## Search terms used
1. "data augmentation slows convergence requires more training epochs neural network regularization"
2. "early stopping patience data augmentation validation loss longer training schedule"
3. "behavior cloning validation loss does not correlate closed-loop performance offline metric imitation learning"

## Findings

### Term 1: "data augmentation slows convergence..."
- General ML survey/blog results. NOTABLE COUNTER-FRAMING: for *classification batch-
  augmentation*, augmentation can ACCELERATE convergence (fewer epochs), e.g.
  "Augment your batch: better training with larger batches" (Hoffer et al.) --
  https://arxiv.org/pdf/1901.09335 . CAVEAT: that regime (label-preserving image
  aug, classification) differs from input-NOISE regularization on a regression/BC
  map; the convergence-acceleration claim does not transfer cleanly. No direct
  result that input-noise injection slows BC convergence -> dead-endish for this
  exact framing; need a noise-injection / regression-specific query next turn.
- "Avoiding Overfitting: Survey on Regularization for CNNs" -- https://arxiv.org/pdf/2201.03299 (background only).

### Term 2: "early stopping patience data augmentation..."
- Mostly tutorial-level (MachineLearningMastery, GeeksforGeeks). Confirms the
  mechanics B1 reconstructed: patience = epochs to wait for val improvement; LARGER
  patience "gets across flat spots / finds additional improvement," stops later at
  lower loss. https://machinelearningmastery.com/how-to-stop-training-deep-neural-networks-at-the-right-time-using-early-stopping/
  Supports the larger-patience arm but no augmentation-specific calibration rule.
- No usable peer-reviewed result tying augmentation to required patience increase.

### Term 3: "behavior cloning validation loss does not correlate closed-loop..." (HIGH VALUE)
- [Foster et al. NeurIPS 2024] "Is Behavior Cloning All You Need? Understanding
  Horizon in Imitation Learning" -- https://arxiv.org/abs/2407.15007 -- log-loss BC
  has horizon-INDEPENDENT sample complexity; the bridging metric to rollout regret
  is squared HELLINGER distance between learned/expert policy distributions, NOT
  raw supervised val-loss. Implication: distributional/closed-loop divergence, not
  MSE val-loss, is the right selection signal.
- [2025] "From Imitation to Optimization: Offline Learning for Autonomous Driving"
  -- https://arxiv.org/html/2508.07029v1 -- DIRECT support: BC achieved minimal
  one-step (val) error yet only 17.3% closed-loop success vs 54.4% for offline RL;
  "small compounding errors lead the agent into OOD states." Low val-loss does NOT
  guarantee closed-loop success -- exactly B1's "composite != val-loss" finding.
- [Safe Imitation on Highway Data] https://arxiv.org/pdf/2110.04052 (compounding-error background).

## Interpretation
The val-loss/closed-loop mismatch is a well-documented BC phenomenon (compounding
error -> OOD), strongly corroborating B1's core diagnosis that clean-val
early-stopping gates on a signal dissociated from the OOD objective; the right fix
is to select on a closed-loop/distributional signal (or just train longer to a
fixed budget). The "augmentation slows convergence" framing needs a noise-injection-
specific query (next turn), and I still want literature on (i) checkpoint selection
by online eval and (ii) augmentation-strength scheduling for the d0.16 lever.
