# Iteration 2 — Stream `pil_control`, Batch 2

## Search rationale
Iter-1 left three gaps: (a) the "augmentation slows convergence" question needed a
NOISE-INJECTION/regression-specific query (the classification-batch-aug result went
the wrong way); (b) since val-loss is known not to track closed-loop, what does the
field use to SELECT checkpoints without online eval (informs the "save intermediate
checkpoints + select by closed-loop" recommendation); (c) the SECONDARY d0.16 lever
-- augmentation-strength scheduling/annealing. Ran all three in parallel.

## Search terms used
1. "input noise injection regression slows convergence longer training overfitting regularization effect"
2. "model selection offline reinforcement learning checkpoint selection without online evaluation policy"
3. "augmentation strength schedule annealing curriculum noise level training robustness"

## Findings

### Term 1: "input noise injection regression slows convergence..." (HIGH VALUE -- answers the core question)
- DIRECT: input-noise injection GENERALLY INCREASES convergence time -- "the model
  needs to learn to ignore the noise and focus on the signal, which is more complex
  than memorizing." This is the literature basis for B1's under-training story:
  clean-calibrated patience truncates the noisier, slower-converging augmented run.
- [Bishop 1995 / "Adding noise to the input of a model trained with a regularized
  objective"] input-noise injection is equivalent to TIKHONOV regularization (after
  2nd-order expansion over the noise) -- https://www.researchgate.net/publication/51888056
  -- formal grounding that B1's beam-dropout+jitter is a genuine regularizer.
- [Wang et al., PMC2771718] "Noise injection for training ANNs: a comparison with
  weight decay and early stopping" -- https://pmc.ncbi.nlm.nih.gov/articles/PMC2771718/
  -- noise injection regularizes BETTER than early stopping (87% vs 48% overfit
  recovery, small data); the noisy training trajectory required a RUNNING AVERAGE of
  30 iterations to interpret, and nets reached near-optimal "without requiring
  explicit early stopping." Two actionable implications: (i) a noisy val signal must
  be SMOOTHED / given more patience; (ii) a fixed-budget (--no-early-stopping) run is
  a legitimate, literature-backed protocol for a noise-regularized model.
- [Noise Injection Node Regularization, ICLR'23] https://arxiv.org/pdf/2210.15764 (background).

### Term 2: "model selection offline RL checkpoint selection without online eval"
- [Offline Model Selection, Stanford] https://sites.google.com/stanford.edu/offline-model-selection
  and [Tang & Wiens, MLHC 2021] "Model Selection for Offline RL" -- https://proceedings.mlr.press/v149/tang21a.html
  -- offline model/checkpoint selection is a recognized HARD problem; loss-based
  early-stopping is the weak baseline, OPE (e.g. Fitted-Q-Evaluation) gives the best
  validation RANKING but is costly. Takeaway for batch-2: don't trust BC val-loss for
  checkpoint selection; the cheap robust substitute available here is to SAVE
  intermediate checkpoints and select/measure by the closed-loop 6-density eval
  (the project already has the evaluator) -- exactly B1 part-7's recommendation.
- [When is Offline Hyperparameter Selection Feasible for RL?] https://openreview.net/forum?id=Hvcmr6FSIX8 (background).

### Term 3: "augmentation strength schedule annealing..." (SECONDARY d0.16 lever)
- [NoisyRollout, 2025] https://arxiv.org/html/2504.13055 -- a NOISE-ANNEALING
  schedule "gradually reduces distortion strength, aiding exploration early while
  ensuring later stability." Maps to annealing dropout_p/jitter_sigma DOWN late in
  training to recover LIDAR authority (the d0.16 ceiling is authority-limited).
- [Braun et al., 2016] "Curriculum Learning for Noise Robustness in ASR" --
  https://arxiv.org/abs/1606.06864 -- "accordion annealing": start hardest (lowest
  SNR) then ease -- the opposite schedule direction; shows BOTH directions are used,
  so the schedule sign is an empirical knob, not settled. Supports a small schedule
  arm but flags it as secondary/uncertain.

## Interpretation
The core under-training claim is now literature-backed: input-noise injection slows
convergence (model must learn to ignore noise) and the noisy val signal needs
smoothing/more patience -- so clean-BC early-stopping genuinely under-trains the
augmented run, and a fixed-budget run is a legitimate fix. Offline-model-selection
work confirms val-loss is the wrong selection signal and closed-loop eval (saved
checkpoints) is the right substitute. Augmentation annealing is a plausible-but-
unsettled secondary lever for the d0.16 authority ceiling. This covers all four open
questions from summary_so_far -> ENOUGH (the primary protocol-fix design is fully
informed; further searching would not change the brainstormer's slot).
