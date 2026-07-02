# Websearch Report — Stream `pil_control`, Batch 2

**Stream**: pil_control
**Batch**: 2
**Total iterations**: 2
**Total WebSearch calls**: 6
**Total WebFetch calls**: 3
**Cap hit**: no (stopped at ENOUGH after iter 2; all four open questions covered)

## Search trace

### Turn 1 (iteration_1.md)
**Terms chosen** (and why): batch-2 is a training-protocol fix; probe the three
pillars from B1 part 7 -- (a) does augmented/noisy BC converge slower than clean BC,
(b) early-stop patience under augmentation, (c) the load-bearing one: does BC
val-loss track closed-loop performance.
- "data augmentation slows convergence requires more training epochs neural network regularization"
- "early stopping patience data augmentation validation loss longer training schedule"
- "behavior cloning validation loss does not correlate closed-loop performance offline metric imitation learning"

**Search resolution**:
- term 1 -> [see iteration_1.md]. Key finding: classification BATCH-augmentation can
  ACCELERATE convergence (wrong regime for input-noise BC) -- reframed in iter 2.
  [cite: https://arxiv.org/pdf/1901.09335]
- term 2 -> [iteration_1.md]. Key finding: larger patience "gets across flat spots,"
  stops later at lower loss -- supports a larger-patience arm; no aug-specific rule.
  [cite: https://machinelearningmastery.com/how-to-stop-training-deep-neural-networks-at-the-right-time-using-early-stopping/]
- term 3 -> [iteration_1.md]. Key finding (HIGH VALUE): BC low val-loss does NOT
  guarantee closed-loop success -- compounding error -> OOD states (17.3% vs 54.4%
  success at equal one-step error); the right bridge metric is squared Hellinger
  distance, not MSE val-loss. [cite: https://arxiv.org/abs/2407.15007 ; https://arxiv.org/html/2508.07029v1]

### Turn 2 (iteration_2.md)
**Terms chosen** (and why): close iter-1 gaps -- a noise-injection-specific
convergence query, how the field selects checkpoints without online eval, and the
secondary d0.16 augmentation-schedule lever.
- "input noise injection regression slows convergence longer training overfitting regularization effect"
- "model selection offline reinforcement learning checkpoint selection without online evaluation policy"
- "augmentation strength schedule annealing curriculum noise level training robustness"

**Search resolution**:
- term 1 -> [iteration_2.md]. Key finding (HIGH VALUE): input-noise injection
  GENERALLY INCREASES convergence time (model must learn to ignore noise) and equals
  Tikhonov regularization; noise-injection regularizes better than early stopping but
  its noisy trajectory needs smoothing -- direct literature basis for B1's
  under-training story + the fixed-budget fix. [cite: https://pmc.ncbi.nlm.nih.gov/articles/PMC2771718/ ; https://www.researchgate.net/publication/51888056]
- term 2 -> [iteration_2.md]. Key finding: offline checkpoint selection is a known
  hard problem; loss-based early-stopping is the weak baseline, online/OPE ranking is
  better -> save intermediate checkpoints and select by closed-loop eval.
  [cite: https://proceedings.mlr.press/v149/tang21a.html]
- term 3 -> [iteration_2.md]. Key finding: noise-annealing schedules (reduce
  distortion strength late) are used for robustness; schedule direction is an
  unsettled empirical knob -> secondary, uncertain d0.16 lever.
  [cite: https://arxiv.org/html/2504.13055 ; https://arxiv.org/abs/1606.06864]

## Citations summary
- [Foster et al. NeurIPS 2024] "Is Behavior Cloning All You Need? Understanding
  Horizon in Imitation Learning" -- https://arxiv.org/abs/2407.15007 -- used in iter 1
- [2025] "From Imitation to Optimization: Offline Learning for Autonomous Driving"
  -- https://arxiv.org/html/2508.07029v1 -- used in iter 1
- [Safe Imitation Learning on Highway Data] -- https://arxiv.org/pdf/2110.04052 -- iter 1 (background)
- [Hoffer et al.] "Augment your batch: better training with larger batches" --
  https://arxiv.org/pdf/1901.09335 -- iter 1 (counter-framing)
- "Use Early Stopping to Halt Training at the Right Time" (MachineLearningMastery)
  -- https://machinelearningmastery.com/how-to-stop-training-deep-neural-networks-at-the-right-time-using-early-stopping/ -- iter 1
- [Wang et al.] "Noise injection for training ANNs: comparison with weight decay and
  early stopping" -- https://pmc.ncbi.nlm.nih.gov/articles/PMC2771718/ -- used in iter 2
- [Bishop 1995] "Adding noise to the input of a model trained with a regularized
  objective" -- https://www.researchgate.net/publication/51888056 -- used in iter 2
- "Noise Injection Node Regularization for Robust Learning" (ICLR'23) --
  https://arxiv.org/pdf/2210.15764 -- iter 2 (background)
- [Tang & Wiens, MLHC 2021] "Model Selection for Offline RL" --
  https://proceedings.mlr.press/v149/tang21a.html -- used in iter 2
- "Offline Model Selection" (Stanford) -- https://sites.google.com/stanford.edu/offline-model-selection -- iter 2
- "When is Offline Hyperparameter Selection Feasible for RL?" --
  https://openreview.net/forum?id=Hvcmr6FSIX8 -- iter 2 (background)
- [NoisyRollout 2025] -- https://arxiv.org/html/2504.13055 -- used in iter 2
- [Braun et al. 2016] "Curriculum Learning for Noise Robustness in ASR" --
  https://arxiv.org/abs/1606.06864 -- used in iter 2

## Dead ends
- "data augmentation slows convergence... epochs" (term 1, iter 1) -> returned the
  classification BATCH-augmentation regime where aug ACCELERATES convergence; wrong
  regime for input-noise BC. Re-queried correctly in iter 2 (noise-injection framing).
- "early stopping patience data augmentation" (term 2, iter 1) -> only tutorial-level
  material; no peer-reviewed augmentation-specific patience calibration rule exists.

## For the brainstormer
1. **The under-training diagnosis is literature-backed -> the fixed-budget arm is the
   safe primary.** Input-noise injection slows convergence (the net must learn to
   ignore noise) and is formally Tikhonov regularization; clean-BC patience genuinely
   under-trains it. Re-run B1's EXACT recipe (beam-dropout p=0.15 + jitter sigma=0.025
   on obs[2:66], MLP (512,256,128), v5_clean, k=0, det eval) with `--no-early-stopping`
   to a FIXED ~150-200k budget so all 3 seeds >= the anchor's ~143k. Literature
   (PMC2771718) shows noise-regularized nets reach near-optimal WITHOUT explicit early
   stopping -- this is the cleanest, lowest-variance protocol.
2. **Do NOT select checkpoints by BC val-loss.** Multiple sources (compounding-error
   BC; offline-model-selection) confirm offline/val-loss does not track closed-loop
   success. SAVE intermediate checkpoints (~every 25k) and select/report by the
   closed-loop 6-density composite -- this also directly measures the OOD-vs-step
   curve B1 could not (it only evaluated "best"), causally confirming under-training.
3. **If keeping early-stopping, calibrate it FOR the augmented run.** The noisy val
   trajectory needs smoothing (PMC2771718 used a 30-iter running average) -> use a
   much larger patience (50-80) AND a larger val_split (0.01-0.02), plus monitor on a
   smoothed val signal, so minima don't "dry up early" as they did at p20/val0.001.
4. **Sequence the design: confirmation FIRST, d0.16 lever SECOND.** The recovered
   LIDAR authority from longer training may itself move d0.16; measure that before
   adding a separate lever.
5. **Secondary d0.16 lever = augmentation-strength ANNEAL-DOWN.** Noise-annealing
   (reduce distortion strength late in training, NoisyRollout) recovers input
   authority while keeping early smoothing -- a principled fit for the
   authority-limited d0.16 ceiling. But schedule DIRECTION is unsettled in the
   literature (ASR uses the opposite), so treat as an exploratory single arm, not the
   main bet.
6. **Statistical bar reminder:** to convert FAVORABLE->CONFIRMED the 3-seed bootstrap
   CI lower bound must clear 80.72 (+2pp over the 78.72 anchor), not just the mean;
   mind the ~1.4pp determinism floor.
