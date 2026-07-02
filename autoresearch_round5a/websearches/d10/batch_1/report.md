# Websearch Report — Stream `d10`, Batch 1

**Stream**: d10 (tuning within constraint)
**Batch**: 1
**Total iterations**: 2
**Total WebSearch calls**: 3
**Total WebFetch calls**: 0 (WebFetch unavailable — see note)
**Cap hit**: no (kkanbu returned ENOUGH on turn 2)

> **Tooling note (honesty):** WebFetch is intercepted in this environment by the
> context-mode wrapper, which redirects to `ctx_fetch_and_index`; that tool and
> `ToolSearch` are NOT available in this subagent context ("No such tool
> available"). Deep-fetch of individual papers was impossible. All findings come
> from WebSearch result summaries + titles/URLs. No page-body content was
> fabricated; every citation resolves to a URL surfaced by WebSearch in
> iteration_1.md.

## Baseline decision (kkanbu)
kkanbu (profile `scientist`, learn=False) assigned the d10 batch-1 tuning target
**= pure_rl (PPO)**, chosen over offline_rl/IQL because PPO holds the strongest
OOD shoulder (0.08/0.12/0.16 = 87/69/73 vs IQL 67/45/35) so the generalization
signal is cleaner, and PPO's exploration/entropy/trust-region knobs are exactly
the optimization-schedule levers the d10 constraint leaves open. Anchor to target:
`state/anchors/pure_rl.json`, composite_weighted **83.0** (single-seed, point
estimate — no CI). Mechanism of interest: the **δ=0.12→0.16 high-density cliff**.

## Conversation trace with kkanbu

### Turn 1
**kkanbu asked for**:
- "PPO entropy coefficient annealing schedule generalization out-of-distribution"
- "PPO exploration noise reward overfitting distribution shift reinforcement learning"
- "PPO trust region clip range learning rate warmup robustness sim-to-real legged navigation"

**Search resolution**:
- Term 1 → [see iteration_1.md](iteration_1.md)
  - Key finding: best OOD generalizers MAINTAINED higher training-time entropy; annealing the entropy/temperature coefficient lowers variance. [cite: Rogue-Gym https://arxiv.org/pdf/1904.08129 ; https://arxiv.org/pdf/1912.01557]
- Term 2 → [see iteration_1.md](iteration_1.md)
  - Key finding: PPO's default uncorrelated Gaussian noise is suboptimal; pink/colored noise β≈0.5 best, raises state coverage; low train-task diversity → memorization. [cite: Colored Noise in PPO https://arxiv.org/html/2312.11091v1 ; Dissection of Overfitting https://arxiv.org/pdf/1806.07937]
- Term 3 → [see iteration_1.md](iteration_1.md)
  - Key finding: adaptive trust-region clip (TRGPPO) and entropy-gated clip schedules (PPO-BR) trade early exploration for late stability. [cite: TRGPPO https://arxiv.org/abs/1901.10314 ; PPO-BR https://arxiv.org/pdf/2505.17714]

### Turn 2
**kkanbu replied `ENOUGH`** (begins-with-ENOUGH → loop stopped per §3.2). It
confirmed the slot direction: primary single-knob lever = **higher/annealed PPO
entropy coefficient**, with the **trust-region clip schedule as conditioning
partner** (PPO-BR expand-during-high-entropy is the same lever from the
trust-region side), and **pink-noise held as fallback** (kkanbu is wary it lifts
OOD by "buying coverage" rather than inducing an invariant). kkanbu offered 3
OPTIONAL tightening terms (not run, forwarded below).

## Citations summary
- [Asano et al. 2019] "Rogue-Gym: A New Challenge for Generalization in RL" — https://arxiv.org/pdf/1904.08129 — used in: iteration_1 Term 1
- [2020] "Policy Entropy for Out-of-Distribution Classification" — https://arxiv.org/pdf/2005.12069 — iteration_1 Term 1
- [2022] "Entropy Augmented RL" — https://arxiv.org/pdf/2208.09322 — iteration_1 Term 1
- [2019] "Policy Optimization RL with Entropy Regularization" — https://arxiv.org/pdf/1912.01557 — iteration_1 Term 1
- [Huang et al. 2022] "The 37 Implementation Details of PPO" — https://costa.sh/blog-the-32-implementation-details-of-ppo.html — iteration_1 Term 1
- [Aurelian Tactics] "PPO Hyperparameters and Ranges" — https://medium.com/aureliantactics/ppo-hyperparameters-and-ranges-6fc2d29bccbe — iteration_1 Term 1
- [Eberhard et al. 2024, ICLR] "Colored Noise in PPO" — https://arxiv.org/html/2312.11091v1 (https://openreview.net/pdf?id=ZfC_e3HUUy) — iteration_1 Term 2
- [Zhang et al. 2018] "A Dissection of Overfitting and Generalization in Continuous RL" — https://arxiv.org/pdf/1806.07937 — iteration_1 Term 2
- [Wang et al. 2019, NeurIPS] "Trust Region-Guided PPO (TRGPPO)" — https://arxiv.org/abs/1901.10314 — iteration_1 Term 3
- [2025] "PPO-BR: Dual-Signal Entropy-Reward Adaptation for Trust Region" — https://arxiv.org/pdf/2505.17714 — iteration_1 Term 3
- [AdaptiveON 2022] outdoor legged local navigation w/ PPO — https://arxiv.org/pdf/2205.03517 — iteration_1 Term 3 (domain context)

## Dead ends
- No deep-fetch was possible (WebFetch blocked, redirect-target tools
  unavailable) — so per-paper quantitative settings (exact entropy-coeff values,
  schedule shapes) could not be extracted beyond the WebSearch summaries. Not a
  search dead-end per se, a tooling limitation; noted for the brainstormer.
- No source was found in iteration 1 that tests the entropy↔OOD link on the
  *obstacle-density* shift axis specifically (kkanbu's optional term 2 would
  probe this but was not run after ENOUGH).

## For the brainstormer
- **Target paradigm is fixed: pure_rl (PPO)**, baseline config
  `src/navigation/configs/Go1NavigationForestEnvV5/pure_rl/training_config.py`;
  anchor = `state/anchors/pure_rl.json`, composite_w **83.0** single-seed (no CI,
  so any claimed improvement needs seeds 2+3 per `seed_protocol`).
- **Primary single-knob candidate: PPO entropy-coefficient magnitude / annealing
  schedule** (higher base entropy, or hold-high-then-anneal). Field evidence
  (Rogue-Gym) directly links higher training-time entropy to better OOD
  generalization — maps onto the δ=0.12→0.16 cliff. This is the cleanest,
  cheapest, most-attributable single-axis A/B and matches kkanbu's stated pick.
- **Secondary / conditioning lever: trust-region clip schedule** (TRGPPO-style
  adaptive clip, or PPO-BR entropy-gated / clip-decay). kkanbu flags it may be
  the *same lever* as entropy seen from the trust-region side — if both are
  tested, design to separate them, don't confound.
- **Fallback only: pink/colored exploration noise (β≈0.5).** kkanbu is explicitly
  wary it improves OOD by "buying state-space coverage" rather than inducing an
  invariant — treat as lower priority and interpret any gain cautiously.
- **Constraint reminder (§5 negation):** no new losses/paradigms/architecture;
  core MLP (512,256,128) immutable; training distribution fixed (δ=0.04, no
  curriculum). Entropy coeff, clip schedule, LR/warmup, batch size, n-epochs, GAE
  λ, grad-norm are all in-bounds; an entropy *annealing schedule* is permitted
  (it is an optimization schedule, NOT curriculum). Per the anchor-provenance
  rule, the A/B must mutate the *real* recipe pure_rl-B0 trained with, not a
  pristine config file, to stay attributable.
- **Optional follow-up terms kkanbu suggested** (not run after ENOUGH; brainstormer
  may request a batch-2 search): (1) entropy-anneal recommended settings for
  legged/quadruped navigation specifically; (2) entropy↔OOD tested on the
  obstacle-density / environment-density axis; (3) entropy-coeff × clip-range
  interaction ablation (to check redundancy before burning trials).
