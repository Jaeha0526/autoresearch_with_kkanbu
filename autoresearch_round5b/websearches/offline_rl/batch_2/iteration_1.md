# Iteration 1 — Stream `offline_rl`, Batch 2

## Search rationale
Batch-1 already settled IQL-vs-CQL, LayerNorm, expectile, and offline->online; those
are NOT re-searched. The two NEW open mechanisms from the B1 falsification drive the
terms: (1) the IQL *actor* val-loss DIVERGED on a wider (512,256,128) core -> search the
AWR policy-extraction overfitting literature; (2) the intrinsic expert-data OOD FREEZE ->
search demo augmentation that lifts OOD generalization within a slice-only constraint;
(3) the freeze/oscillation failure itself -> search BC/offline freezing + commitment /
temporal mechanisms (the §13.6 fix was action history; k is a permitted §12.3 lever and
B1 ran k=0).

## Search terms used
1. "IQL AWR policy extraction overfitting validation loss diverges actor regularization offline RL"
2. "offline RL demonstration state observation augmentation noise injection improve generalization out of distribution"
3. "behavior cloning offline policy freezing oscillation action history commitment temporal smoothing"

## Findings

### Term 1: AWR policy-extraction overfitting / val-loss divergence
- [Frans 2024, blog] "Policy Extraction in IQL" — AWR with a unimodal Gaussian does
  mean-matching across the whole dataset, inflating action std and overfitting; a small
  set of high-advantage transitions dominates the loss; raising temperature only
  partially helps (numerical issues). DDPG-style extraction (hill-climb through Q) beats
  AWR when action coverage is dense, but overfits Q-errors in sparse data.
  URL: https://kvfrans.com/small-research-policy-extraction-in-on-iql/
- [Park et al. 2024] "Is Value Learning Really the Main Bottleneck in Offline RL?" —
  THE central paper: policy extraction + test-time generalization are the bottleneck,
  not value learning. DDPG+BC > AWR in 15/16 settings (avoids extreme-advantage
  overfitting). Crucially documents EXACTLY the B1 symptom: "offline policies perform
  optimally on in-distribution dataset states but fail on evaluation rollout states;
  validation MSEs stay flat while only evaluation MSE improves." Fixes: high-COVERAGE
  data > high-optimality; OPEX test-time action correction a <- a + beta*grad_a Q(s,a);
  TTT test-time training with KL to offline policy. URL: https://arxiv.org/html/2406.09329v2
- [Hansen-Estruch 2023] "IDQL: IQL as Actor-Critic with Diffusion Policies" — recasts
  IQL extraction with an expressive (diffusion) actor to capture the multimodal implicit
  policy a Gaussian AWR actor cannot. URL: https://arxiv.org/pdf/2304.10573
- [He 2024] "AlignIQL" — theory for when/why AWR is a valid IQL extractor; conditions
  under which it fails. URL: https://arxiv.org/pdf/2405.18187

### Term 2: demo / state augmentation for OOD generalization
- [Corrado 2023] "Guided Data Augmentation (GuDA)" — generate expert-quality synthetic
  data from limited demos via Translate/Rotate/Reflect/RelabelGoal DAFs that exploit
  task invariances; constrained TRANSLATION of trajectory segments is the
  simplest/foundational win for navigation; expands coverage to lift OOD generalization
  without new expert data. URL: https://arxiv.org/html/2310.18247v3
- [Sinha 2021] "S4RL" (via survey) — RAD-style state augmentation adapted to static
  offline datasets; augmenting states has a regularization effect, improves OOD
  robustness. URL: https://www.sciencedirect.com/science/article/abs/pii/S0957417423006383 (K-mixup, cites S4RL)
- [2025] "Penalized Action Noise Injection (PANI)" — inject action noise + penalty so
  the Q-update covers a broader action region; theory shows it reduces OOD value
  OVERESTIMATION. URL: https://arxiv.org/html/2507.02356v1
- [2023] "Equivariant Data Augmentation (EDAS)" — learn a dynamics model from logged
  trajectories, generate equivariant synthetic points for generalization.
  URL: https://arxiv.org/pdf/2309.07578

### Term 3: BC/offline freezing, commitment, temporal mechanisms
- [2025] "Residual Off-Policy RL for Finetuning BC Policies" — freeze a BC base, learn
  bounded RL residual corrections (stay close to base) — a stability-preserving
  offline->online correction pattern. URL: https://arxiv.org/pdf/2509.19301
- [Wang 2020] "Critic Regularized Regression (CRR)" — value-filtered BC; a more stable
  weighting than AWR's exponential. URL: https://arxiv.org/pdf/2006.15134
- [2022] "The Necessity of Explicit Behavioral Cloning in Offline RL" — explicit BC term
  matters for stable extraction. URL: https://arxiv.org/pdf/2206.00695
- The specific terms oscillation/commitment/temporal-smoothing did NOT surface a direct
  navigation-freeze paper; the action-history/commitment angle (§13.6) needs a sharper
  query in iteration 2.

## Interpretation
The B1 actor divergence is a TEXTBOOK, named failure: AWR over-weights a few
high-advantage samples and overfits, and (Park 2024) shows the val-MSE-flat /
eval-fails signature is precisely an OOD-rollout generalization gap, not a value-fit
gap. Two clean, within-constraint lever families emerge: (i) STABILIZE/REPLACE the
AWR extraction (lower it overfits — temperature, CRR-style filtering, or — bigger —
DDPG+BC, though only IQL/CQL trainers are wired); (ii) DATA-side coverage expansion via
augmentation of the existing demos (translate/rotate/reflect, state noise) to attack the
freeze without re-collecting. Iteration 2 should sharpen (a) concrete actor-overfitting
regularizers compatible with the wired IQL trainer, and (b) the action-history/commitment
lever for the freeze.
