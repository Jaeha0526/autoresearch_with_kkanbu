# Iteration 1 — Stream `d07`, Batch 2

## Search rationale

The card-pinned batch-2 hybrid (d08 attention head on the PIL-Control base) is
ceiling-bounded; the open question (summary_so_far §"Known open questions") is
whether a §5-legal **fixed-dataset reweighting** lever can attack the BC
collision-geometry ceiling, and the honest limit of doing so. Turn-1 terms target
(a) the existence/efficacy of near-obstacle/critical-state reweighting in BC, and
(b) the hard theoretical limit (BC is support-bounded; can it ever exceed the
demonstrated repertoire?). These directly serve the "recover-vs-create" distinction
that decides whether d07 is structurally anchor-bounded.

## Search terms used
1. "behavioral cloning sample reweighting critical states imbalanced demonstrations rare safety-critical frames"
2. "behavioral cloning cannot extrapolate beyond demonstration support out-of-support actions offline RL stitching limitation"
3. (deferred to iteration 2: focal-loss-for-regression / encoder-reweighting interaction — only 2 terms run this turn)

## Findings

### Term 1: "behavioral cloning sample reweighting critical states imbalanced demonstrations..."
- [Sagar et al. 2025] "Towards Balanced Behavior Cloning from Imbalanced Datasets" — **near-exact match to d07's setup**: human/expert datasets are imbalanced (goal-reaching over-represented, obstacle-avoidance under-represented); proves *formally* that equal-weighting yields imbalanced policies that emulate the majority behavior. Reweights state-action pairs toward minority behaviors WITHOUT human oversight; reports ~10% success-rate boost and tolerance to up to 50% adversarial demos. URL: https://arxiv.org/abs/2508.06319 (pdf https://arxiv.org/pdf/2508.06319 ; Springer https://link.springer.com/article/10.1007/s10514-025-10237-0)
- [emergentmind] "Filtered Behavior Cloning" — buffer-based / advantage-based / density-weighted filtering + reweighting to upweight informative demos and mitigate noise/adversarial samples. URL: https://www.emergentmind.com/topics/filtered-behavior-cloning
- WebFetch on arXiv:2508.06319 — KEY for the ceiling question: reweighting **recovers rare-but-PRESENT behaviors** (improves utilization of existing modes, strong on navigation+collision-avoidance balancing) but **CANNOT generate a behavior entirely absent from the data** — "bounded by the demonstrated behavior repertoire." Optimizes *utilization*, not *discovery*.

### Term 2: "behavioral cloning cannot extrapolate beyond demonstration support..."
- [Goo & Niekum 2022] "Know Your Boundaries: The Necessity of Explicit Behavioral Cloning in Offline RL" — model-free offline policies are constrained to the **support of the data**; explicit BC keeps the policy in-support. Confirms the structural support limit. URL: https://arxiv.org/abs/2206.00695 (pdf https://arxiv.org/pdf/2206.00695)
- [search synthesis] BC-based methods (e.g. AWR) train ONLY on observed actions, avoiding OOD actions entirely — but BC regularization "imposes an often-overlooked performance ceiling when dataset actions are suboptimal," since indiscriminate imitation structurally prevents exploiting un-demonstrated high-value regions. URL: https://arxiv.org/abs/2206.00695

## Interpretation (1-3 sentences)

The literature cleanly resolves the recover-vs-create dichotomy that governs d07:
reweighting near-obstacle/critical frames can AMPLIFY a rare-but-present primitive
(for d07, the expert's clutter-conditioned yaw steering — vyaw_var 0.133 nearest vs
0.084 farthest) and typically buys ~10% on the under-represented behavior, but it is
provably bounded by the demonstrated repertoire and CANNOT manufacture the absent
brake/strafe (vy==0, vx clutter-invariant). This means a Balanced-BC / critical-state
reweighting lever is the most directly-grounded §5-legal complement to the d08
attention head — yet the *absolute* composite remains anchor-ceiling-bounded unless
the recoverable yaw amplification alone closes the -6.67pp tail gap.
