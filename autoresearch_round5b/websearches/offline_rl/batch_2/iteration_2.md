# Iteration 2 — Stream `offline_rl`, Batch 2

## Search rationale
Iteration 1 named the mechanisms; iteration 2 converts them into CONCRETE, IQL-trainer-
compatible knobs. (a) what regularizers actually stabilize an AWR Gaussian actor on a
wider net (dropout/weight-decay/LayerNorm magnitudes); (b) the action-history /
anti-oscillation lever for the freeze (the §13.6 internal fix was action history, and k
is a permitted §12.3 knob — B1 ran k=0); (c) AWR temperature/clip behavior on
expert-like data as the lighter-touch overfitting lever.

## Search terms used
1. "advantage weighted regression temperature beta clipping overfitting small expert dataset offline RL actor dropout weight decay"
2. "action history observation conditioning prevents oscillation indecision navigation policy memoryless symmetric obstacle"
3. "offline reinforcement learning policy regularization wider network capacity overfitting LayerNorm dropout generalization"

## Findings

### Term 1: AWR temperature / overfitting on expert-like data
- [AWR survey, emergentmind] — temperature/β controls KL strength to the behavior
  policy: SMALL β suits noisy/random data, HIGH β suits expert-like data; β≈0.95 a
  commonly strong setting. Implies our expert-quality f21 slice wants a *higher* β but
  that is exactly what over-weights a few samples and overfits — so β must be paired with
  actor regularization, not pushed alone. URL: https://www.emergentmind.com/topics/advantage-weighted-regression-awr
- [Yue 2023] "Understanding, Predicting and Better Resolving Q-Value Divergence in
  Offline RL" — characterizes the divergence dynamics; LayerNorm-type regularization
  among the resolvers. URL: https://arxiv.org/pdf/2310.04411
- [Mitchell 2021] "Offline Meta-RL with Advantage Weighting (MACAW)" — AWR-family actor
  with explicit weighting controls. URL: https://proceedings.mlr.press/v139/mitchell21a/mitchell21a.pdf
- Note: "mixed datasets (expert + BC-collected failure trajectories) beat expert-only";
  more data helps only to ~2x then plateaus — consistent with our §12.3 expert-only
  limitation and the slice-only constraint (we cannot add data, so REGULARIZE + AUGMENT).

### Term 2: action history / anti-oscillation in navigation
- [Liu 2021] "Addressing Action Oscillations through Learning Policy Inertia (PIC)" —
  a PLUG-IN that adds adaptive inertia so the agent doesn't flip actions between
  near-identical consecutive states; trades optimality vs smoothness via Nested Policy
  Iteration. Directly targets the "same input -> flipped decision" failure (the B1 yaw
  sign-flip 13-15%). [PDF was image-only; summary from search abstract.]
  URL: https://arxiv.org/pdf/2103.02287
- [navigation memory survey] — "memory of previous observations and actions lets agents
  reason about their own dynamics; memory-based policies reach LOWER failure rates, less
  control effort, faster to goal than reactive/memoryless." Externally corroborates the
  §13.6 fix: append action history (k>0) to break the memoryless oscillation.
  URL: https://arxiv.org/pdf/2103.04351
- [POMDP memoryless geometry] — formal account of why memoryless policies are
  sub-optimal under partial observability (LIDAR-only + symmetric clutter = our case).
  URL: https://arxiv.org/pdf/2110.07409

### Term 3: actor regularization / capacity in offline RL
- [Beeson 2024] "The Role of Deep Learning Regularizations on Actors in Offline RL"
  (also cited in batch_1) — THE concrete recipe: for IQL the best actor combo is
  **Dropout 0.1-0.2 + LayerNorm + L1/Elastic-Net weight decay (1e-4..1e-2)**, ~+6% avg;
  dropout 0.1 optimal, >0.3 hurts; LayerNorm eliminates dead neurons. Regularization
  "particularly valuable on sparse / high-dim-action / complex tasks." This is the
  direct stabilizer for B1's wide-core actor val-loss divergence, and it is fully
  compatible with the wired IQL trainer (no value-side change).
  URL: https://arxiv.org/html/2409.07606v3
- [Sparse-Reg 2025] "Improving Sample Complexity in Offline RL using Sparsity" — sparsity
  regularization curbs overfitting in low-data offline RL. URL: https://arxiv.org/pdf/2506.17155

## Interpretation
The actor-stability lever is now CONCRETE and IQL-compatible: add Dropout(0.1-0.2) to the
(512,256,128) actor (keep LayerNorm; consider weight decay), optionally with a lower actor
LR — directly the fix for B1's val-loss divergence, no value-side change, disentangled
from expectile (revert τ=0.7 to close the confound). The freeze lever is also concrete:
turn on action history (k>0; B1 ran k=0) and/or an inertia/commitment bias — externally
corroborated that memory-based > reactive and that inertia kills the same-input-flip
oscillation. Data-side: GuDA-style translate/rotate/reflect augmentation of the existing
demos (slice-only-compatible: transform, don't re-collect). I have enough field context
across all three of the brainstormer's required directions.

## ENOUGH
Field context is sufficient for the brainstormer to design a batch-2 slot: it has (1) a
concrete IQL-compatible actor-stabilization recipe (dropout+LN+wd / lower LR) that also
disentangles the τ confound, (2) a within-constraint anti-freeze formulation lever
(action-history k>0 / inertia-commitment, §13.6-aligned), and (3) a slice-only data
augmentation option (GuDA / S4RL state noise). Stopping at iteration 2.
