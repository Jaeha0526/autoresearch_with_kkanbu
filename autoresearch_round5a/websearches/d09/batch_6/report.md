# Websearch Report — Stream `d09`, Batch 6

**Stream**: d09 (new / paradigm-discovery — anchorless; falsification-clause path per ADR 0009; DAgger/history-conditioning line now pivoted to attacking the k=3 action-history self-echo COPYCAT coupling)
**Batch**: 6
**Total iterations**: 3 (kkanbu declared ENOUGH on turn 3)
**Total WebSearch calls**: 6 (3 per turn × 2 search turns)
**Total WebFetch calls**: 6 (3 in iteration 1, 3 in iteration 2; no PDF overflows — abs/html pages used)
**Cap hit**: no (closed at iteration 3 of 5)
**kkanbu unreachable events**: 0 (profile=scientist verified active before first call; session d672f9e3-9ad6-49a7-a321-5d7149a4f869 reused across all 3 turns; learn=False on every call)

## Conversation trace with kkanbu

### Turn 1
**kkanbu asked for** (chase the copycat/self-echo mechanism, not the score):
- "causal confusion imitation learning history removal" (the copycat problem — past actions as a BC shortcut)
- "information bottleneck imitation learning action input stop-gradient" (has anyone bottlenecked/gradient-blocked an action channel to kill a shortcut?)
- "jacobian sensitivity out-of-distribution generalization invariance neural policy" (is distance-invariant sensitivity a formalized generalization criterion?)

**Search resolution**:
- Term 1 → [see iteration_1.md](iteration_1.md)
  - Key finding: de Haan/Jayaraman/Levine 2019 "Causal Confusion in Imitation Learning" — BC is non-causal, more info → worse; policy latches on spurious correlates (its own past actions). [cite: https://arxiv.org/abs/1905.11979]
  - Key finding: 2504.14709 "Exposing the Copycat Problem of Imitation-based Planner" — closed-loop causal benchmark; copycat is a CLOSED-LOOP failure invisible to open-loop/BC-val metrics (mirrors OFF's lowest-val-loss-worst-closed-loop). [cite: https://arxiv.org/abs/2504.14709]
  - Key finding: history-dropout (50%, current-state-only at inference) surpasses full-history — cheapest channel-severing baseline. [cite: https://arxiv.org/pdf/2404.02524]
- Term 2 → [see iteration_1.md](iteration_1.md)
  - Key finding: VDB (Peng 2018) is IB-for-IL but on the DISCRIMINATOR, not a specific action-history input channel. [cite: https://arxiv.org/abs/1810.00821]
  - Near dead-end: 2508.06426 "Shortcut Learning in Generalist Robot Policies" targets VISUAL shortcuts w/ data-centric fixes; explicitly NOT action-history/proprioception, no model-centric fixes. [cite: https://arxiv.org/html/2508.06426v1]
- Term 3 → [see iteration_1.md](iteration_1.md)
  - Key finding: 2511.19525 "Shortcut Invariance: Targeted Jacobian Regularization" — flatten the input-output Jacobian ALONG shortcut axes → functional OOD invariance; literature twin of d09's select-on-jacobian-invariance (but train-time regularizer). [cite: https://arxiv.org/abs/2511.19525]
  - Key finding: Novak 2018 "Sensitivity and Generalization" — input-output jacobian sensitivity correlates with generalization. [cite: https://openreview.net/forum?id=HJC2SzZCW]

### Turn 2
**kkanbu asked for** (close the channel-specific angle + the selection-criterion angle; empty results would themselves be a clean "no precedent" result):
- "causal confusion proprioception state history dropout robot policy" (nearest embodied/locomotion neighbors)
- "gradient stopping input channel ablation / feature-level stop-gradient spurious correlation" (does channel-wise stop-gradient exist as a no-new-loss move?)
- "jacobian sensitivity model selection OOD generalization criterion" (jacobian-as-selection vs jacobian-as-regularizer)

**Search resolution**:
- Term 1 → [see iteration_2.md](iteration_2.md)
  - Key finding (STRONGEST HIT): 2010.14876 "Fighting Copycat Agents in Behavioral Cloning from Observation Histories" — BC cheats by predicting the expert's PREVIOUS action; distribution shift amplifies it; fix = ADVERSARIAL removal of previous-action info at train time while keeping next-action info. Near-exact precedent + a grounded THIRD decoupling-arm design. [cite: https://arxiv.org/abs/2010.14876]
  - Key finding: 2507.22380 "Resolving Causal Confusion in Observations" (robotic IL) — learns a causal structural function embeddable in ACT; likely a NEW loss (outer comparison, not core ablation). [cite: https://arxiv.org/abs/2507.22380]
- Term 2 → [see iteration_2.md](iteration_2.md)
  - Key finding: DFR (Kirichenko 2022) last-layer retraining removes spurious reliance with NO new loss/arch, minutes on one GPU — constraint-safe cheap strip. [cite: https://arxiv.org/abs/2204.02937]
  - Partial dead-end: NO plain channel-wise stop-gradient on an action-history input found; closest = adversarial removal + history-dropout + last-layer reweighting. [cite: https://arxiv.org/html/2501.14182]
- Term 3 → [see iteration_2.md](iteration_2.md)
  - Key finding: jacobian sensitivity predictive of generalization at individual test points (Novak); post-hoc sensitivity signals exist for OOD detection (2402.10062). But policy-selection on jacobian DISTANCE-invariance across OOD densities has no direct precedent → d09's own. [cite: https://research.google.com/pubs/archive/46649.pdf ; https://arxiv.org/pdf/2402.10062]

### Turn 3 — ENOUGH
**kkanbu declared ENOUGH** (verbatim in [iteration_3.md](iteration_3.md)). Rationale: both flagged gaps closed; the slot shape is clear — three decoupling arms (stop-gradient / bottleneck / adversarial removal) severing the SAME action-history channel by different routes, so surviving OOD generalization must be a learned invariant not smuggled coverage; keep 2507.22380's causal-structural loss OUT of the core ablation (violates no-new-loss/arch constraint) as an outer comparison only; jacobian distance-invariance is the selection criterion; history-dropout anchors the cheap low end. No search run after ENOUGH.

## Citations summary
- [de Haan, Jayaraman, Levine 2019] "Causal Confusion in Imitation Learning" (NeurIPS) — https://arxiv.org/abs/1905.11979 — used in: iteration_1 (Term 1). Foundational: more info → worse; past actions as spurious correlate.
- [2025] "Exposing the Copycat Problem of Imitation-based Planner" — https://arxiv.org/abs/2504.14709 — used in: iteration_1 (Term 1). Closed-loop copycat benchmark; copycat invisible to open-loop metrics.
- [2024] "Versatile Behavior Diffusion / traffic agent sim" (history-dropout precedent) — https://arxiv.org/pdf/2404.02524 — used in: iteration_1 (Term 1). 50% history-dropout surpasses full-history.
- [2023] "Initial State Interventions for Deconfounded Imitation Learning" — https://arxiv.org/abs/2307.15980 — used in: iteration_1 (Term 1, surfaced). De Haan-lineage remedy.
- [Peng et al. 2018] "Variational Discriminator Bottleneck (VDB)" — https://arxiv.org/abs/1810.00821 — used in: iteration_1 (Term 2). IB-for-IL on the discriminator, not a channel.
- [2025] "Shortcut Learning in Generalist Robot Policies" — https://arxiv.org/html/2508.06426v1 — used in: iteration_1 (Term 2). Visual shortcuts, data-centric; near dead-end for action-history.
- [2025] "Shortcut Invariance: Targeted Jacobian Regularization in Disentangled Latent Space" — https://arxiv.org/abs/2511.19525 — used in: iteration_1 (Term 3). Flatten jacobian along shortcut axes → OOD invariance (train-time reg).
- [Novak et al. 2018] "Sensitivity and Generalization in Neural Networks" (ICLR) — https://openreview.net/forum?id=HJC2SzZCW ; https://research.google.com/pubs/archive/46649.pdf — used in: iteration_1 (Term 3), iteration_2 (Term 3). Jacobian sensitivity ↔ generalization, per-test-point.
- [1906.05437] "Conditioning of RL Agents / Jacobian condition-number policy regularization" — https://arxiv.org/pdf/1906.05437 — used in: iteration_1 (Term 3, surfaced).
- [Chuang, Yang et al. 2020] "Fighting Copycat Agents in Behavioral Cloning from Observation Histories" (NeurIPS) — https://arxiv.org/abs/2010.14876 — used in: iteration_2 (Term 1). STRONGEST precedent: adversarial removal of previous-action nuisance; distribution-shift amplification.
- [2025] "Improving Generalization of Robotic IL by Resolving Causal Confusion in Observations" — https://arxiv.org/abs/2507.22380 — used in: iteration_2 (Term 1). Causal structural function in ACT; likely new-loss → outer comparison only.
- [2025] "Generalized Locomotion in Out-of-distribution Conditions" — https://arxiv.org/pdf/2507.04039 — used in: iteration_2 (Term 1, surfaced). Nearest quadruped OOD neighbor.
- [Kirichenko, Izmailov, Wilson 2022] "Last Layer Re-Training is Sufficient for Robustness to Spurious Correlations" (DFR) — https://arxiv.org/abs/2204.02937 — used in: iteration_2 (Term 2). Cheap no-new-loss post-hoc strip.
- [2025] "Post-hoc Spurious Correlation Neutralization with Single-Weight Fictitious Class Unlearning" — https://arxiv.org/html/2501.14182 — used in: iteration_2 (Term 2). Single-weight edit strip.
- [2024] "All Layer Deep Feature Reweighting" — https://arxiv.org/html/2409.14637v1 — used in: iteration_2 (Term 2, surfaced). DFR beyond last layer.
- [2024] "Optimal Parameter and Neuron Pruning for OOD Detection" — https://arxiv.org/pdf/2402.10062 — used in: iteration_2 (Term 3). Post-hoc sensitivity signal (for detection).

## Dead ends
- **Channel-wise STOP-GRADIENT on an action-history INPUT as a plain architectural/inference-time move** (Term 2, turn 2): no direct precedent. Not a search failure — a genuine gap. Closest constraint-safe neighbors: adversarial removal (2010.14876), history-dropout (2404.02524), last-layer reweighting/DFR (2204.02937). Flagged so the brainstormer can claim the exact stop-gradient arm as d09's own while grounding it in these neighbors.
- **Policy selection on jacobian DISTANCE-invariance across OOD densities** (Term 3, both turns): no direct precedent. Jacobian sensitivity is an established generalization/OOD-detection signal (Novak 2018; 2402.10062) but not as a cross-density policy-selection criterion — genuinely d09's protocol.
- **2508.06426 "Shortcut Learning in Generalist Robot Policies"** (Term 2, turn 1): looked on-topic but targets VISUAL shortcuts with DATA-centric fixes and EXPLICITLY excludes action-history/proprioception and model-centric fixes — not usable for the channel question.

## For the brainstormer
- **The B6 direction is textbook-grounded, and the OFF anomaly is now literature-explained.** The k=3 action-history self-echo is the classic COPYCAT / causal-confusion shortcut (de Haan 2019 1905.11979; "Fighting Copycat Agents" 2010.14876): a BC policy predicts the expert's PREVIOUS action, which distribution shift amplifies at deployment — exactly why d09-B5's OFF got the lowest val-loss and the worst closed-loop score. Cite this to frame the whole batch; the copycat is a closed-loop failure invisible to BC-val metrics (2504.14709 built a closed-loop causal benchmark on precisely this).
- **Line up THREE decoupling arms that sever the SAME action-history channel by different routes** (kkanbu's committed design): (1) STOP-GRADIENT on the action-history input (the plain no-new-loss move — d09's own contribution, no direct precedent); (2) INFORMATION BOTTLENECK on the channel (grounded by VDB 1810.00821, though VDB is discriminator-level not channel-level); (3) ADVERSARIAL REMOVAL of the previous-action nuisance while retaining next-action info (2010.14876 — the near-exact precedent). Anchor the cheap low end with a HISTORY-DROPOUT baseline (2404.02524, 50% dropout beats full-history). Keep DART (perturb-to-shed) as the shed-via-perturbation comparison and a PRESERVE-COUPLING control (per B5 part 7).
- **Select on jacobian DISTANCE-INVARIANCE across OOD densities, NOT composite** (kkanbu, load-bearing). This protocol has no direct precedent (d09's own), but is well-supported: input-output jacobian sensitivity ↔ generalization (Novak 2018), and jacobian regularization along shortcut axes buys OOD invariance (Shortcut Invariance 2511.19525). Use the promoted `tools/manifold_distance_invariance_summary.py` (scores OOD generalization by jacobian distance-invariance) as the selection instrument, with `matched_state_gain_vs_manifold_distance.py` for the g_recent/k_e gate readings — same instruments as B5, so the comparison is apples-to-apples.
- **Respect the no-new-loss/paradigm constraint — keep causal-structural-loss methods OUT of the core ablation.** 2507.22380 (learned causal structural function in ACT) likely violates program.md §5's negation (no new losses/paradigms/architectures); kkanbu explicitly wants it kept out of the core control as at most an OUTER comparison. If a constraint-safe cheap strip is needed, DFR last-layer retraining (2204.02937) / single-weight editing (2501.14182) are no-new-loss post-hoc options — but note they are analogies, not action-history-channel methods.
- **Falsifiable prediction to pre-register** (from B5 part 7): any arm that drives jacobian distance-invariance recovers DART-level-or-better OOD generalization; any arm that PRESERVES g_recent shows the jacobian collapse/invert OOD regardless of in-distribution score. A distance-invariant jacobian WITHOUT OOD generalization, or DART-level generalization WITH a collapsing jacobian, falsifies the mechanism story.
- **Honor the hard constraints:** LIDAR-only student (V5 75D = 2 goal + 64 LIDAR + 9 action-history for k=3), frozen locomotion, core MLP (512,256,128) immutable, V5 env, train ONLY at δ=0.04, no curriculum, do NOT modify canonical v5_clean. d09 is anchorless → verdict on pre-registered ABSOLUTE bars + the jacobian-invariance gate, not a vs-anchor composite.
