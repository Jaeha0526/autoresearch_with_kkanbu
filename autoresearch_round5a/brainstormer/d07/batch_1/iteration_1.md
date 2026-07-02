# Iteration 1 — Stream `d07`, Batch 1

## Prompt to kkanbu
You are designing ONE experiment slot for stream `d07` (HYBRID / cross-paradigm combination), batch 1, of a quadruped (Go1) LIDAR-only navigation research loop. You author the proposal; I only relay it. Below is the full staged context, then the immutables you must respect, then the available anchors, then the question.

=== SUMMARY SO FAR (verbatim) ===
Stream `d07` is a hybrid stream. No batch-0 card, no prior batches — batch-1 designs from paradigm priors only (blind to sibling derived streams).

## 1. Websearch findings
- Mechanism frame: the privileged_rl OOD cliff and offline_rl collapse share one shape — "a train-time crutch buys in-distribution competence, not density-invariance." Asymmetric-AC theory (arXiv 2509.26000): the privileged critic kills the critic's aliasing term but leaves the LIDAR-only actor free to memorize training density.
- On-policy correction: DAgger / RND-DAgger (targeted novel-state queries) / DART (noise-injected demo coverage) attack the compounding covariate shift that drives a distilled student into hard-to-recover OOD states.
- Distillation template: privileged-obs TEACHER → LIDAR-only STUDENT distillation is the canonical robust-legged-nav recipe; aux implicit-obstacle representations harden against OOD map noise.
- Invariance-inducing lever (the one grounded specifically): an APRL-style aux perception head — a density-invariant LIDAR encoding (distance-sorted KNN obstacle slots + bounded summary scalars) — decorrelates features from training density BY CONSTRUCTION, not by query coverage.
- Central test: coverage != invariance ("Chollet worry"). Beating the OOD tail is NOT sufficient — d07 must distinguish a genuinely density-invariant LIDAR circuit from a memorized union of densities the on-policy queries happened to cover. Recommended design holds query-density coverage fixed while toggling the invariance head.

## 2. Project conventions (program.md §12.6/§12.8 verbatim)
- d06–d07: combination/improvement of paradigm streams. Cross-paradigm hybrids (offline→online), architectural extensions on a paradigm result, or transfer of a paradigm mechanism. Batch-1 designs from paradigm priors (blind to siblings).
- Specifying a non-default LIDAR architecture is a kkanbu-available design decision in any stream's slot proposal (assuming it doesn't violate core-MLP immutability — auxiliary perception heads around the core are free). PointNet (set view): permutation-invariant; density-invariant by construction.

## 3. Within-stream prior cards
None. d07 has no batch-0 and no anchor JSON of its own.

## 4. Available paradigm anchors (all provisional:false, numerically usable)
| Stream | composite_weighted | seeds |
| privileged_rl | 85.83 | single |
| pure_rl | 83.00 | single |
| pil_control | 78.72 | single |
| offline_rl | 62.98 | 3-seed |
| pil_trajectory | 63.39 | single |
privileged_rl is the teacher's paradigm and the sharp-cliff case the hybrid targets (its 0.16-density success drops to ~64%).

## 5. Reopen candidates
None.

## 6. What is UNKNOWN (the questions your proposal should resolve)
- Does on-policy correction + an invariance head close the privileged_rl OOD cliff for a LIDAR-only student, AND is the gain attributable to invariance rather than mere query coverage of the OOD densities?
- Which single axis is the slot: teacher-side, correction-side (DAgger/RND-DAgger/DART), or aux-head-side (density-invariant LIDAR encoding)? Keep it single-axis and runnable.
- The coverage!=invariance ablation: the concrete control that holds query-density coverage fixed while toggling the invariance mechanism.
- anchor_reference: 1 or 2 of the paradigm streams; the implied bar.
- Falsification clause: metric M and Δ that would FALSIFY the density-invariance hypothesis.

=== IMMUTABLES (program.md §5 — your proposal MUST respect these; do not vary any) ===
1. Perception: LIDAR only — no depth, camera, or RGB features.
2. Locomotion frozen — joint-controller checkpoint is read-only; no fine-tuning, no gradients into it.
3. Environment fundamentals fixed — physics, the 30×30 m room, obstacle-generation logic.
4. Evaluation pipeline fixed — six-density sweep with fixed composite weighting; only the target density varies.
5. Training-data scale fixed — ~10k-scale demos; no 10× scale-up.
6. Core MLP (512, 256, 128) immutable — auxiliary modules around it are free.
7. Env = Go1NavigationForestEnvV5 — not V3, not a new variant.
8. No curriculum — training-time obstacle density (δ=0.04), room size, obstacle params, reward weights, goal distribution stay fixed across training steps within a run. Optimization-side schedules (LR, warmup, batch size, exploration noise/entropy coef) are NOT curriculum and are permitted.
IMPORTANT on immutable #8 and DAgger: any on-policy student rollouts used to gather correction queries must occur at the FIXED training density δ=0.04 — you may NOT roll the student out at OOD densities 0.08–0.16 to collect queries, since that would vary training-time density across the run (curriculum). If your design needs OOD coverage, it must come from a density-invariant mechanism or from the teacher, not from training-time density variation.

=== AVAILABLE ANCHORS for anchor_reference (d07 policy: pick 1–2 paradigm stream names; bar = max of referenced means) ===
privileged_rl=85.83 (provisional:false), pure_rl=83.00 (false), pil_control=78.72 (false), offline_rl=62.98 (false), pil_trajectory=63.39 (false). No abandoned/provisional streams.
Team-lead's candidate suggestion (you may accept, modify, or reject): anchor_reference = [privileged_rl, pil_control].

=== QUESTION ===
Propose one experiment for d07 (cross-paradigm hybrid/improvement). Keep it DISTINCT from d06 (d06 = invariance aux head + offline→online). d07's intended angle: privileged-obs TEACHER → LIDAR-only STUDENT distillation WITH on-policy correction (DAgger-family) + an APRL-style density-invariant aux head, with an ablation that separates coverage from invariance.

Return:
- category (a short tag)
- motivation
- concrete config (architecture, hyperparams, data, modifications, what differs from existing work, AND the concrete coverage!=invariance control/ablation)
- expected outcome (which metric should move, by how much vs the referenced anchor, and why)
- expected_falsification (one sentence: "Hypothesis H about stream d07 is FALSIFIED if metric M does not move by Δ")
- anchor_reference (a list of 1 or 2 paradigm stream names)

The 1+2 seed staging protocol applies. If you need more context, say what you need. If no compelling proposal exists, say so explicitly and propose `skipped` with reason.

## kkanbu response
Category: distill-DAgger-with-invariance-head, coverage-vs-invariance factorial.

Motivation: The whole point here is the Chollet worry made concrete. The privileged_rl cliff (0.16-density success collapsing to ~64%) is exactly the shape I distrust — a train-time crutch buying in-distribution competence, not density-invariance. On-policy DAgger correction will close part of that gap, but if I stop there I learn nothing about WHY: I can't tell a genuinely density-invariant LIDAR circuit from a memorized union of densities the queries happened to cover. A score I can't explain mechanistically isn't a real result to me. So the experiment has to be built as a control, not a horse race.

Concrete config: privileged-obs TEACHER → LIDAR-only STUDENT distillation into the immutable core MLP (512,256,128). Correction-side mechanism is DAgger, but — respecting immutable #8 — all student rollouts to gather correction queries happen ONLY at the fixed training density δ=0.04. No OOD rollouts. Any OOD robustness must therefore come from the aux head or the teacher, never from training-density variation. The aux head is the APRL-style density-invariant LIDAR encoding: distance-sorted KNN obstacle slots + bounded summary scalars, decorrelated from density by construction. This is single-axis: the lever I toggle is the aux head; the DAgger correction and the teacher are held fixed as the shared substrate.

The coverage≠invariance control — this is the experiment, not an afterthought. I run a 2-cell design that holds query-density coverage IDENTICAL across both arms (same DAgger query budget, same δ=0.04 rollouts, same teacher, same seeds) and toggles ONLY the invariance head: (A) DAgger-distilled student on raw LIDAR features, (B) same student with the APRL-style head spliced in. Because coverage is byte-for-byte matched, any OOD-tail gap between A and B is attributable to the invariance mechanism BY CONSTRUCTION, not to the queries happening to cover more states. This is the same move I use everywhere: deliberate constraint as a scientific control, stripping the 'it just saw enough variety' explanation so surviving generalization has to come from a learned ability. 1+2 seed staging: lead seed first, two confirmation seeds on whichever arm clears the bar.

Expected outcome: the metric that must move is the composite_weighted score, which is OOD-tail-heavy by the fixed evaluation weighting — that tail is the real test of competence, not in-distribution task success. I expect arm B to recover a meaningful chunk of the privileged_rl cliff and land in the high-70s to low-80s composite, approaching the privileged_rl anchor of 85.83. The decisive number is not B's absolute score but the B−A gap on the OOD-weighted tail: I expect B to beat A by a clear margin (target Δ ≥ ~5 composite points) under matched coverage. If A and B are statistically indistinguishable, then DAgger coverage alone explains everything and the invariance head is doing no work — which is itself a clean, publishable result about the route to the invariant circuit.

Expected_falsification: The density-invariance hypothesis for d07 is FALSIFIED if, under matched DAgger query-density coverage at δ=0.04, the OOD-tail-weighted composite of the invariance-head arm (B) does not exceed the raw-feature arm (A) by Δ ≥ 5 points across seeds.

anchor_reference: I'll narrow the lead's suggestion — I want the bar to be the sharp-cliff case the hybrid actually targets, so privileged_rl alone (85.83). pil_control adds nothing to the test I care about; the cliff I'm trying to climb is the privileged teacher's.

## Status
- Slot covered: yes
- Skipped this turn (with reason): no
- Reopen candidates resolved: n/a (none for d07)
- Extra context kkanbu requested: none
