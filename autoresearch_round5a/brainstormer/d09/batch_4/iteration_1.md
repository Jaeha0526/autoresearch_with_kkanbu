# Iteration 1 — Stream `d09`, Batch 4

## Prompt to kkanbu
(learn=False; new session; profile=scientist)

> You are designing ONE experiment for stream `d09`, batch 4 (d09-B4) of a quadruped-navigation autoresearch program. d09 is a "totally new idea" / paradigm-discovery stream chasing density-invariant OOD competence; it is ANCHORLESS (anchor_reference = null; the bar is your expected_falsification clause). You design the slot; I record it verbatim.
>
> === SUMMARY SO FAR ===
> [Within-stream history — all FALSIFIED]
> - d09-B1 FALSIFIED (opposite sign): shared-trunk occluded-LIDAR-occupancy-completion predictive aux head ON cratered the OOD tail (composite 46.1 vs OFF 77.6). Mechanism: ANY shared-trunk aux objective STEALS the avoidance control gain. d09 OFF baseline established = LIDAR-Attention + 3-step action-history velocity BC student, composite ~77.6, ~69% @ delta=0.16. OFF avoids via a HIGH-GAIN committed goal-following circuit.
> - d09-B2 FALSIFIED: zero-gradient downstream HyRL hysteresis deadband on the frozen OFF core. Best 77.06 < 77.6; lift uniform +1-2pp. Mechanism: frozen policy emits ZERO decisive reversals; braking COLLAPSES in clutter -> failure is UPSTREAM in perception/representation.
> - d09-B3 CATASTROPHICALLY FALSIFIED: CCBF value-gradient CBF-decrease shaping at the policy head (sg into trunk), lambda=1.0. Composite 2.85; collision 89-95% at EVERY density. Mechanism: value-gradient shaping inflates vx input-gain ~1.5-1.6x EVEN ON-MANIFOLD; no salvageable lambda window. B3 part-7 verdict (kkanbu's): the disease is COVERAGE not the penalty -- BC policy free-runs where demos never anchored it (>3m clearance / near-empty). B4 = direction (c): augment demo coverage of the >3m-clearance/near-empty regime, re-eval OFF alone, same OOD-tail density-invariance falsifier.
>
> [This-batch websearch — "For the brainstormer"]
> - COMMITTED DIRECTION: attack OOD COVERAGE not the safety objective. Re-establish OFF (no value head, no in-training value-grad shaping) PLUS a DERIVED augmented dataset covering near-empty / >3m-clearance OOD regime.
> - Two legal coverage routes (fully OFFLINE, no online OOD rollout, derived dataset only): (1) DART [Laskey 2017] error-matched OPTIMIZED noise into v5_clean supervisor actions to manufacture off-manifold recovery states. (2) DADAgger [Tang 2023] ensemble action-variance flags off-manifold/near-empty states, privileged expert relabels ONLY those, offline state-synthesis.
> - Non-negotiables: (a) coverage-fixed ABLATION; (b) mechanistic PROBE distinguishing coverage-induced invariance vs union-memorization; sharp falsifier "invariance is dead if performance tracks the synthesized support boundary rather than holding across an UNSYNTHESIZED density band"; (c) keep d09-B4 as DATA-COVERAGE anchoring of the BC trunk, NOT a new encoder objective (distinct from d08).
>
> === IMMUTABLES BLOCK (program.md §5 — proposal MUST respect; do not vary any) ===
> 1. Perception: LIDAR only — no depth/camera/RGB.
> 2. Locomotion frozen — read-only; no gradients into it.
> 3. Environment fundamentals fixed — physics, 30x30 m room, obstacle-generation logic.
> 4. Evaluation pipeline fixed — six-density sweep (0.01,0.02,0.04,0.08,0.12,0.16) + fixed composite weighting; only target density varies.
> 5. Training-data scale fixed — ~10k-scale demos; no 10x. DERIVED/augmented dataset from v5_clean allowed; do NOT modify canonical v5_clean; same order of magnitude.
> 6. Core MLP (512,256,128) immutable — aux modules around it free.
> 7. Env = Go1NavigationForestEnvV5 — not V3, not a new variant.
> 8. No curriculum — delta=0.04 etc fixed across steps; LR/warmup/batch/noise schedules OK. ALSO no online OOD-density rollout.
> ALSO §12.8: aux heads only on DETACHED features; only modules AROUND the immutable core MLP are free.
>
> === QUESTION ===
> Propose ONE experiment for d09-B4 attacking OOD COVERAGE via a DERIVED/augmented dataset built from v5_clean, re-establishing the d09 OFF baseline as the comparison arm. Return: category; motivation; concrete config (which route DART vs DADAgger; exactly HOW the derived dataset is built offline; the SINGLE axis vs OFF; what is held identical; the coverage-fixed ABLATION; the coverage-vs-memorization PROBE); expected outcome (metric, magnitude vs ~77.6 / ~69%, why); expected_falsification (one sentence encoding the synthesized-support-boundary-vs-unsynthesized-band falsifier); anchor_reference null. 1+2 seed staging applies. If you need more context say what; if nothing compelling, say skipped + reason.

## kkanbu response (verbatim; JSON-decoded)
> category: derived-coverage BC anchoring of the >3m-clearance/near-empty regime, DART-route, single-axis vs the d09 OFF baseline.
>
> motivation: B1 told me any shared-trunk aux STEALS the avoidance control gain; B2 told me a frozen-core downstream patch can't manufacture a flip event the policy never makes — the failure is upstream; B3 told me, in my own part-7 verdict, that the disease is COVERAGE, not the penalty — the BC policy free-runs precisely where the demos never anchored it (>3m clearance, near-empty). So B4 stops touching the objective entirely and attacks the one thing my own evidence keeps pointing at: the demos don't anchor control behavior in the sparse/open regime, so the high-gain committed circuit free-runs there. But I refuse to collapse coverage and generalization — that's Chollet's worry and it's load-bearing here. So this experiment is built to distinguish a genuinely density-invariant control circuit from a memorized union of synthesized states.
>
> concrete config: ROUTE = DART optimized-noise (not DADAgger). I pick DART because it manufactures off-manifold RECOVERY states purely offline from the v5_clean supervisor without ever rolling the student out — DADAgger needs the student's action-variance to flag states, which risks leaning on the very free-running policy I'm trying to fix. Construction: take the canonical v5_clean demos (never modified). For the subset of demo states with min-clearance >3m / near-empty geometry, inject error-matched OPTIMIZED Gaussian noise into the v5_clean SUPERVISOR's actions, propagate one step to manufacture off-manifold states in that open regime, then relabel those manufactured states with the v5_clean supervisor's corrective action. This yields a DERIVED dataset, same ~10k order of magnitude, anchoring control behavior in the >3m regime — no online rollout, no curriculum (training density stays delta=0.04), no encoder/representation objective (this is pure BC-target coverage of the control trunk, distinct from d08). HELD IDENTICAL across both arms: LIDAR-Attention + 3-step action-history (k=3) velocity BC student, core MLP (512,256,128), env V5, delta=0.04 training, the full six-density eval sweep, no value head, no shaping. SINGLE AXIS = presence/absence of the DART-augmented >3m-clearance coverage. COVERAGE-FIXED ABLATION arm: hold the synthesized coverage volume FIXED but SHUFFLE the corrective relabels (or replace optimized error-matched noise with isotropic non-recovery noise of equal magnitude) — same support, broken recovery structure; if the lift survives, it was union-memorization of states, not an induced recovery circuit. MECHANISTIC PROBE: I deliberately synthesize coverage of an INTERIOR clearance band (say >3m up to some boundary) and LEAVE A GAP — then probe whether the [continued in iteration_2]

## Status
- Slot covered: partial (answer truncated mid-probe by max_tokens; continued in iteration 2)
- Skipped this turn (with reason): no
- Reopen candidates resolved: n/a (none exist)
- Extra context kkanbu requested: none (asked for none; ran out of tokens)
