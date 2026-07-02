# Iteration 1 — Stream `d07`, Batch 4

## Prompt to kkanbu
(verbatim — the full packed-context prompt; abbreviated markers `[…]` only where a block is reproduced in summary_so_far.md)

You are designing ONE experiment slot for stream `d07`, batch 4 (cross-stream champion line). [Packed context: batch-4 committed focus = (τ × DELTA_MAX) 2D grid on the FROZEN d07-B3 champion; parent-card d07-B3 facts — inference-time collision-cone filter, gate = per-64-beam closing-speed × inverse-TTC > τ, regulation = kinematic envelope + decel-cap |Δv|≤DELTA_MAX; B3 swept ONLY τ∈{0.5,1.0,1.5,2.5}, DELTA_MAX FROZEN 0.15, A_DEC=2.0/D_MARGIN=0.5/LAMBDA_ENV=1.0; result single-peaked 87.54(off)→69.61(0.5)→88.30(1.0)→92.43(1.5 PEAK)→90.28(2.5); tau_1.5=92.43±0.69 CI[91.89,93.28] clean champion; mechanism verified per-episode 39 flips vs 11 give-back; τ=0.5 = over-firing rate-limiter. Filter code already parameterizes delta_max. Prior facts: d07-B2 δ0.16 knife-edge margin regime = MARGIN not competence limit; d10-B2 blunt decel converts collisions→FALLS → fall-rate a first-class guard. Your two ENOUGH-turn directives: (1) grid must carry ridge-vs-artifact CONTROL not blind sweep — hold one lever constant, probe whether give-back moves with GATE or CAP at δ0.12/0.16; (2) keep single-lever, DEFER regulation FORM + transfer thread. Legality: eval-time reconfiguration on FROZEN champion, no retraining/checkpoint writes; confirm swept object is the (τ,DELTA_MAX) grid. Full §5 immutables block (8 items) included verbatim. Anchor-reference: d07 hybrid → list of 1–2 paradigm stream names; available privileged_rl 85.83 / pure_rl 82.99 / pil_control 78.72 / pil_trajectory 63.38 / offline_rl 62.98; B3 used ["privileged_rl"].] Return schema (a)category (b)motivation (c)concrete config = grid points + ridge-vs-artifact control (d)expected outcome (e)expected_falsification one sentence (f)anchor_reference.

(The complete verbatim prompt text is preserved in the orchestrator transcript / summary_so_far.md; the immutables block was included verbatim per §4.5.)

## kkanbu response (verbatim; truncated by max_tokens mid-(c))
Confirmed up front: the swept object is the (τ, DELTA_MAX) filter grid on the FROZEN d07-B1 armA weights — an eval-time reconfiguration, no gradients, no checkpoint writes. Every cell is a measurement, not a training run. That's exactly the cheap many-seed setup I asked for in B3 part-7, and I'm committing to it.

(a) category: mechanism-vs-artifact 2D operating-point sweep (eval-time filter grid).

(b) motivation: I said it plainly on B3 — I swept ONE axis of a genuinely 2D knob, and the whole τ=0.5 catastrophe is a decel-cap artifact, so the τ=1.5 peak is almost certainly conditional on DELTA_MAX=0.15. This is not about buying another point of composite; a score I can't explain mechanistically isn't a real result to me. The only question worth this slot: is that peak a genuine invariant of the reactive-operating-point mechanism riding a clean ridge, or an artifact of one unswept pilot constant? If the peak moves COHERENTLY along the surface, it's a mechanism; if it's fragile to DELTA_MAX, I've been reading an artifact.

(c) concrete config — grid: τ ∈ {1.0, 1.5, 2.5} s⁻¹ (drop the τ=0.5 catastrophe cell — it's a confirmed rate-limiter over-fire, not information I need to re-buy) × DELTA_MAX ∈ {0.075, 0.15, 0.30, 0.60} m/s, i.e. half, the frozen value, 2×, 4×. Optionally add τ=2.0 if a cell budget allows, but keep it to a 3×4 core for attribution. Held constant: frozen champion weights, collision-cone geometry, A_DEC=2.0 / D_MARGIN=0.5 / LAMBDA_ENV=1.0, the six-density eval sweep + fixed composite weighting, the regulation FORM (projection-subtract, deferred). Same 3-seed eval-only, det flags ON. RIDGE-vs-ARTIFACT control (an ANALYSIS design, NOT a second lever): at the high-δ bands 0.12 and 0.16 that carry the composite weight, decompose per-cell into the three per-episode event classes B3 already gives me — collision→success FLIPS (rescues), success→collision GIVE-BACKS, and the third that d10-B2 taught me hides the real cost, collision→FALL conversions. Then read the surface two ways: (i) hold DELTA_MAX at 0.15 and vary τ — does the rescue/give-back balance move with the GATE? (ii) hold τ at 1.5 and vary DELTA_MAX — does it move with the CAP? If the argmax-composite ridge tracks τ coherently across DELTA_MAX values (peak stays near τ≈1.5 or shifts smoothly), it's a mechanism invariant. If the whole th[TRUNCATED]

## Status
- Slot covered: partial (proposal committed but response truncated by max_tokens before (d)/(e)/(f))
- Skipped this turn (with reason): no
- Reopen candidates resolved: n/a (none exist for d07)
- Extra context kkanbu requested: none — truncation was a token-budget artifact, not a context request

## Immutables block included verbatim in this prompt (§4.5)
The following §5 immutables block was sent verbatim inside the turn-1 kkanbu prompt (reproduced here in full for the record):
> Your proposal MUST respect these program.md §5 immutables. Do not vary any:
> 1. Perception: LIDAR only — no depth/camera/RGB.
> 2. Locomotion frozen — joint-controller checkpoint read-only; no gradients into it.
> 3. Environment fundamentals fixed — physics, 30×30 m room, obstacle-generation logic.
> 4. Evaluation pipeline fixed — the six-density sweep {0.01,0.02,0.04,0.08,0.12,0.16} with fixed composite weighting [1,1,1,1.5,2,2.5]/9.0; only target density varies.
> 5. Training-data scale fixed — ~10k-scale demos; no 10× scale-up.
> 6. Core MLP (512,256,128) immutable — auxiliary modules around it free.
> 7. Env = Go1NavigationForestEnvV5.
> 8. No curriculum — training-time obstacle density (δ=0.04), room size, obstacle params, reward weights, goal distribution stay fixed across training steps within a run. Optimization-side schedules (LR, warmup, batch size, exploration noise/entropy) are NOT curriculum and are permitted.
