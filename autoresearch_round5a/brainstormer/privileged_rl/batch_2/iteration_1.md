# Iteration 1 — Stream `privileged_rl`, Batch 2

## Prompt to kkanbu
(verbatim — summary_so_far.md packaged + §5 immutables block + privileged_rl tailored question)

> You are designing the single experiment slot for stream `privileged_rl`, batch 2, of an autoresearch round on LIDAR-only quadruped (Go1) navigation. Below is the packaged context, then the immutables you must respect, then the question.
>
> === SUMMARY SO FAR (verbatim) === [contents of summary_so_far.md sections 1-6, verbatim — see summary_so_far.md in this directory]
>
> === IMMUTABLES (program.md §5 — your proposal MUST respect these; do not design an experiment that varies any) ===
> 1. Perception: LIDAR only — no depth, camera, or RGB features.
> 2. Locomotion frozen — the joint-controller checkpoint is read-only; no fine-tuning, no gradients into it.
> 3. Environment fundamentals fixed — physics, the 30x30 m room, and obstacle-generation logic.
> 4. Evaluation pipeline fixed — the six-density sweep with the fixed composite weighting; only the target density varies.
> 5. Training-data scale fixed — ~10k-scale demos; no 10x scale-up.
> 6. Core MLP (512, 256, 128) immutable — auxiliary modules around it are free.
> 7. Env = Go1NavigationForestEnvV5 — not V3, not a new variant.
> 8. No curriculum — training-time obstacle density (d=0.04), room size, obstacle params, reward weights, and goal distribution stay FIXED across training steps within a run. Optimization-side schedules (LR, warmup, batch size, exploration noise / entropy coefficient) are NOT curriculum and are permitted.
>
> === QUESTION ===
> Propose one experiment revisiting privileged RL — for example on the asymmetric-actor-critic side (privileged critic, LIDAR actor) or on the privileged-distillation side (privileged-obs teacher -> LIDAR student). Leverage the mechanism findings articulated in this stream's prior cards' parts 6-7. Return: category, motivation, concrete config (architecture, hyperparams, data, modifications, what differs from existing work — be specific about the gate form, which LIDAR beams, the TTC/clearance definition, the coefficient value or pilot range, and the frozen baseline it builds on), expected outcome (which metric should move, by how much vs this stream's own anchor 85.83 and vs B1's d0.16=72.67, and why), and expected_falsification (one sentence ... must guard BOTH bands per the trade-off finding). The 1+2 seed staging protocol applies. If you need more context, say what you need. If no compelling proposal exists, say so explicitly and propose `skipped` with reason.

(Full verbatim prompt text is reproduced from `summary_so_far.md` in this directory + the immutables block above + the question above; the summary block embedded all of sections 1-6 verbatim.)

## kkanbu response (verbatim; note: truncated at max_tokens, completed in iteration_2)
> Category: TTC-gated forward-speed brake reward term, single-axis on the B1 recipe. Motivation: six independent streams have now left the d0.16 tail flat, and d11-B2's kinematic evidence is the thing I can't explain away — 100% of those collisions are brake-avoidable (6-10 m/s² authority, ~0.12m stop distance) yet the policy drives ~1.26 m/s into a 0.62m contact radius with ZERO pre-contact braking. Every lever I've tried operates downstream of or orthogonal to the one channel that actually matters: forward-speed control. B1 captured component (a), the clearance-teaching, and left (b), the charge-through, untouched. This slot tests directly whether (a) and (b) ADD or TRADE OFF on the shared speed-vs-maneuvering Pareto — which is exactly the open question that cancelled B1's +8.7pp tail down to +0.82 at composite. I care about whether this works because I understand the mechanism, not because the number moves.
>
> Concrete config: keep B1's asymmetric clearance-critic (nearest-k=3 signed clearance appended to the privileged critic) IN PLACE, actor LIDAR-only 75D, core MLP and loco frozen, restore-continuation from the B0 checkpoint 000125798400, 5e8 steps, all of lr=5.0009e-4 / entropy=0.011218 / unroll=25 / gamma=0.99515 / gae_lambda=0.95418 PINNED. Add exactly ONE new PPO reward term and nothing else, for clean attribution: a forward-speed brake penalty = -k · max(0, v_forward) · 1[min_beam_range < d_gate], where the gate fires on the minimum range over the forward-facing arc of the 64 beams (the cone the body is committing into), and TTC = closest-forward-beam-range / closing-speed is the risk signal so the term is closing-speed-normalized rather than a raw distance gate — this is the whole point, because a blunt distance/global-speed penalty is the over-braking trap that regresses the low bands. d_gate set so the gate only fires near the ~0.12m absorbable stop distance plus margin; cap the implied decel to the loco controller's absorbable budget so the rescue can't tip into a fall. k is PILOTED (no literature constant) — single-seed sweep over k ∈ {0.1, 0.3, 1.0} first, then promote the best to 3 seeds per the 1+2 protocol.
>
> Expected outcome: d0.16 success should rise from B1's 72.67 toward ~80+ (the brake-avoidable fraction says the headroom is real) WITHOUT giving back the d0.01-0.08 bands, because the closing-speed-normalized cone gate is silent in open field. Composite should move meaningfully above anchor 85.83 ONLY if (a) and (b) are additive; if they trade off through the shared Pareto, d0.16 lifts but the mid-bands regress and composite stays flat-within-no[TRUNCATED at max_tokens]

(graph confidence 0.637; llm_confidence 0.7; flagged false)

## Status
- Slot covered: partial (proposal complete on category/motivation/config/expected-outcome; expected_falsification clause and tail of expected outcome cut off at max_tokens)
- Skipped this turn (with reason): no
- Reopen candidates resolved: n/a (none for this stream)
- Extra context kkanbu requested: none (the cut-off was a token-budget artifact, not a context gap)
