# Iteration 1 — Stream `offline_rl`, Batch 3

## Prompt to kkanbu
(verbatim — full context payload sent; reproduced below)

You are designing the SINGLE experiment slot for offline_rl-B3 (Round 5a). Context, immutables, and question below.

=== CONTEXT (summary_so_far) ===

## 1. Websearch findings (converged)
- PRIMARY direction: a single-axis AWR-temperature β sweep at FIXED reward-scale c10. β = commitment SHARPNESS is the cleaner single axis than τ (value-optimism), because batch-2 already moved commitment MAGNITUDE via reward-scale; β probes selectivity-of-commitment more directly. c10 had the lowest arm-wide bearing-error in B2; max-scale c100 is not where cleanest behavior lives.
- Field prior — SLIDE-NOT-DECOUPLE. SSAR and CCVL both hold geometry/state-conditioned conservatism is UNREACHABLE from a single global scalar; they replace the global coefficient with a learned state-adaptive term. Literature predicts a β sweep slides along the SAME open-rescue/clutter-ruin balance the reward-scale batch mapped — it will NOT cleanly decouple. IDQL: the AWR step is unimodal/mode-covering, so a scalar β cannot by construction separate open-vs-cluttered behavioral modes. (Do NOT propose a state-adaptive/learned-conditioning term — that exits single-axis scope and is a new mechanism, not a tuning batch.)
- Load-bearing instrument — two-sided falsifier. d0.16 success must RISE without cluttered-scene collision rate climbing AND without falls exceeding the prior-batch (c100) level. "The giveback hides in falls, not collisions."
- Beat-bar: composite must clear anchor CI-upper 65.94 (not the 62.98 point estimate); weight on d0.12/d0.16.

## 2. Project conventions (program.md §12.3 / §5)
- Action space: 3D body-frame velocity for every offline-RL algorithm. IQL defaults: expectile = 0.7, temperature = 3.0 (temperature IS the AWR inverse-temperature β knob). Wired trainers: IQL, CQL only. Demo dataset: data/imitation/forest/v5_clean.hdf5 (≥10k success-filtered episodes at δ=0.04); train at δ=0.04 only. (512,256,128) core-MLP non-negotiable; B1 already ported the IQL policy onto it. No curriculum; optimization-side schedules permitted.

## 3. Within-stream prior cards
- offline_rl-B0 (anchor): composite 62.98, CI [60.44, 65.94], non-provisional, 3-seed. d0.12 = 44.67, d0.16 = 35.00; tail mean ~39.84.
- offline_rl-B1 (61.46 ± 3.81): ported B0 IQL onto (512,256,128) core; WITHIN-NOISE, tail −0.34pp. IQL's binding constraint is NOT actor capacity but the corrupt critic (Q-inflation 281/248/488 vs +10 sparse reward, sign-flips) + checkpoint selection under an unstable val signal. → attack the critic single-axis, first killing the checkpoint-timing confound.
- offline_rl-B2 (SOFT-positive): scale-invariant Q-stat checkpoint filter + c_reward ∈ {1,10,100} as ONE axis. Winner c100 = 65.78 ± ~2.5; d0.16 tail rose +6.3pp via timeout→success conversion. CRITICAL: the winner is STEP-CONFOUNDED — the Q-stat filter pinned c100 ~1.8× LATER (~267k vs ~150k for c1) in every seed; the headline gain is inseparable from +117k more training steps. The step-clean c1→c10 contrast (both ~150k) is only ~+1pp tail, below the falsifier's ~+5pp bar. Mechanism: critic-stabilization is a NON-CAUSAL co-traveler; proximate cause is directional goal-commitment that trades trapping for clutter-collisions (open-corridor rescue vs cluttered-corridor ruin). Falls rise with reward-scale (c100 d0.16 fall = 4.7%, highest arm). c10 — not c100 — had the lowest arm-wide bearing-error.
- B2 part-7 protocol correction (binding on B3): B3 must run under a MATCHED-STEP eval protocol — pin a COMMON checkpoint step across all arms (200k is present in every arm's logs) instead of the auto-pin-best-step Q-filter, which bakes a silent step-confound into the protocol itself.

## 4/5. No cross-stream cards relevant; no reopen candidates.

## 6. UNKNOWN
1. Is the commitment-vs-collision tradeoff geometry-conditioned in a way a critic-side scalar (AWR β) can separate, or is β a blunt global gain that slides along the same balance?
2. Does sharpening β recover open-corridor commitment WITHOUT the clutter-collision tax AND without falls rising past the c100 level?
3. Under a MATCHED-STEP eval protocol, does any β effect on the d0.16 tail survive once training-step count is held fixed?
4. Exact β grid + fixed step + fixed reward-scale c10, and the falsifier's quantitative two-sided form (collision ceiling + fall ceiling vs c100 levels).

=== IMMUTABLES (program.md §5) — proposal MUST respect ===
1. Perception LIDAR only. 2. Locomotion frozen. 3. Environment fundamentals fixed (physics, 30×30 m room, obstacle-gen logic). 4. Evaluation pipeline fixed — six-density sweep, fixed composite weighting; only target density varies. 5. Training-data scale fixed (~10k demos; no 10× scale-up). 6. Core MLP (512,256,128) immutable; aux modules free. 7. Env = Go1NavigationForestEnvV5. 8. No curriculum — training density δ=0.04, room, obstacle params, reward weights, goal distribution fixed across training steps; optimization schedules (LR, warmup, batch, entropy) are NOT curriculum and are permitted.

=== QUESTION ===
Propose ONE experiment in offline RL for offline_rl-B3. Hit a specific mechanism. Reuse the existing 10k-scale v5_clean demos; do not regenerate. Return: category; motivation; concrete config (algorithm, exact knob + grid, what is held fixed vs B1/B2, the matched-step eval protocol, dataset, what differs from existing work); expected outcome (which metric should move, by how much vs anchor offline_rl-B0 composite 62.98 / CI-upper 65.94 / d0.16 = 35.00, and why); expected_falsification (one sentence, two-sided falls-vs-collisions instrument explicit). The 1+2 seed staging protocol applies. anchor_reference for this paradigm stream is null.

## kkanbu response (verbatim; expected_falsification truncated at the default 1024-token limit — completed in iteration_2)

> category: critic-side commitment-sharpness sweep (AWR-β, matched-step, step-confound-clean).
>
> motivation: B2's real lesson is that its headline gain was non-causally co-traveling with +117k steps — the step-clean c1→c10 contrast was only ~+1pp tail, below the ~+5pp bar. So before I believe anything about commitment, I have to kill the checkpoint-timing confound at the protocol level. That's the whole reason I'm doing this: I want to know WHY the tail moves, not just that some arm scored higher. β is the right single axis here because B2 already moved commitment magnitude via reward-scale; β probes selectivity-of-commitment instead, holding c10 fixed (lowest arm-wide bearing-error, which is where the cleanest behavior lived). And I'm honest that the field prior says this slides rather than decouples — but that's exactly the kind of informatively-wrong result I want. If β turns out to be a blunt global gain that just walks the same open-rescue/clutter-ruin balance, that's a clean, publishable negative that tells me a scalar can't reach geometry-conditioned conservatism — which is a real answer to UNKNOWN #1.
>
> concrete config: IQL, fixed expectile 0.7, fixed reward-scale c10, (512,256,128) core (B1 port), v5_clean.hdf5 at δ=0.04 — reuse, no regeneration. Single swept axis: AWR inverse-temperature β (IQL temperature) ∈ {1.0, 3.0 (default), 6.0, 10.0} — sharper commitment as β rises. Everything else frozen at the B1/B2 recipe. Critically: MATCHED-STEP eval — pin the COMMON 200k checkpoint present in every arm's logs, NOT the auto-pin-best-step Q-stat filter, so the silent step-confound that poisoned B2's protocol cannot recur. This is what differs from B2: B2 varied magnitude under a step-confounded best-step pin; B3 varies selectivity under a step-clean common pin.
>
> expected outcome: weighted composite and the d0.12/d0.16 tail are what should move. My honest expectation, given the slide-not-decouple prior and IDQL's unimodal AWR argument, is that some β will lift d0.16 a few points by sharpening open-corridor commitment, but it will pay for it in cluttered-scene collisions and/or falls as it slides along the same balance — net composite landing near or just below the anchor CI-upper 65.94, with the step-confound removed. If β genuinely decoupled, I'd want d0.16 up ≥+5pp over the 35.00 baseline with collision and fall ceilings held. I'd be mildly surprised if it cleanly clears 65.94 step-clean; I'd be unsurprised by an informative flat.
>
> expected_falsification: The hypothesis that AWR-β sharpening recovers geometry-selective open-corridor commitment in stream offline_rl is FALSI[TRUNCATED — see iteration_2]

(graph confidence 0.648; llm_confidence 0.70; flagged false; session 8a90d9d5-6eec-4f2e-8d97-2fe37b65ac62)

## Status
- Slot covered: partial (proposal complete except the expected_falsification clause was cut off by the token limit)
- Skipped this turn (with reason): no
- Reopen candidates resolved: n/a (none in this stream)
- Extra context kkanbu requested: none
