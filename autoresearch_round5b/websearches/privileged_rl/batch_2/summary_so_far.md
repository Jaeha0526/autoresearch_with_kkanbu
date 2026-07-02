# Summary So Far — Stream `privileged_rl`, Batch 2

## Current state relevant to this stream

**Benchmark / bar.** Own-stream anchor (paradigm; no `anchor_reference`) is
`state/anchors/privileged_rl.json` -> `composite_weighted = 85.83`, single-seed
(2024), degenerate CI (lower=upper=85.83). This is ALSO the current cross-stream
CHAMPION (per `experiment_cards/privileged_rl/batch_1/B1.json` part 5, §12.7).
Per-density anchor: 0.01:99 | 0.02:100 | 0.04:99 | 0.08:91 | 0.12:89 | 0.16:64 --
a steep OOD cliff at delta=0.16 (2.5x weighted). The +2pp falsification bar = 87.83.

**Batch-1 result (just COMPLETED).** B1 = enriched/asymmetric privileged critic,
forced from-scratch. 3-seed composite **86.56 +/- 2.42**, CI95 [84.33, 89.17]
(per-seed: s1 86.17 | s2 89.17 | s3 84.33). Beats B0 on the mean (+0.72) but the
CI lower bound (84.33) does NOT clear 85.83 -> FAVORABLE-but-INCONCLUSIVE, champion
provisionally stays at B0. (Quoted from `B1.json` part 5.)

**Dominant mechanism (decisive, from `B1.json` parts 6-7).** The enriched critic
is a **COLLISION->TIMEOUT CAUTION DIAL**:
- At delta=0.16 (B0 collision-catastrophic, 35% collisions) B1 cuts collisions to
  ~18% -> +11.3pp success -> round's best delta=0.16 (75.3%). This collision-
  aversion is ROBUST across all 3 seeds (35->24/16/14) = the intended critic effect.
- In the mid-band (delta=0.02-0.12, where B0 collided rarely and NEVER timed out)
  the same caution buys only TIMEOUTS -> -2.3..-5.3pp. This mid-band timeout tax is
  SEED-VARIABLE (s2 ~2% vs s3 ~12% timeout @0.12) = a from-scratch caution-
  miscalibration confound, NOT instability (all seeds converge to ~245 reward;
  reward _|_ composite because the shaped reward barely penalizes timeout).

**Quantified champion path (`B1.json` part 6 turn-3 counterfactual).** Converting
mid-band timeouts back to success while KEEPING the robust delta=0.16 collision win
-> composite ~89.48 (+3.65, clears the +2pp bar by +1.65). Even HALF-recovery ->
88.02 (still clears). seed_2 already realizes 89.17 -- existence proof. A mid-band-
recovered B2 would robustly TAKE the cross-stream champion.

## Relevant prior websearch (batch_1)

`websearches/privileged_rl/batch_1/report.md` established the critic-enrichment
mechanism (Informed Asymmetric AC: any state-conditioned privileged signal keeps
the gradient unbiased; Lambrechts 2025; Pinto 2017). That question is now CLOSED --
B1 confirmed the mechanism works at delta=0.16. Batch-1 guardrails still hold:
anchor single-seed/degenerate CI; eval drift +/-1.4pp unless determinism flags set;
sub-2pp moves are not real signal. Batch-1's search did NOT cover the timeout/
hesitancy question -- that is batch-2's new territory.

## Known open questions (batch-2 territory)

1. **Reducing timeouts / indecision / hesitancy / "freezing" in RL navigation
   WITHOUT increasing collisions** -- what reward terms (progress/forward reward,
   time/step penalty, timeout penalty) move the collision<->timeout operating
   point, and how to keep the collision-aversion while removing the freeze.
2. **Tuning the caution operating point** -- the collision-vs-timeout tradeoff in
   safe/constrained RL navigation; how to dial caution so collision-aversion is
   kept but stop-fraction/timeout is reduced (entropy_cost, penalty weights).
3. **Warm-start vs from-scratch for SEED-VARIANCE reduction in PPO** -- does
   initializing from a converged policy tighten composite spread, and the risk it
   re-imports the prior policy's failure mode (here, B0's delta=0.16 collisions).

Permitted knobs (§5): collision weight, `goal_progress`, `velocity_smoothness`,
a fixed timeout/step penalty reward term (NOT curriculum), `entropy_cost`,
`action_history_len`. Train delta=0.04; core MLP (512,256,128) immutable;
asymmetric critic; eval immutable.
