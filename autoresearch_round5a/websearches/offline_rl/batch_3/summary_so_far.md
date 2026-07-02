# Websearch summary_so_far — Stream `offline_rl`, Batch 3

## Current state relevant to this stream

**Anchor benchmark.** Own-stream batch-0 anchor (`state/anchors/offline_rl.json`,
non-provisional, 3-seed): WEIGHTED `composite_weighted = 62.98`, 95% CI
**[60.44, 65.94]** (per ADR 0003: per-density central tendency = mean, cross-density
aggregate = weighted). Any B3 claim whose CI overlaps [60.44, 65.94] is within seed
noise — not a meaningful improvement. Beat-bar = clear the anchor CI **upper (65.94)**,
not the 62.98 point estimate; weight is concentrated on δ=0.12/0.16, so the tail
matters, not just composite.

**Most-recent result (B2, status=complete).** B2 swept the IQL reward multiplier
`c_reward ∈ {1,10,100}` on the B1-compliant `(512,256,128)` IQL core (LN on,
expectile 0.7, temp 3.0), gated behind a scale-invariant Q-statistics
checkpoint-selection filter. Winner `c_reward=100`: 3-seed composite **65.78**
(CI [63.60, 68.72]) — a **SOFT positive**: the winner mean sits 0.16pp *below* the
anchor CI-upper and its CI overlaps the anchor CI, so it is at/marginally-above
anchor, NOT a decisive beat (card `experiment_cards/offline_rl/batch_2/B2.json`
part 5).

**Two confounds / mechanism (B2 parts 6–7).**
1. **Checkpoint-STEP confound.** The scale-invariant Q-filter pinned the winner
   ~1.8× LATER in *every* seed (c100 ~267k vs c1 ~150k steps). The headline c1→c100
   composite (+3.47) and d0.16 tail (+6.3pp) gains are inseparable from +117k more
   training steps. The only step-CLEAN signal is c1→c10 (both ~150k): small, ~+1pp
   tail — **below** the +5pp bar. The big c10→c100 jump is unrecoverable from
   existing data.
2. **Mechanism = goal-COMMITMENT, not critic stabilization.** Dominant high-density
   failure is **TIMEOUT/TRAPPING** (37.7% @ δ0.16), not collision. Higher reward-scale
   kills indecision (c1: hover ~0.10 m/s, heading ~91° off goal → c100: drive
   ~0.89 m/s, ~6° off goal). Cross-seed dissociation KILLED the "critic-stabilization
   closes the tail" arrow; the proximate lever is directional commitment. The lever
   trades trapping for clutter: on fixed scenes c100 moves ~21% of trapped scenes to
   SUCCESS but ~27% to a CRASH — sign set by clutter along the committed heading
   (open corridor → success; cluttered → collision). Avoidance never improved
   (margins/clearance FLAT, yaw sign-flips ROSE). **Falls RISE** with reward-scale
   (c100 δ0.16 fall=4.7%, highest) — the extreme-Gaussian-sample / actuation-limit
   signature.

## Mechanism-analyzer's suggested B3 direction (B2 part 7)

Stay inside the critic-side / offline-RL constraint family. Sweep IQL **expectile τ**
(or AWR **temperature**) at FIXED moderate reward-scale near c10 — expectile =
commitment SELECTIVITY vs reward-scale = commitment MAGNITUDE. Hypothesis: a sharper
expectile recovers open-corridor success while the critic still down-weights cluttered
scenes — separating rescue from ruin. **Protocol correction (forced by B2):** B3 must
use a MATCHED-STEP eval (pin a common step, 200k, across all arms) instead of
auto-pin-best-step, which bakes a step-confound into the protocol. Two-sided falsifier:
δ0.16 success must rise WITHOUT cluttered-scene collision climbing AND WITHOUT falls
rising past the c100 level — else it's the same global commitment lever in a new hat.
(Cheap companion needing no new training: re-eval existing c1/c10/c100 ckpts at fixed
200k to settle whether c100's gain was reward-scale or just-more-training.)

## Relevant prior websearch (batch_2 report.md)

B2 search landed on RS-LN reward-scaling (PARS, arXiv 2507.08761) + the avg-Q+Q-variance
checkpoint filter (Kumar workflow) + IQL expectile τ as a NON-monotone tradeoff
(PIQL 2501.08907). Expectile τ was explicitly held back as a follow-up — which is
exactly the B3 lever now.

## Known open questions for B3

1. Can open-corridor commitment be bought WITHOUT the clutter-collision tax — is the
   commitment↔collision tradeoff GEOMETRY-conditioned in a way a critic-side knob
   (expectile / advantage sharpness) can separate, or is it a blunt global gain?
2. How to decouple a critic-knob's value effect from training-step count under a
   MATCHED-STEP protocol (offline RL early-stop / model-selection literature).
3. Offline-RL hesitation/indecision/trapping (timeout) at test-time OOD difficulty
   (high obstacle density) — is there a value-side / advantage-weighting fix?
4. Controlling the falls / extreme-action-sample trade-off as commitment rises
   (policy-extraction sharpness, actuation-aware conservatism).
