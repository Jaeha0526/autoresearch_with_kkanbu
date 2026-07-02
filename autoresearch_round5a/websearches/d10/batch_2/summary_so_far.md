# summary_so_far — Stream `d10`, Batch 2

> Tooling note (honesty): WebFetch is intercepted in this context-mode environment
> ("No such tool available"). All findings below and in the iteration files come
> from WebSearch result summaries + titles/URLs only; no page-body content is
> fabricated.

## Current state relevant to this stream

d10 is the **tuning-within-constraint** stream (program.md §12.7): kkanbu picks a
single-knob A/B on an assigned recipe; later batches re-target the current
champion. The benchmark for this stream's tuning is the **pure_rl paradigm
anchor** at `state/anchors/pure_rl.json`: `composite_weighted = 83.0`
(single-seed, point estimate, no CI — so any claimed improvement still needs
seeds 2+3 per the seed protocol). Per-density anchor success:
delta 0.01/0.02/0.04/0.08/0.12/0.16 = 100/100/96/87/69/73. The separately-noted
**pure_rl-B0 tuned bar is 87.5** (optuna best_params + restore; see memory
`project_r5_pure_rl_anchor_provenance`).

**d10-B1 result (3-seed COMPLETE)**: composite **84.80 +/- 1.22** — clears the
paradigm anchor 83.0 (+1.80, CI-clean) but does NOT reach the 87.5 tuned bar.
Batch-1 swept a single knob: `entropy_cost` 0.000172 -> 0.005 (30x) on the
pure_rl-restore recipe. The expected_falsification clause (FALSIFIED unless BOTH
delta0.12 AND delta0.16 rise >= ~+4pp) **triggered** (delta0.12 +11 PASS,
delta0.16 -3 FAIL).

**Dominant failure mechanism (from `experiment_cards/d10/batch_1/B1.json` parts
6-7, 3-turn kkanbu mechanism analysis):** entropy-up produced a
**coverage-window-shift, not density-invariance**. It flattened the delta0.08->0.12
competence cliff (driving the +11pp at delta0.12) by *spending* delta0.16 (-3pp);
the competence cliff relocated UP one density step. Decisively, the delta0.16
extreme tail is a **reactive-fidelity / commitment problem, NOT representation or
temporal-credit**: 100% collision-dominated, ZERO timeouts, and 70% of delta0.16
collisions are *single/low-clutter* obstacles (1-2 within 1.5m) — the policy
**charges through single obstacles at +68% closing speed** rather than being
physically cornered. The braking-gain slope d||Delta-cmd||/d(closing-distance) for
d<2.5m collapses 0.028->0.019 from delta0.12->delta0.16, and the closest 0.5-1.0m
band saturates/inverts: "brakes globally, stops modulating per-obstacle." This
converges with d07 (on-policy DAgger fixes delta0.16) and d11 (horizon-shorten
does NOT — it's myopia).

## kkanbu's committed direction for d10-B2

(card part 7, verbatim intent) Do NOT re-tune entropy (re-slides the same
window; best case a sweet-spot between 0.000172 and 0.005). Instead pursue a
**single-knob A/B that attacks closing-speed commitment directly** — a
reward/objective term penalizing high closing-velocity at short obstacle range /
shaping the braking law — holding everything else fixed. **Falsifier**: delta0.16
success rises >= ~+4pp WITHOUT giving back delta0.12 (a genuine lift, not another
window-slide). A reward-shaping term is a training-objective change (allowed
under section 5); restore-continuation from pure_rl-B0 as in B1.

## Relevant prior websearch (d10 batch_1, `websearches/d10/batch_1/report.md`)

Batch-1's search was about the entropy/exploration/trust-region levers (the lever
that was then tried and falsified). Carry-over relevant to B2: kkanbu was already
wary that OOD gains can come from "buying coverage" rather than an invariant —
exactly the window-shift that B1 confirmed. Batch-1 found NO source on the
braking-law / closing-speed-reward axis (it searched entropy, not reward
shaping), so B2's territory is essentially new search ground.

## Known open questions (B2 topic)

1. What reward-shaping forms penalize **closing velocity at short obstacle
   range** in RL navigation, and which are single-scalar (tunable as one knob)?
2. Is there evidence such a braking/closing-speed term lifts the **most-cluttered
   tail without trading off the mid-density band** (the genuine-lift vs
   window-slide distinction)?
3. How is reward shaping kept **policy-invariant** (potential-based shaping) so a
   single added term doesn't distort the optimal policy — relevant to "single-knob,
   everything else fixed"?
4. LIDAR/range-sensor-conditioned collision-avoidance reward terms (time-to-
   collision, safety-distance, braking penalties) used in legged/wheeled
   navigation, and their typical scalar weights.
