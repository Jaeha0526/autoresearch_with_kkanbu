# Summary so far — Stream `d11`, Batch 3

## Current state relevant to this stream

`d11` is a **tuning-within-constraint** stream (program.md §12.7 / §5 negation: *no new
losses, no new paradigms, no architectural changes; core MLP `(512,256,128)` immutable;
any other hyperparameter is fair*). Per §12.7, batches after batch-1 **re-target the
current cross-stream champion**. At brainstorm time the champion (from `index.md`) is
**d07-B1 armA = 87.28 ± 0.56** (CHAMPION); d11-B2's β=0.50 run is a **TIE-CHAMPION at
87.96 ± 0.83** — CIs overlap d07, so NOT a confirmed overthrow. d11-B3 therefore
re-targets **d07-B1 armA (87.28 ± 0.56)**, a privileged-teacher → raw-LIDAR-student
**DAgger distillation** policy (teacher = `privileged_rl-B0`, queries fixed at δ=0.04).
Any claim within ±0.56 of 87.28 is within seed noise, not a real improvement.

**Dominant failure mechanism for this stream** (from d11-B2 `6_analysis` / `7_gap_and_future`):
the δ=0.16 OOD-clutter tail is a **forward-speed-channel blind spot**, not a coverage or
miscalibration problem. d11-B2's kinematic feasibility test (the load-bearing evidence)
found **100% of the 69 δ=0.16 collisions were brake-avoidable**: the loco layer has
~6–10 m/s² braking authority (~0.12 m stop distance at 1.2 m/s), yet the distilled student
commands ~1.26 m/s (~90% of max) into the 0.62 m contact radius with **zero pre-contact
braking**. The tail is a *density-invariant margin ceiling*, and this is the **6th
independent stream** (entropy, input-noise, deadband, set-invariance, generalization,
state-distribution-β) to leave δ=0.16 flat — all levers tried so far operate *downstream
of or orthogonal to* the forward-speed channel. (Source:
`experiment_cards/d11/batch_2/B2.json` parts 6 & 7.)

d11-B2 closed the **state-distribution lever** (DAgger β-mixing): inert, inverted-U peak at
β=0.50 was one lucky seed's resampling noise, δ=0.16 stayed 75/76/75. The sharp open
question it leaves: **is the δ=0.16 collision tail closeable by directly attacking the
brake-for-clearance commitment on the v_x channel** — producing a *genuine per-density
lift* rather than a window-slide or global slowdown?

## Relevant prior websearch reports

- **d11/batch_2/report.md**: committed the fixed-constant DAgger β lever; rejected DART σ
  (mechanism = coverage-broadening = the confound). Field anchors carried forward that are
  still relevant to the speed-control direction: TRANSIC (online-correction relabeling),
  Thinking Machines "On-Policy Distillation", REASAN/REBot reactive safe-navigation for
  legged robots. (`websearches/d11/batch_2/report.md`, "For the brainstormer".)

## Cross-stream prior: d10-B2 already tested the blunt speed lever (CRITICAL)

`experiment_cards/d10/batch_2/B2.json` added a single PPO reward term
`-k·closing_speed·1[min_beam_range < d_gate]` on the **pure_rl** recipe and swept k.
Result (3-seed, k=0.5): composite **84.30 ± 0.42**, and **δ=0.16 went DOWN −2.0pp** (70→68).
Mechanism (d10-B2 part 7): the blunt global penalty **converts collisions into FALLS** —
the hard deceleration exceeds what the **frozen loco controller can absorb**, causing
braking tip-overs; it rescues true-conflict layouts but ruins winnable ones (rescue/ruin
balance, failure-set overlap only 0.12). d10's own forward pointer: the fix must be
**gated on inverse-TTC / rate-of-range-closure (not raw closing-speed-at-short-range) AND
decel-bounded to the loco layer's absorbable budget.** Two caveats it flags: the penalty is
**action-dependent** (NOT Ng-1999 policy-invariant), and there's a **mirror-image
over-braking trap** (buying δ=0.16 by globally regressing low-density bands).

## Known open questions for d11-B3

1. **How does a "speed-control / brake-for-clearance" lever even apply to a BC/DAgger
   student** (the champion has *no RL reward function*)? Candidate forms: clearance-gated
   **teacher/label relabeling** (cap or modulate the supervised v_x target by short-LIDAR
   TTC before distilling) vs. a teacher that itself brakes-for-clearance. This must stay
   inside the d11 tuning negation (no *new loss*; framed as a label/data hyperparameter).
2. Is the speed-channel blind spot **inherited from the privileged teacher's own
   demonstrations** (teacher drives fast) or introduced by LIDAR-only distillation?
   (d11-B2 unanswered Q2 — separable by probing the teacher's closing-speed at clutter.)
3. Does **clearance-teaching + speed-control ADD** — are they two orthogonal components, or
   does one subsume the other?
4. Can the lever be made **decel-bounded + population-selective** (d10-B2's prescription)
   so it lifts δ=0.16 ≥+4pp WITHOUT giving back δ=0.12 and without low-band (δ0.01–0.08)
   regression (the two-sided falsifier d11-B2 part 7 demands)?
