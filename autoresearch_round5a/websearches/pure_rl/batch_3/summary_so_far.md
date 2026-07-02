# summary_so_far — Stream `pure_rl`, Batch 3

## Current state relevant to this stream

**Anchor (benchmark).** `state/anchors/pure_rl.json`: `composite_weighted = 83.00`
(single-seed B0, non-provisional; per-density success 100/100/96/87/69/73 at
δ=0.01/0.02/0.04/0.08/0.12/0.16). CI is degenerate (single seed) so any claim
within seed noise of 83.0 is not a real improvement. Cross-stream **champion**
= d07-B1 armA 87.28 [86.89, 88.00].

**pure_rl-B2 result (`experiment_cards/pure_rl/batch_2/B2.json`, parts 5/6/7).**
Tested a cone-gated (C3BF) inverse-TTC braking-commitment reward, decel-capped,
sweeping one scalar k∈{0,0.15,0.3,0.6}; winner k=0.6. 3-seed composite
**85.33 [84.33, 86.44]** — clears the 83.0 anchor (resolved +2.33) but sits
DEFINITIVELY BELOW the champion (CI gap 0.45). **FALSIFIED**: the composite gain
is a competence-window SLIDE — δ0.12 **+14.3pp** (83.3 vs 69) while the *targeted*
δ0.16 **DROPPED −5.0pp** (68.0 vs 73), consistent across all 3 seeds (70/68/66).

**Dominant failure mechanism (part 6, the load-bearing finding).** The δ0.16 wall
is the **frozen-locomotion brake ceiling** — the same wall now seen in 5 streams
(d06/d10/d11/privileged_rl/pure_rl). The cone-gated term wins the mid-band by
ROUTING AROUND conflict cones (~40% fewer firings where room exists); it CANNOT
lift the δ0.16 tail because braking authority is capped upstream by the frozen
loco. **New empirical measurement** (part 6, Turn 2/3): the *sustained* decel from
B2's own rollouts is **~0.5–0.8 m/s²** (the borrowed 1.64 m/s² from d06-B2 was
OPTIMISTIC); across ~20K strong-brake commands (vx<−0.5) issued at cruise, the
frozen loco lands a **MEDIAN 0.42 m/s²** sustained (only ~13% ever exceed 1.0),
essentially NEVER the ~2.3 m/s² needed to stop within the ~0.5m gate. Policy
commands a brake (~47% of firing steps) yet world speed stays at cruise ~1.49 m/s.
Structurally-unstoppable fraction at δ0.16 ≈ **0.86** at the empirical decel.

## The B3 thesis (part 7)

Reward-shaping at fixed loco is a **DEAD CLASS** for δ0.16. The round-level pivot
= a **CONTROLLED FROZEN-LOCO STOPPING TEST**: take the frozen controller off-policy,
command a maximal sustained brake from cruise (~1.49 m/s), and MEASURE the true
decel curve + stopping distance — converting the *observational* a_max into a
*measured falsifier*. This decides whether δ0.16 is a HARD UPSTREAM FLOOR (loco
physically can't stop → the only nav-side lever is enter-slow / approach-horizon)
or a COMMAND-TRANSLATION problem at the frozen boundary. Pair with the never-run
3-seed matched **k=0.0 NULL** for clean attribution.

⚠️ ROUND-CRITICAL: sibling approach-horizon fixes now running (d06-B3 CaT
decel-termination, d11-B4 inference speed cap, privileged_rl-B3 approach-speed
prior) all assume a decel budget ~1.64 m/s². B2's empirical ~0.5–0.8 suggests
that assumption is too permissive. A controlled stopping test would CALIBRATE the
true decel budget for the whole round.

## Relevant prior websearch (batch_2 `report.md`)

Batch-2 supplied the FORM that B2 used (C3BF collision-cone gate, arXiv 2309.01898;
limited-actuation CBF gamma story, arXiv 2401.05629; inverse-TTC / Tfresh reward,
TTC-force). Those informed the *reward-shaping* class that B2 has now falsified for
δ0.16. Batch-3 pivots to MEASUREMENT (decel characterization), a different literature.

## Known open questions

- What is the *true* achievable sustained deceleration / stopping distance of a
  fixed black-box legged velocity controller from cruise? How is such a test designed?
- How is the commanded-vs-realized velocity gap characterized at a hierarchical
  high-level→low-level control boundary (command-translation / actuation limits)?
- Is stopping distance treated in the literature as a first-class navigation design
  constraint (approach-speed vs braking-distance budget)?
- Prior art on characterizing a black-box controller's decel/dynamics envelope
  (system-identification of an achievable-command set).
