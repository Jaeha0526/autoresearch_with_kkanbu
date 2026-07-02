# summary_so_far — Stream `pure_rl`, Batch 2

## Current state relevant to this stream

**Benchmark (own-stream anchor, `state/anchors/pure_rl.json`)**: weighted composite
`83.0` (single-seed, seed 2024, non-provisional; per ADR 0003 each density's central
tendency is the mean, cross-density aggregate is the §2 WEIGHTED composite, never a plain
mean). The anchor is single-seed so its JSON CI is degenerate (`[83.0, 83.0]`); the
realistic noise band is read from the most-recent 3-seed card below. Per-density anchor
success: d0.01=100, d0.02=100, d0.04=96, d0.08=87, d0.12=69, d0.16=73 (weights
1.0/1.0/1.0/1.5/2.0/2.5). **The entire scoring gap is OOD (d>=0.08).**

**Most-recent card — `pure_rl-B1` (COMPLETE, FALSIFIED)** (`experiment_cards/pure_rl/batch_1/B1.json`).
Single-axis A/B raising `entropy_cost` 0.000172->0.001. 3-seed composite `83.44 +/- 1.47`
(CI [81.83, 84.78]) — statistically INDISTINGUISHABLE from the 83.0 anchor (anchor inside
CI). Falsification clause (OOD sub-composite >=+2 vs 83.0) TRIGGERED.

**Dominant failure mechanism (from B1 parts 5-7, CI-confirmed at 3 seeds)**:
- The intervention produced an *asymmetric coverage-window-SHIFT*, not a lift: d0.12 rose
  +10pp (CI excludes anchor) but the heavier-weighted d0.16 gave back -6pp (collisions up
  to ~30%), netting flat composite.
- High-density failure is **collision-dominated charge-through**: d0.16 = ~30% collision,
  **0% timeout** at every density (decisive policy, never stalls — it plows in).
- Mechanism (B1 part 6, event-level): the trained **deterministic-mean braking law is
  non-monotone** — brakes hardest at mid-range (1.5-2 m, vx ~ -0.5 to -0.6) then **RELEASES
  the brake at point-blank (<1 m)**, carrying *positive* forward vx (+0.094, n=92) into
  contact at d0.16. Noise-leak hypothesis REFUTED (vx-std flat, lag-1 autocorr ~0.999
  everywhere) -> the lever is a single short-range *braking-commitment* operating point that
  is **geometry-gated** (gap size, not density per se): the same carried-speed regime
  threads d0.12's wider gaps but charges through d0.16's tight ones.

**B1's own part-7 proposed next experiment (the slot this batch supports)**: a single-coefficient
soft **inverse-TTC reward penalty** (closing-speed penalty *gated on short LiDAR range*),
swept as one scalar, everything else held at the B0/B1 recipe, restore-continuation from the
same checkpoint. **Two-sided falsifier**: d0.16 must rise >=~+4pp WITHOUT giving back d0.12,
AND no regression at d0.01-0.08 (so the tail isn't bought by global over-braking).

**Round-thesis caveat (orchestrator, context not mandate)**: a BLUNT closing-speed penalty
already FAILED elsewhere (d10-B2: collisions converted to *falls*). So the inverse-TTC lever
must be TTC/clearance-GATED, **cap deceleration to the frozen loco controller's absorbable
budget**, and carry a **fall-rate guard**. Champion across all streams = d07-B1 armA (87.28).

## Relevant prior websearch (batch_1, `websearches/pure_rl/batch_1/report.md`)

Batch-1 steered toward the *invariance family* (obstacle-placement randomization at fixed d,
LIDAR obs normalization) as primary and *raise-entropy* as secondary. Entropy was tried as
B1 and falsified. The invariance-family primary remains UNused. Reward-side note carried
forward: stochastic > deterministic reward shaping for unseen-density transfer
(Nature s41598-025-27702-6). The batch-1 report's core takeaway still binding: the win must
come from a mechanistically isolable lever, and any gain must be argued specifically for the
d in {0.08,0.12,0.16} survivors.

## Known open questions (this batch's topic)

1. Can the short-range braking commitment be made **monotone in closing-speed-at-range**
   (brake harder as clearance shrinks) WITHOUT giving back the d0.12 gain — a genuine lift,
   not another window-slide?
2. What reward functional form expresses "penalize closing speed only when TTC/clearance is
   short" cleanly as a **single scalar coefficient** (inverse-TTC vs clearance-gated speed
   vs barrier/CBF-style penalty)?
3. How to bound the induced deceleration to the **frozen locomotion controller's absorbable
   budget** so the penalty converts charge-through collisions to successes rather than to
   falls (the d10-B2 failure mode)?
4. Is there field precedent that closing-speed / TTC penalties in sparse-reward RL navigation
   avoid the degenerate global-slowdown (timeout) solution the two-sided falsifier guards against?
