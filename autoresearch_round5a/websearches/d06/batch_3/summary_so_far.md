# Summary so far — Stream `d06`, Batch 3

## Current state relevant to this stream

d06 is a hybrid (cross-paradigm combination / improvement) stream. There is **no
`state/anchors/d06.json`**; d06 benchmarks against the `pure_rl` anchor (composite
**83.00**) and its own within-stream baseline.

**d06-B2 result** (`experiment_cards/d06/batch_2/B2.json`, parts 5/6/7):
- B2 moved the fixed-order velocity head onto the `pure_rl` PPO restore-continuation
  recipe and added ONE swept **inverse-TTC closing-speed penalty** gated on the
  shortest LiDAR beam (`closing_speed * 1[range < d_gate]`), coefficient grid {2,5,10}.
- **Composite (coeff_2.0, 3 seeds) = 85.61 +/- 1.64** — clears the pure_rl anchor (+2.61pp)
  and the within-stream B1 fixed_vector baseline (79.20, +6.41pp, non-overlapping CIs).
- **But FALSIFIED**: the d0.16 tail did NOT lift (3-seed mean **69.67**, seeds 64/69/76;
  delta = -0.75pp vs B1's 70.42). The composite win came from the RL recipe lifting the
  **mid-density bands** (d0.08=90, d0.12=83), NOT from closing the tail — exactly the
  "window-slide" the card disclaimed as the target.

**Dominant failure mechanism (B2 part 6, three nails):**
1. **Zero braking footprint** — commanded speed flat (~1.6 m/s) across all
   distance-to-obstacle bins even at coeff_10; the policy never commands a brake.
2. **Untargeted gate** — at d0.16 the range gate fires constantly (77% of episodes,
   96% of gate-steps are ambient/lateral, only **4% actually approaching**) -> the
   effective approaching-only signal is sparse and drowned by `goal_progress`
   (reward scale 50).
3. **Quantified frozen-loco brake ceiling** — empirical loco sustained decel
   p95 = **1.64 m/s^2**. Stopping from cruise (1.6 m/s) needs **0.78m**, but the 1.1m
   range gate offers only **0.5m** clearance -> **94% structurally unstoppable AT the
   gate** (the gate is INSIDE the cruise braking distance; too late by construction).
- **Recoverable headroom is UPSTREAM**: the robot was slow (~0.64 m/s) with ~6m
  geometric warning, then ACCELERATED to full speed into the warning. Zero timeouts
  everywhere -> globally decisive policy -> failures are high-speed collisions (~21%
  coll at d0.16) + a fall floor (~10%), never stalls.

## Relevant prior websearch reports

From `websearches/d06/batch_2/report.md`:
- **"Don't Freeze, Don't Crash"** (arXiv 2603.06729, 2026) — scheme-only closing-speed
  penalty + potential shaping that extends the safe density operating range past training
  and fixes the collision-vs-freezing tradeoff. It was the recipe template for B2's
  inverse-TTC term. B2's falsification refines the lesson: a closing-speed penalty on a
  **late range gate** is structurally too late given the loco brake ceiling.
- Bearing-preserving attention head (soft-argmin / direction-aware pooling) was parked as
  the fallback; literature gives only implicit-direction attention prior art, no
  explicit-bearing extreme-OOD-tail recovery.

## Known open questions (the B3 thesis, B2 part 7)

The B3 experiment kkanbu directed: penalize the **upstream acceleration-into-warning**,
not the contact moment. Concretely:
- Gate the closing-speed penalty on an **UPSTREAM cone / bearing-rate signal**: obstacle
  in the ~4-6m approach band on a **near-constant bearing** (constant-bearing-decreasing-
  range = collision course), where braking is still feasible.
- **Cap commanded decel** to the loco's absorbable ~1.64 m/s^2 so the rescue can't tip into
  a fall.
- ONE swept selectivity scalar; B0/B1 recipe frozen.
- **Two-sided falsifier**: d0.16 >= +3pp WITHOUT d0.12 giveback, WITHOUT mid-band
  regression, WITHOUT the giveback hiding in falls.

Open: (1) Does an upstream CBDR/bearing-rate gate actually induce upstream deceleration,
or does `goal_progress` still dominate? (2) Is the brake ceiling itself liftable, or is a
slower nav cruise the only lever? (3) Unexplained d0.16 seed variance (64/69/76).

**Cross-stream context** (this frozen-loco brake-ceiling tail failure now appears in THREE
streams): d06-B2 (quantified here), d10-B3 (reward-lever-exhausted, same ceiling), d11-B3
(clearance gate barely fired / mismatched geometry); d11-B4 is concurrently testing an
inference-time clearance speed cap. d06-B3's distinction = a **training-time** reward shaped
on the upstream CBDR / constant-bearing-decreasing-range signal in the 4-6m feasible band.

## What this batch's search must find

Prior art on: (1) **CBDR / bearing-rate collision-course detection** for reactive avoidance
(marine/aviation geometry applied to robot nav); (2) reward shaping on **TTC / closing-speed
gated EARLY** (anticipatory braking) vs late range gates in RL nav; (3) **decel-budget-aware
/ actuation-limited** braking rewards for legged robots (~1.64 m/s^2 cap); (4) the
**feasibility-window argument** — why late-range proximity penalties fail where early
closing-rate penalties succeed.
