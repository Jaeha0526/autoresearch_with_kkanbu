# Brainstormer Report — Stream `d06`, Batch 3

**Stream**: d06 (hybrid — cross-paradigm combination / improvement)
**Batch**: 3
**Total iterations**: 2 (turn 1 = core proposal, truncated at default token cap; turn 2 = completion of remaining fields)
**Slot filled**: yes
**Reopen candidates resolved**: n/a (none in this stream)
**kkanbu unreachable events**: 0 (profile `scientist` verified active before first call; learn=False every call; one session 6eadc441-44aa-41cb-9917-4d4e8a07a05d reused)

## Slot
- **Category**: upstream-CBDR conflict gate + decel-budget termination (training-time shaping on the pure_rl PPO restore recipe). [verbatim]
- **Motivation** (verbatim): "B2's three nails told me the crash isn't the thing to fix — the full-speed APPROACH is. The penalty never fired anywhere useful because (1) the policy commands no brake at δ0.16, (2) the 1.1m gate was untargeted noise (96% ambient), and (3) the loco controller is structurally unstoppable inside that gate — the robot enters at 1.61 m/s with 0.5m of room and needs 0.78m. The one mechanism-honest finding is that upstream, ~6m out, the robot was at 0.64 m/s and would have been trivially recoverable had it not accelerated. So the lever is to shape the ACCELERATION DECISION in the 4-6m approach band when there's a genuine conflict, not the brake at point-blank."
- **Concrete config** (verbatim from kkanbu):
  - **(a) CBDR gate**: "from the 64-beam LiDAR, the env computes per-beam range deltas across consecutive frames (Δrange_b = range_b[t] - range_b[t-1], a closing rate when negative). The conflict signal fires for a beam b iff: range_b ∈ [4,6] m (the feasible approach band, outside the cruise braking distance); closing (Δrange_b < 0, decreasing range); AND near-constant bearing — the beam index of the minimum-range / fastest-closing return drifts by ≤ ~1 beam-bin over a 3-frame window (constant bearing decreasing range). Frontolaterally biased: restrict to the forward cone. The penalty term is k · closing_rate · 1[CBDR conflict in band], penalizing carrying/building closing speed toward a constant-bearing conflict while there's still room to act."
  - **(b) The ONE swept selectivity scalar**: "k ∈ {pilot small→large, e.g. 0.5, 2, 8}, gate FORM (band, bearing-drift tolerance, cone) held FIXED, everything else at the B0/B1 restore recipe, restore-continuation from the pure_rl checkpoint." (Single-axis: the penalty coefficient k; the CBDR gate geometry — [4,6]m band, ≤1-bin bearing-drift, forward cone — and the decel-cap budget are all held fixed.)
  - **(c) Decel-cap mechanism — CHOSEN: CaT-style stochastic termination** (verbatim): "CaT-style stochastic termination on remaining decel capacity — terminate with probability rising as commanded decel approaches the empirical 1.64 m/s² loco ceiling. Rationale: B2 proved a soft penalty gets trivially dominated by goal_progress (scale 50) and the giveback hides in falls; a termination structurally bounds the rescue inside the absorbable budget without adding another soft term that the optimizer can wash out, and it directly answers the 'rescue tips into a fall' failure mode that the soft route can't."
- **Expected outcome** (verbatim): "δ0.16 success is the metric that moves. Against the pure_rl anchor δ0.16=73.0 and B2's collision/fall-balanced tail of 69.67, I expect δ0.16 to rise to roughly 76–78 (>=+3pp over the 73.0 anchor, and clearly recovering B2's ~4pp giveback). The mechanism: the CBDR/decel-cap termination removes exactly the positive-vx, charge-through-at-minimum-clearance collisions that B1 identified (collisions carrying +0.094 mean vx) WITHOUT converting them into braking-tip-over falls — because the termination is keyed to the absorbable decel budget rather than a blunt magnitude penalty... The mid-band δ0.08–0.12 should hold flat because the cone-gate / decel-cap structurally yields zero intervention when the margin holds, so the low-clutter winnable layouts aren't ruined."
- **Expected falsification** (verbatim): "The density-invariance hypothesis about stream d06 is FALSIFIED if δ0.16 success does not rise by at least +3pp over the pure_rl 73.0 anchor while holding δ0.12 flat (no giveback), holding the δ0.01–0.08 mid/low bands non-regressed, AND holding the δ0.16 fall-rate non-increased — i.e., any +3pp at δ0.16 that is bought back through a δ0.12 drop, a mid-band regression, or a rise in falls counts as falsified, since this program taught me the giveback hides in falls, not collisions."
- **Immutables self-check**: PASS — all 8 §5 immutables respected, with positive evidence:
  1. LIDAR only — CBDR signal derived only from the 64-beam LiDAR range deltas; policy obs stays 75D (2 base + 64 LiDAR + 9 action-history), no depth/camera — OK.
  2. Loco frozen — termination is a scalar episode-end flag in env.step; no loss/gradient flows into the joint-controller checkpoint (kkanbu confirmed) — OK.
  3. Env fundamentals — termination reads the agent's commanded decel + the env's own beam state; obstacle-generation logic, physics, and the 30×30 room are untouched, the generated world is identical (kkanbu confirmed) — OK.
  4. Eval pipeline — the term + termination are TRAIN-ONLY; the six-density sweep + composite weighting are untouched — OK.
  5. Training-data scale — uses the pure_rl PPO restore recipe (online RL, not the demo set); no demo data added and no 10× scale-up — OK.
  6. Core MLP (512,256,128) — unchanged; the change is a reward term + a termination condition, NOT an architectural change; the fixed-order head still feeds the immutable core — OK.
  7. Env = Go1NavigationForestEnvV5 — unchanged — OK.
  8. No curriculum — δ=0.04 stays pinned for every step of every run; the termination probability is keyed to the agent's own commanded decel (an action-dependent signal), NOT a training-step schedule; the swept k is a per-arm constant, not ramped within a run; reward weights / goal distribution fixed (kkanbu confirmed this is the load-bearing one and it holds) — OK.
  - **decel-cap mechanism §5 disposition**: kkanbu's call (verbatim) — "CaT-style termination is LEGAL for d06. d06 is paradigm-discovery, not tuning — combining/transferring a paradigm mechanism is exactly its remit." Fallback if a reviewer rejects the termination framing (verbatim): "the C3BF-gated soft inverse-TTC penalty capped at the absorbable budget — the d10-B2-corrected form." No immutable was flagged; no revision was required.
- **Anchor reference**: `[pure_rl]` (verbatim — "anchor_reference: [pure_rl]. Threshold = pure_rl's mean (δ0.16=73.0 in-band; composite anchor 83.0)."). Conforms to the d06 convention (program.md §5 line 244): a list of 1–2 non-provisional, non-abandoned paradigm stream names; pure_rl anchor is non-provisional, threshold = 83.00. Matches d06-B2's `[pure_rl]`.
- **Source iteration**: [iteration_1.md](iteration_1.md) (category, motivation, concrete config incl. CaT choice) + [iteration_2.md](iteration_2.md) (§5 check completion, LiDAR feasibility, expected outcome, expected_falsification, anchor_reference).

## Reopen candidates (this stream, prior batches)
| Candidate | Verdict (retry / drop) | Eased conditions if retry | Source iteration |
|---|---|---|---|
| (none) | n/a | n/a | n/a |

d06-B2 has `reopen_candidate: false`; B2 part-7 explicitly closes the contact-moment brake ("I won't keep returning to it"). No reopen candidates existed to resolve.

## Skipped slot (if applicable)
Not applicable — slot filled.

## Summary table
| Slot | Category | Proposal one-liner | Status |
|---|---|---|---|
| 1 | upstream-CBDR conflict gate + decel-budget termination | On the pure_rl PPO restore recipe, add a TRAIN-ONLY CBDR conflict penalty (k·closing_rate gated on bearing-constancy + decreasing range in the 4-6m feasible band, computed from the env's internal LiDAR beam-history) + a CaT-style stochastic termination on remaining decel capacity (1.64 m/s² loco ceiling); sweep the single scalar k, gate FORM + decel budget fixed; anchor_reference=[pure_rl]. | filled |
