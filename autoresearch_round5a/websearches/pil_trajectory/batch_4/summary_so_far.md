# summary_so_far — Stream `pil_trajectory`, Batch 4

## Current state relevant to this stream

**Anchor (benchmark).** `state/anchors/pil_trajectory.json` gives `composite_weighted = 63.39`
(single-seed anchor, so CI is degenerate / point-valued; per-density success 98/94/77/62/48/45
for δ=0.01…0.16, weighted per program.md §2). Any claim inside the anchor's (degenerate) band is
not meaningfully separable; for the live comparison the stream now uses the matched static-lo3
frozen-B0 control (74.39 composite) as the attributability baseline, because ~+11pp of the gap from
anchor→present is the free eval-time lookahead=3 win shared by every arm.

**Most-recent card (`experiment_cards/pil_trajectory/batch_3/B3.json`, status=complete).**
pil_traj-B3 added ONE axis to the frozen-B0 trajectory-PIL (waypoints → pure-pursuit) policy: a
gated, bounded signed lateral-offset "nudge" head reading the 64-beam ring + the core-MLP's 20-dim
committed plan, applied to the near-field waypoints, gated to fire only on a sensed danger-window
conflict. **POSITIVE, falsifier NOT triggered**: 3-seed composite **78.48 ± 0.92**, **+4.09pp over the
matched static-lo3 baseline (74.39)**, gain monotone in density (+0.0 → +8.3pp across δ=0.01→0.16),
0% fall everywhere, near-zero timeout. Load-bearing falsifier (sensed-but-committed collision count,
dense tier) DROPPED across all 3 seeds (d0.12 −22%, d0.16 −11%) with co-moving success climb and
**0 coverage-blind collisions** — the immutable 64-beam ring always saw the obstacle.

**Dominant residual mechanism (B3 parts 6–7).** The +4.09pp **SATURATES via HEAD-SATURATION, not a
physics wall**. Offline gate reconstruction: the gate fired on **100%** of same-obstacle residuals
(18/18 d0.12, 27/27 d0.16) YET the head emitted **~0 δ** there (residual clearance delta ≈0.000m vs
the flip-set's +0.24–0.50m, flip-frac=1.00, seed-robust). The gate's coverage is fine; the **HEAD
UNDER-FIRES**, most plausibly because the corrective-δ supervision is **ZERO-DOMINATED** (open-space
majority has δ≈0, drowning the rare conflict labels and biasing the head toward 0). Secondary residual:
**single-δ MYOPIA** (10%→25% of residuals displace conflict into a neighbor; scales with density).
CRUCIAL cross-stream distinction: this is a DIFFERENT class from d06-B2/d10-B3/d11-B3's frozen-loco
brake/closing-speed ceiling — here ROOM EXISTED (67% passable corridor) and the gate fired; it is a
fixable head OUTPUT-COVERAGE limit, not a velocity-paradigm stoppability wall.

## B4 thesis (from B3 part 7)

Attack the head's zero-bias with everything else frozen — change ONE axis: the **corrective-δ
supervision on the gated-conflict subset** (reweight / rebalance so conflict cases aren't drowned by
the zero-dominated open-space majority). Two-sided falsifier: falsified unless residual clearance delta
on gated-but-zero conflicts rises above ~0 AND d0.16 success lifts further WITHOUT giving back the
d0.12 / low-density gains. Fallback hypothesis if supervision-rebalance saturates: the single-δ myopia
(move to multi-step / multi-waypoint corrective output).

## Relevant prior websearch (batch_3 report.md)

Batch-3 grounded the nudge module itself: FDM+ITS quadruped collision-aware selection (Kim 2022,
arXiv 2204.08647), BC-as-lateral-offset-on-a-committed-plan (arXiv 2409.05289), CAPE/SAFER candidate
re-selection. None addressed the supervision-imbalance question that B4 now needs. The
sensing-coverage arm was folded into the (now-resolved) falsifier — confirmed NOT coverage-limited.

## Known open questions for B4

1. How to rebalance a **zero-dominated regression target** in BC/IL so rare non-zero corrective
   labels (the gated-conflict subset) aren't drowned — reweighting, focal-style loss for regression,
   importance sampling on rare-but-critical samples, hard-example mining.
2. Prior art on **corrective-label / DAgger-style supervision concentrated on conflict / near-collision
   states** for navigation.
3. The general failure where a **policy head under-fires a corrective output** because the training
   distribution is dominated by no-correction-needed states.
4. (secondary) **multi-waypoint / multi-step corrective outputs vs single-δ** for obstacle avoidance
   (the myopia fallback).
