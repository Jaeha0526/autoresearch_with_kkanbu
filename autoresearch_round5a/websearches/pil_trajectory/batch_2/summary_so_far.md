# summary_so_far — Stream `pil_trajectory`, Batch 2

## Current state relevant to this stream

The stream's own batch-1 anchor (`state/anchors/pil_trajectory.json`, source
`pil_trajectory-B0`) sets the benchmark at **composite_weighted = 63.39** (single-seed,
seed 2024, k=0/66D, weighted denom 9.0, the WEIGHTED composite per program.md §2; per
ADR 0003 each density's central tendency is the mean and the cross-density aggregate is
weighted, not a plain mean). The anchor CI is degenerate (single seed), so any claim
within seed noise of 63.39 is **not** a meaningful improvement.

Batch-1 (`experiment_cards/pil_trajectory/batch_1/B1.json`) ran the single-axis
action-history lever k=0→k=1. The 3-seed result was composite **63.54 ± 1.50**
(95% CI [62.17, 65.17]) — the CI **includes** the 63.39 anchor, so AT-ANCHOR, no
genuine lift. **FALSIFIED.**

**Dominant failure mechanism** (B1 card parts 6 & 7, 3-turn kkanbu-directed analysis):
the dense-tier failure is **PREMATURE AVOIDANCE RELEASE under goal-pull** — a SPATIAL
closed-loop / plan-horizon deficit, NOT memorylessness. Failure is **collision-dominated**
at every density (collision 3%->60% as delta rises 0.01->0.16; timeout pinned 0-1%;
fall 0%) — the historical trajectory signature: decisive, never stalls, collides instead.
The 10-waypoint plan executes one early evasive bend (~1.9 m out), deflection then
**DECAYS** as the obstacle closes, and pure-pursuit re-commits to goal-bearing at full
speed into the obstacle. The "premature-release fingerprint" (deflection decreasing WHILE
obstacle still closing in the 1.5->0.7 m window) fires in ~61-64% of collisions vs
~28-32% of successes. k=1 supplied TEMPORAL context but the bottleneck is SPATIAL, so it
only smoothed mid-density threading (+6.7 at d0.04, +6.3 at d0.08) while the densest tier
d0.16 **regressed -6.3**.

**kkanbu's NAMED B2 direction** (B1 part 7): attack the re-commitment directly, NOT add
memory. Lowest-cost isolating lever = the **pure-pursuit lookahead** — a shorter or
adaptive/clearance-gated lookahead so the controller physically cannot re-commit to the
committed plan while the obstacle is still closing in the <1 m window. Collision-aware
pursuit and a replanning horizon are the natural follow-ups; lookahead is the cleanest
single-axis test first. Hold the B0 recipe; vary only the lookahead/commit horizon; dense-
tier (d0.16) collision rate is the deciding metric.

## Relevant prior websearch reports

`websearches/pil_trajectory/batch_1/report.md` already surfaced the pure-pursuit lookahead
lever: Nav2 **Regulated Pure Pursuit** (velocity/proximity-regulated lookahead), ICAR-2021
**adaptive lookahead**, and Sphinx (arXiv 2412.05426) on sparse-waypoint actions trading
away per-timestep reactivity that dense clutter needs; Kim et al. 2022 (RA-L) on forward-
dynamics-model trajectory sampling for safe quadruped nav. It also flagged the R5 confound
that trajectory EVAL uses `lookahead_index=5` while training used 1 — keep train/eval
consistent and attributable.

## Known open questions (for B2)

- Does a **shorter / clearance-gated / collision-aware lookahead** recover the d0.16
  collision tier, or is the deficit upstream in the committed waypoint plan itself
  (requiring replanning, not pursuit tuning)?
- Is the early-bend-then-release present in the **expert demos** (teacher re-commits) or
  is it a **student under-fit** of the bend? (B1 part-6 unanswered question 3.)
- What is the published evidence that **proximity/curvature-regulated pure pursuit**
  reduces close-range collisions vs fixed lookahead, and what gating signal (clearance,
  obstacle range, local curvature) is most effective — relevant since the lever must stay
  within IMMUTABLES (LIDAR-only, trajectory_scale=5.0, horizon 10, core MLP fixed).
