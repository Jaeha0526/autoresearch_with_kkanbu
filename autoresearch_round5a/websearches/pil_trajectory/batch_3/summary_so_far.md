# summary_so_far — Stream `pil_trajectory`, Batch 3

## Current state relevant to this stream

**Anchor** (`state/anchors/pil_trajectory.json`): `composite_weighted = 63.39`, single-seed
(seed 2024), non-provisional, k=0/66D frozen B0 student (waypoint MLP, `trajectory_scale=5.0`,
`horizon=10`). Per-density success: d0.01=98, d0.02=94, d0.04=77, d0.08=62, d0.12=48, d0.16=45.
The CI is degenerate (single seed); B1's 3-seed CI was [62.17, 65.17]. Any composite inside that
band is within seed noise and not a meaningful improvement. **The dense tail (d0.12/d0.16) is
collision-dominated** — d0.16 = 45% succ / ~55% collision / ~1% timeout. Trajectory's near-zero
timeout signature (decisive, never stalls) is a structural strength to preserve.

**Dominant failure mechanism** (from B1 part-6/-7 and B2 part-6/-7):
- **B1** (action-history axis, FALSIFIED, composite 63.54 ≈ anchor): memorylessness is OFF the
  table. The dense-tier deficit is **premature avoidance release under goal-pull** — the committed
  10-waypoint plan bends early then re-commits to goal-bearing, and pure-pursuit chases that
  re-commitment into a still-closing obstacle. A spatial closed-loop / plan-horizon deficit, not memory.
- **B2** (clearance-gated pure-pursuit lookahead, EVAL-ONLY on frozen B0, FALSIFIED): the gate FIRES
  as designed (up to ~59% of dense-tier frames at loose `c_gate`) but is **OUTCOME-NEUTRAL** — converts
  no collision to a success. Two measured reasons: (1) **cosmetic lever** — shrinking lookahead 5→1
  reproduces a near-identical command (|Δθ|<5° on 97.5% of fires) because the committed plan's near-field
  waypoints are near-collinear; the conversion-layer knob cannot move the action. (2) **mis-reach** — when
  the gate fires before a collision it fires EARLY with ample budget (clearance 1.2m, TTC 1.6s), and for
  **2/3 of collisions the frontal cone never engages at all**. The binding constraint is the **committed
  waypoint plan itself**, which a lookahead-index gate cannot override.

## Two B2 part-7 levers carried into batch 3
1. **A TRAINED model centered on lo3.** B2's biggest positive side-finding: static `lookahead_index=3`
   eval scores **74.39** (+11pp over the anchor's lookahead-5 recipe, monotone tail advantage
   d0.16 52 vs 43 vs 31). But this is an EVAL-TIME hyperparameter on a frozen ckpt trained at lookahead-1
   — never trained with lo3 in the pure-pursuit loop. Worth a TRAINED student centered on lo3.
2. **A gate centered on lo3** (`lo_far=3`, floor below): B2's gate used `[1,5]` floor/ceiling and
   collapsed onto lo5's WEAK tail; a gate centered on lo3 was never tested.
3. **The real science (B2 part-7):** the 2/3-never-engaged split → is the dense-tier failure a
   **planner-commitment** problem or a **sensing-coverage** problem? Replan with collision-awareness at
   FIXED sensing arc disentangles: lift ⇒ commitment; no lift ⇒ planner is blind, widen sensing arc.

## Relevant prior websearch (batch_2)
`websearches/pil_trajectory/batch_2/report.md`: kkanbu returned ENOUGH turn 1 and committed the
clearance-gated lookahead lever. Grounding found: lookahead is the canonical single steering-reactivity
knob (Coulter 1992; Adaptive-Lookahead racing arXiv 2111.08873); proximity-gating of pursuit reactivity
is published as **Regulated Pure Pursuit** (Macenski 2023 / Nav2) — but RPP gates *velocity*, not
*lookahead*. No paper studies a clearance/LIDAR-gated *lookahead distance*. These are now SPENT for the
gating direction; batch 3 should NOT re-tread adaptive/gated-lookahead.

## Known open questions for batch 3
- Does training a waypoint-BC student WITH the pure-pursuit lookahead in the loop (train/eval consistent
  at lo3) recover the +11pp, or is the frozen-ckpt lo3 win an eval-only artifact that washes out when retrained?
- Is the dense-tail collision deficit a commitment-horizon (planner) problem or a sensing-coverage problem?
- How do trajectory/waypoint imitation policies select WHICH waypoint to commit to / how many waypoints
  (horizon) when near clutter — is there published work on collision-aware waypoint selection or
  horizon adaptation for learned waypoint policies?
