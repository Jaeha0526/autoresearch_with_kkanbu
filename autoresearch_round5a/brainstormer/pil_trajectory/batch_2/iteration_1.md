# Iteration 1 — Stream `pil_trajectory`, Batch 2

## Prompt to kkanbu
(verbatim — summary_so_far + immutables block + tailored pil_trajectory question)

> You are designing ONE experiment slot for stream `pil_trajectory`, batch 2 (Round 5a). I relay context; you author the proposal. I do not decide.
>
> === SUMMARY SO FAR (context) ===
>
> ## 1. This stream-batch's websearch findings
> - COMMITTED single-axis lever (you, ENOUGH turn 1 in the websearch): a **clearance-gated pure-pursuit lookahead** in the trajectory→velocity conversion. The lookahead distance shrinks / hard-floors as a function of nearest-LIDAR clearance, so pure-pursuit physically cannot re-commit to goal-bearing while an obstacle is still closing inside the <1 m window. Lives entirely in the pursuit converter. Sweep the clearance→lookahead MAPPING as the single axis.
> - Published grounding (two-sided): (a) lookahead IS the canonical single steering-reactivity knob — short=reactive/tighter, long=smooth/corner-cutting [Adaptive-Lookahead racing arXiv 2111.08873; Coulter 1992]; (b) proximity-gating of pursuit reactivity is Regulated Pure Pursuit [Macenski 2023 arXiv 2305.20026; Nav2] — BUT RPP gates *velocity*, not *lookahead*. B2 = RPP's proximity-gating principle applied to the lookahead axis (no exact precedent for LIDAR-gated lookahead *distance*).
> - Train/eval lookahead confound flagged: trajectory EVAL currently uses lookahead_index=5 while B1 training used 1. Keep the swept gate train/eval-consistent and attributable.
>
> ## 2. Project conventions (program.md §12.5, verbatim)
> - "Action space: 10 waypoints [x1,y1,...,x10,y10], trajectory_scale=5.0 (meters). The training/eval invariant is pinned at 5.0."
> - "Pure-pursuit conversion: waypoints → 3D velocity command at runtime — lookahead_index: which waypoint Pure Pursuit chases (kkanbu-tunable)."
> - "Network: TrajectoryPolicyNetwork (75D → core MLP → 20-dim waypoint output). Default training: 150k steps, horizon=10."
> - "Known issue: trajectory-mode underperforms velocity-mode at high densities; design slots with this as context."
>
> ## 3. Within-stream prior cards
> - pil_trajectory-B0 (ANCHOR): composite 63.39, single-seed (2024), non-provisional, k=0/66D BC trajectory student. Per-density 98/94/77/62/48/45 (d0.01→0.16). The number to beat.
> - pil_trajectory-B1 (COMPLETE, FALSIFIED): single-axis k=0→k=1 (66D→69D) on B0 recipe. 3-seed composite 63.54±1.50 — indistinguishable from 63.39 (CI includes anchor). Density 96.3/94.0/83.7/68.3/49.3/38.7. Shape = window-slide: mid-density GAINED (d0.04 +6.7, d0.08 +6.3) but d0.16 REGRESSED (-6.3), d0.01 dipped (-1.7). Not a lift.
>   - MECHANISM (your 3-turn analysis, confirmed): dense-tier failure = PREMATURE AVOIDANCE RELEASE under goal-pull — a SPATIAL plan-horizon deficit, NOT memorylessness. Collisions are committed, full-speed, near-straight-in, with LONG (~2 s) reaction windows. Avoidance DOES trigger (collisions deflect MORE, ~0.42-0.47 rad peak at ~1.9 m) but deflection DECAYS as the obstacle closes (<0.30 rad by ~0.7 m) while the obstacle is STILL CLOSING — the 10-waypoint plan bends early then re-commits to goal-bearing; pure-pursuit follows it straight in. Premature-release fingerprint fires in ~61-64% of collisions vs ~28-32% of successes at d0.12/0.16. Collision-dominated everywhere; timeout 0-1%; fall 0%.
>   - Your stated part-7 follow-up: attack the re-commitment directly via pure-pursuit lookahead (shorter/adaptive/clearance-gated) — "the lowest-cost, most isolating lever"; if d0.16 still doesn't recover, the deficit is upstream in the committed waypoint plan → next is collision-aware replanning. UNRESOLVED Q: is the early-bend-then-release in the EXPERT demos, or a student under-fit of the bend?
>
> ## 4. Cross-stream cards: none directly inform this slot (paradigm stream judged vs own anchor, anchor_reference=null).
>
> ## 5. Reopen candidates: none.
>
> ## 6. UNKNOWNS this proposal should resolve:
> - The gate's functional form: how should lookahead shrink with nearest-LIDAR clearance? hard floor below a threshold? continuous monotone map? which clearance statistic (nearest beam vs frontal sector)? The single swept knob = the clearance→lookahead mapping parameter.
> - Eval-only-on-frozen-student vs retrain: the pursuit lookahead lives in the trajectory→velocity wrapper at INFERENCE (lookahead_index), so gating it is plausibly an eval-time change on the FROZEN B1 (or B0) trajectory student — cheap (re-run only the six-density sweep). OR do you want it train/eval-consistent (retrain)? Decide, given the train(=1)/eval(=5) lookahead confound.
> - Which frozen student to gate: B0 (k=0/66D, the 63.39 control) or B1 (k=1/69D)?
> - Mirror trap: a too-aggressive short lookahead could oscillate at SPARSE density. State how the dense-tier lift is achieved WITHOUT a low-density regression.
> - Whether pursuit tuning can even reach the deficit (if the release is baked into the expert waypoint plan, no lookahead change recovers d0.16 → points to replanning). Set the falsifier so this is readable.
>
> === IMMUTABLES (program.md §5 — your proposal MUST respect these; do not vary any) ===
> Your proposal MUST respect these program.md §5 immutables. Do not design an experiment that varies any of them:
> 1. Perception: LIDAR only — no depth, camera, or RGB features.
> 2. Locomotion frozen — the joint-controller checkpoint is read-only; no fine-tuning, no gradients into it.
> 3. Environment fundamentals fixed — physics, the 30×30 m room, and obstacle-generation logic.
> 4. Evaluation pipeline fixed — the six-density sweep with the fixed composite weighting; only the target density varies.
> 5. Training-data scale fixed — ~10k-scale demos; no 10× scale-up.
> 6. Core MLP (512, 256, 128) immutable — auxiliary modules around it are free.
> 7. Env = Go1NavigationForestEnvV5 — not V3, not a new variant.
> 8. No curriculum — training-time obstacle density (δ=0.04), room size, obstacle params, reward weights, and goal distribution stay fixed across training steps within a run. Optimization-side schedules (LR, warmup, batch size, exploration noise / entropy coefficient) are NOT curriculum and are permitted.
>
> === QUESTION ===
> Propose one experiment in PIL-Trajectory. The committed territory is the clearance-gated pure-pursuit lookahead (above). Probe this single mechanism. Note program.md §12.5 known-issue: trajectory mode currently underperforms velocity.
> Return: category; motivation; concrete config (gating functional form, the SINGLE swept knob, which clearance statistic, sweep values, and CRITICALLY whether eval-only on the frozen pil_trajectory-B1/B0 student OR requires retraining; which frozen student; train/eval lookahead consistency; hold waypoint network + trajectory_scale=5.0 + horizon=10 fixed); expected outcome; expected_falsification (d0.16 must lift WITHOUT giving back d0.04/d0.08; window-slide falsifies). 1+2 seed staging applies. If no compelling proposal, say so and propose `skipped`.

## kkanbu response
(verbatim; truncated at max_tokens — completed in iteration_2)

> category: pursuit-conversion / clearance-gated lookahead (eval-time, frozen-student isolation)
>
> motivation: B1 told us the dense-tier failure is premature avoidance release under goal-pull — the 10-waypoint plan bends early then re-commits to goal-bearing, and pure-pursuit chases that re-commitment straight into a still-closing obstacle. The cleanest, most isolating thing I can do is sever the re-commitment at the conversion layer without touching the plan: shrink lookahead exactly when clearance is small so pursuit physically can't lock onto goal-bearing inside the danger window. This is the lowest-cost lever, and — critically — it's a control. If gating lookahead recovers d0.16, the deficit was a conversion artifact; if it doesn't, the bend-then-release is baked into the committed waypoint plan and the next move is collision-aware replanning. Either result is informative, which is exactly why I want it run before anything more expensive.
>
> concrete config: This is EVAL-ONLY on the FROZEN pil_trajectory-B0 student (k=0/66D, the 63.39 control). I gate B0, not B1, because B0 is the clean single-seed anchor and I don't want B1's k=1 confound polluting attribution — the question is purely 'can a pursuit-conversion change reach the deficit', so I isolate it against the cleanest plan. Waypoint network, trajectory_scale=5.0, horizon=10 all held fixed; only the trajectory→velocity wrapper changes.
>
> Gating: read the FRONTAL-SECTOR minimum clearance (min LIDAR range over a forward arc, not a single nearest beam — single-beam is too noisy and would chatter the lookahead). Map clearance c to an effective lookahead index via a continuous monotone floor: lookahead_index_eff = clamp( round( lo_floor + (lo_far - lo_floor) * min(1, c / c_gate) ), lo_floor, lo_far ), with lo_far = 5 (the current eval value) and lo_floor = 1. So at open clearance pursuit chases waypoint 5 (smooth); as the frontal sector closes below c_gate it shrinks monotonically to a hard floor of waypoint 1.
>
> Train/eval consistency: this is eval-only, so I do NOT introduce a new train/eval mismatch — but I MUST neutralize the existing confound. Run a fixed-lookahead control grid first: B0 at static lookahead_index ∈ {1, 3, 5} across the full six-density sweep, so the gated result is read against the BEST static lookahead, not just the incumbent index=5. The gate only earns a verdict if it beats the best static index, not merely index=5.
>
> SINGLE SWEPT KNOB: the clearance gate threshold c_gate ∈ {0.4, 0.6, 0.8, 1.0} m (the distance at which shrinking begins). lo_floor=1 and lo_far=5 held fixed across the sweep; only [TRUNCATED at max_tokens — continued in iteration_2]

## Status
- Slot covered: partial (response truncated mid-config; continued iteration_2)
- Skipped this turn (with reason): no
- Reopen candidates resolved: n/a (none in this stream)
- Extra context kkanbu requested: none
