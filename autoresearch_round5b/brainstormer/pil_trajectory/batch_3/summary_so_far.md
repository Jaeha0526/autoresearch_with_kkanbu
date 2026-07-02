# Summary So Far — Brainstormer, Stream `pil_trajectory`, Batch 3

## 1. This stream-batch's websearch findings
(autoresearch_round5b/websearches/pil_trajectory/batch_3/report.md)
- Diagnosis settled & convergent (B2 + d07-B1/B2): the binding ceiling is the expert's non-evasive demo repertoire, not architecture. B3 = EXPERT/DATA-GENERATION track; the B2 stack is reusable as-is, single new variable = the EXPERT, control = B2 tracker on old vy-zero demos.
- Cheapest reuse is verified: d07-B3's pure-JAX APF strafe+brake layer (worktrees/d07/B3-E1/.../collect_demos/apf_reactive_layer.py) drops into the collect_demos_vmap.py scan -> robot physically strafes/brakes -> convert_to_trajectory_dataset_from_positions.py --horizon 10 reads ACTUAL future positions -> emits lateral-offset/decelerated waypoints for free (no new conversion code).
- BC-learnability of lateral-offset evasive waypoints is de-risked: Liu et al. 2024 (arXiv 2409.05289) — a BC waypoint policy provably learns lateral offsets from a path-tracker expert; AWE minimal-waypoint extraction optional.
- Decision fork on HOW to express evasion: curvature/yaw (lowest risk, diminishing returns); brake/vx (safest NEW primitive, unambiguously trackable); strafe/vy (highest upside, loco-vy feasibility RESOLVED by d07-B3). Hybrid strafe+brake viable.

## 2. Project conventions for this stream (program.md §12.5, verbatim)
- "Action space: 10 waypoints [x1, y1, ..., x10, y10], trajectory_scale = 5.0 (meters)... The training/eval invariant is pinned at 5.0."
- "Pure-pursuit conversion: waypoints -> 3D velocity command at runtime — lookahead_index: which waypoint Pure Pursuit chases (tunable)"
- "Demo dataset: data/imitation/forest/v5_clean_trajectory.hdf5 (converted from v5_clean.hdf5 via convert_to_trajectory_dataset_from_positions.py --horizon 10)"
- "Default training hyperparameters: 150k steps, horizon = 10"
- "Known issue (carried into R5): trajectory-mode currently underperforms velocity-mode (~0% success rate at high densities)... pil_trajectory slots should be designed with this finding as the context, not a presumed property."
- §5 data clause: "Data — regenerate for new observation or expert variants when an experiment explicitly requires it. Do not regenerate gratuitously."

## 3. Within-stream prior cards (R5)
- B0 (anchor, state/anchors/pil_trajectory.json): composite 63.39 (single-seed 2024, non-provisional). Per-density success: δ0.01=98, 0.02=94, 0.04=77, 0.08=62, 0.12=48, 0.16=45. Checkpoint = frozen B0 waypoint head used by B1/B2.
- B1 (CVAE multimodal head): ROBUSTLY FALSIFIED, 3-seed 53.54 (-9.85). Head worked; pure-pursuit tracker discards evasive waypoints (trajectory_to_velocity_wrapper.py:223 hard-wires safe_vy=0). Redirect: "target the TRACKER, not the head."
- B2 (frozen B0 head + learned holonomic [256,128] tracker -> [vx,vy,vyaw]): single-seed 66.17 (+2.78, BELOW +3pp bar). Graceful tail decay, timeout-dominated. Decisive finding: expert vy BIT-EXACT zero across all 8.65M frames; vx clutter-invariant (no brake); only vyaw clutter-responsive. Tracker CAPABLE (corr ΔSuccess<->vyaw=+0.853) but STARVED — "recovered iff demonstrated." Eval mean|vy|=0.0002 (FAILS >0.1). Emergent diffuse brake caused -2pp head-density over-caution. Part-7: route B3 to EXPERT/DATA-GENERATION track (APF strafe+brake, reuse B2 stack, single variable = expert).
- No reopen candidates flagged (B0/B1/B2 all reopen_candidate=false).

## 4. Cross-stream R5 cards relevant to this stream
- d07-B3 (experiment_cards/d07/batch_3/B3.json, build complete, result pending): built pure-JAX APF strafe+brake layer at collect_demos seam. Loco-vy feasibility gate verdict (handoff): STRAFE FEASIBLE -> full APF strafe+brake; frozen Go1JoystickFlatTerrain tracks commanded vy at ratio ~0.95–0.98, correct sign, no vx coupling, realized up to >=0.6 m/s; recommended vy_cap=0.5 cmd (~0.4 m/s realized). Brake-only fallback wired. Resolves B2's loco-vy risk; drop-in expert for B3.
- d07-B1/B2: same convergent diagnosis (A*/pure-pursuit expert yaw-only).

## 5. Reopen candidates in this stream
None. The B2 part-7 secondary probe (forward-commitment/speed-calibration term to recover -2pp over-caution) is subsumed by this slot's calibrated near-obstacle-only APF brake (engages only below influence_radius=1.5 m, brake_min=0.3 floor) — the opposite of B2's harmful diffuse slowdown.

## 6. What is UNKNOWN
1. Can the proven-capable holonomic tracker convert lateral/braking freedom into OOD-tail success once demos ACTUALLY contain vy strafe + vx brake? B2 couldn't answer.
2. Trajectory-space covariate shift: will the retrained head + tracker imitate evasion, or fail even when demonstrated? (Falsifier b.)
3. Loco-vy at trajectory-execution granularity: survives the waypoint->pure-pursuit->tracker round-trip? (Falsifier a — brake-only fallback.)
4. Calibration: does a near-obstacle-only brake lift the tail WITHOUT re-incurring head-density timeouts?
