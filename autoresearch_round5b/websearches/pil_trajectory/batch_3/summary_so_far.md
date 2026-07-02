# Summary So Far — Websearcher, Stream `pil_trajectory`, Batch 3

> Persisted by the orchestrator from the websearcher's inline return (bg-agent Write to websearches/ was permission-blocked). 2 iterations, ENOUGH at iter 2.

- **Anchor** 63.39 (single-seed). **B1** (CVAE on waypoint head) FALSIFIED (53.54). **B2** (learned holonomic tracker, free vy/vyaw) = 66.17 (+2.78, below the +3pp bar), recovers B1's regression +12.6pp.
- **DECISIVE root-cause (B2 terminal mechanism)**: the expert demos have vy BIT-EXACT zero across all 8.65M frames + clutter-invariant vx (no brake); only yaw is clutter-responsive and the tracker already recovers it (corr(ΔSuccess, yaw)=0.853). The architecture/loss lever is EXHAUSTED; the binding ceiling is the non-evasive A*/pure-pursuit demo repertoire. CONVERGES with d07-B1/B2.
- **B3 mandate**: EXPERT/DATA-GENERATION track — regenerate trajectory demos containing lateral/evasive structure.
- **Verified pipeline fact**: `convert_to_trajectory_dataset_from_positions.py` extracts waypoints from the robot's ACTUAL future POSITIONS, so any collection-time evasion physically embeds into the position trajectory → converts to lateral-offset waypoints for free.
- **Sibling reuse**: d07-B3 already built a pure-JAX APF strafe+brake reactive layer at the `collect_demos_vmap.py` seam (`worktrees/d07/B3-E1/.../apf_reactive_layer.py`).
- §5 permits expert-variant data regeneration. Immutables: frozen loco, env physics/obstacle-gen, (512,256,128) core, six-density eval, δ=0.04 (no curriculum), ~10k scale, trajectory_scale=5.0.

## Decision fork for the brainstormer (HOW to express evasion)
- **Curvature/yaw** (raise A* obstacle-inflation/safety margin, or Voronoi/clearance-routed global → margin-routed curved waypoints): lowest tracking risk (yaw is the channel B2 already recovers, where the gain lives). Caveat: amplifies the already-working axis → diminishing returns; demos already used a 0.5m-margin A*.
- **Brake/vx** (proximity-modulated slowdown, APF brake-only vy_cap=0): safest genuinely-NEW primitive, unambiguously loco-trackable. Design target = calibrated near-obstacle-only brake (B2's failure was timeout-dominated over-caution from diffuse slowdown).
- **Strafe/vy** (APF strafe vy_cap>0): highest-upside NEW primitive but loco-vy feasibility risk B2 never resolved (mean|vy|≈0.0002). Gate on the d07-B3 loco-vy feasibility check; brake-only is the fallback.
- BC learnability de-risked: a BC waypoint policy provably learns lateral-offset evasive waypoints from a path-tracker expert (arXiv 2409.05289).
- Pre-register the same two falsifiers as B2/d07: (a) loco-vy feasibility (→ brake-only/curvature fallback); (b) trajectory-space covariate shift (holonomic expert visits states the clean A* never did, weakly LIDAR-cued). Win = δ0.12/0.16 tail success-lift + mechanism corroboration (eval mean|vy|>0.1 OR proximity-correlated vx-brake) vs anchor 63.39.
