# Brainstormer Report — Stream `pil_trajectory`, Batch 3

**Stream**: pil_trajectory
**Batch**: 3
**Total iterations**: 1
**Slot filled**: yes
**Reopen candidates resolved**: n/a (none flagged in B0/B1/B2)

## Slot
- **Category**: expert/data-generation — regenerate trajectory demos with an APF strafe+brake reactive expert
- **Motivation**: B2 (66.17, +2.78, below the +3pp bar) terminally established that the learned holonomic tracker is architecturally CAPABLE (recovers density-scaled yaw evasion, corr ΔSuccess<->vyaw=+0.853, heals B1's collapse) but STARVED: the expert's vy is bit-exact ZERO across all 8.65M frames and vx is clutter-invariant (no braking). The binding ceiling is the demonstration distribution, not architecture/loss (both exhausted across B1/B2) — convergent with d07-B1/B2. The only lever left that can move the metric is the EXPERT.
- **Concrete config**: Reuse d07-B3's pure-JAX `apf_reactive_layer.py` WHOLESALE at the `collect_demos_vmap.py` rollout-scan seam (keep A* global path; APF adds local lateral repulsion -> vy strafe + clearance ramp -> vx brake, reading privileged obstacle geometry at collection time only). Knobs: vy_cap=0.5 (loco-feasible per d07-B3 gate), strafe_gain=0.9, influence_radius=1.5, brake_d_stop=0.4, brake_min=0.3. Regenerate forest demos at the SAME ~10k scale, fixed δ=0.04, V5; convert via `convert_to_trajectory_dataset_from_positions.py --horizon 10` (reads actual future positions -> evasive waypoints emitted for free, no new conversion code). Re-train the B0-architecture `TrajectoryPolicyNetwork` head (core 512,256,128, trajectory_scale=5.0, horizon=10, identical BC recipe) on the new trajectory dataset, then re-train the B2-architecture learned tracker (aux MLP [256,128] -> [vx,vy,vyaw], vy in [-0.6,0.6]) on (head-predicted-waypoints, APF velocities). Eval wiring identical to B2; evaluator.py + 6-density + composite UNCHANGED. **Single new variable = the EXPERT/demos; attribution control = B2 (same stack on old vy-zero demos).** Primary = strafe+brake; fallback = brake-only (vy_cap=0) if a falsifier fires. Seeds 1+2 staged (seed 1, then 2&3 unless crater <10%). [Builder fork documented in iteration_1: primary retrains head+tracker for trajectory-native evasion; a tighter-attribution variant keeps the head frozen and retrains only the tracker.]
- **Expected outcome**: vs anchor 63.39, lift OOD-tail (δ0.12+δ0.16, anchor 48%/45%) success by >= +4 pp and clear the +3pp composite bar (>= 66.4, beating B2's 66.17), WITH mechanism corroboration (eval mean|vy| > 0.1 OR calibrated proximity-correlated vx brake). The calibrated near-obstacle-only brake (vs B2's diffuse emergent brake) is also expected to recover B2's -2pp head-density over-caution penalty.
- **Expected falsification**: Hypothesis — injecting APF strafe+brake evasion into the trajectory demos breaks the δ0.12–0.16 tail ceiling — is FALSIFIED if, vs anchor 63.39, the δ0.12/δ0.16 tail success does not lift by >= +4 pp (composite < 66.4) OR the mechanism does not corroborate (eval mean|vy| <= 0.1 AND no proximity-correlated vx brake), i.e. the tracker still emits vy≈0 / no calibrated brake despite lateral+brake demos present -> ceiling is observability/imitation (trajectory-space covariate shift), not data. Pre-registered falsifiers: (a) loco-vy feasibility at trajectory-execution granularity (fallback brake-only/curvature); (b) trajectory-space covariate shift — holonomic expert visits weakly-LIDAR-cued states clean A* never did (fallback brake-only, more LIDAR-cued).
- **Immutables self-check**: pass — all 8 §5 immutables respected. (1) LIDAR-only: deployed head/tracker see only LIDAR; APF uses privileged geometry at collection only, as A* already does. (2) Loco frozen: APF commands tracked by frozen Go1JoystickFlatTerrain, vy_cap=0.5 inside verified envelope, no gradients into loco. (3) Env fundamentals fixed: physics/room/obstacle-gen unchanged; APF reads but does not alter obstacle generation. (4) Eval fixed: six-density + composite + evaluator.py reused byte-identical. (5) Data scale fixed: same ~10k, δ=0.04, no 10x. (6) Core MLP (512,256,128) immutable: head core unchanged; tracker is aux [256,128] (free). (7) Env V5, not V3. (8) No curriculum: training density fixed δ=0.04 throughout; APF responds to per-obstacle clearance within a fixed-δ scene (collection-time expert behavior, not a training-step density/reward schedule); trajectory_scale pinned 5.0; only optimization-side LR/schedule may move.
- **Anchor reference**: null (paradigm stream; bar = own anchor 63.39, per ADR 0009)
- **Source iteration**: iteration_1.md

## Reopen candidates (this stream, prior batches)
| Candidate | Verdict (retry / drop) | Eased conditions if retry | Source iteration |
|---|---|---|---|
| (none — B0/B1/B2 all reopen_candidate=false) | n/a | n/a | n/a |

## Skipped slot (if applicable)
n/a — slot filled.

## Summary table
| Slot | Category | Proposal one-liner | Status |
|---|---|---|---|
| 1 | expert/data-generation | APF strafe+brake expert (reuse d07-B3 layer, vy_cap=0.5) regenerates trajectory demos; retrain B0-head + B2-tracker; single variable = expert, control = B2 | filled |

## Key load-bearing reuse facts (verified on disk)
- worktrees/d07/B3-E1/notes/handoff_experiment_builder.md: "Loco-vy feasibility verdict: STRAFE FEASIBLE → full APF strafe+brake … vy_cap=0.5 cmd (~0.4 m/s realized)". Falsifier (a) de-risked.
- convert_to_trajectory_dataset_from_positions.py extracts waypoints from ACTUAL (denormalized) future robot positions → a physically strafing/braking expert yields evasive waypoints with no new conversion code.
- worktrees/d07/B3-E1/.../collect_demos/apf_reactive_layer.py is pure JAX (drops into the vmapped scan), with vy_cap=0 brake-only fallback already wired.
