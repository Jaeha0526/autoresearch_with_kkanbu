# Summary So Far — Brainstormer, Stream `pil_trajectory`, Batch 2

## 1. This stream-batch's websearch findings
(`websearches/pil_trajectory/batch_2/report.md` + `summary_so_far.md`)
- **PIVOTAL §5 resolution (by codebase inspection, not web):** the pure-pursuit waypoint->velocity tracker is **NOT in the frozen eval pipeline.** Its scalar params live in the **mutable** `trajectory_config` (explicitly §5/§12.5-tunable); the conversion function runs inside the loaded-policy `apply_fn` closure in `load_checkpoint.py` (L472-526) — the SAME file B1 already extended under code-review approval. Only `evaluator.py::evaluate()`'s density-sweep rollout + composite scoring are frozen. => pil_trajectory is NOT anchor-bounded; a learned tracker is a network-side artifact (legal, B1 precedent) — but must be flagged for code-reviewer.
- **Structural wall (verified):** `trajectory_to_velocity_wrapper.py:223` hard-wires `safe_vy = base_velocity[1]  # Always 0 from pure pursuit`. Classic pure-pursuit is non-holonomic -> param tuning can recover YAW evasion but can **NEVER** restore lateral vy. Only a different (learned/holonomic) tracker can. The env accepts lateral commands (`command_config.max_velocity=[1.5, 0.8, 1.2]` -> vy <= 0.8 m/s).
- **Learned tracker is feasible with NO re-collection:** the existing paired demos `v5_clean.hdf5` (expert velocity) <-> `v5_clean_trajectory.hdf5` (horizon-10 waypoints) are the SAME demos -> a waypoint-conditioned velocity tracker is supervisable offline (PoPi-style two-stage IL). Both files present on disk (verified).
- **Caveat baked into expectations:** quadruped motion is anisotropic (env caps vy at 0.8 vs vx 1.5) and the FROZEN Go1 loco may track vy imperfectly -> frame batch-2 as **recovering toward the velocity sibling pil_control 78.72**, NOT beating RL (83-86). Cheaper alt surfaced (lookahead_index 5->~2 + raise max_yaw_rate) recovers YAW only, cannot break the vy wall.

## 2. Project conventions for this stream (program.md §12.5, verbatim)
- "Action space: 10 waypoints `[x1, y1, ..., x10, y10]`, `trajectory_scale = 5.0` (meters). ... The training/eval invariant is pinned at 5.0".
- "Pure-pursuit conversion: waypoints -> 3D velocity command at runtime — `lookahead_index`: which waypoint Pure Pursuit chases (tunable)".
- "Network: `TrajectoryPolicyNetwork` (75D -> core MLP -> 20-dim waypoint output) in `src/navigation/networks/student_policy_network.py`".
- "Demo dataset: `data/imitation/forest/v5_clean_trajectory.hdf5` (converted from `v5_clean.hdf5` ... `--horizon 10`)".
- §5: "**Control-side parameters** — MAF, Pure-Pursuit `lookahead_index`, trajectory horizon." (CHANGEABLE); "Network architecture around the core MLP ... auxiliary modules around it are free. The core MLP hidden sizes (512, 256, 128) are immutable."
- "**Known issue (carried into R5)**: trajectory-mode currently underperforms velocity-mode (~0% success rate at high densities)".

## 3. Within-stream prior cards (R5)
- **B0** (`batch_0/B0.json`, human-seeded anchor): plain-MLP `bc_trajectory`, core [512,256,128], horizon 10, `trajectory_scale=5.0`, k=0/66D, lr 1e-3 constant, default pure-pursuit tracker. **Anchor = composite 63.39** (`state/anchors/pil_trajectory.json`, single-seed 2024, non-provisional). Per-density: 0.01:98 | 0.02:94 | 0.04:77 | 0.08:62 | 0.12:48 | 0.16:45. Round's LOWEST anchor; ~15.33 pp below the velocity sibling pil_control 78.72 on the SAME demos.
- **B1** (`batch_1/B1.json`, status complete, **ROBUSTLY FALSIFIED**): ACT-style multimodal CVAE waypoint head around the immutable core. 3-seed **53.54 +/- 0.56**, **-9.85 vs anchor** (CI upper 54.17 still 9.2 pp below). Monotonically worst at up-weighted high densities. **Mechanism (parts 6-7):** the CVAE did NOT collapse — at z=0 it emits expert-curvature waypoints (terminal |y|=1.19 vs GT 1.17; curvature 0.384 vs GT 0.379). The -9.85 = a capacity tax (z=0 fits waypoints 76% worse) + ~12% bimodal mode-averaging, BOTH riding on the DOMINANT density-blind bottleneck: **the pure-pursuit tracker discards the evasive content** — eval **mean|vy|=0.000**, **|vyaw| only ~17% of the 0.75 ceiling** even at d=0.16, vx flat ~1.08, path efficiency ~1.02. Verbatim: "the CVAE was the right fix for the **WRONG bottleneck**." Part-7 redirect: **target the TRACKER, not the head. Drop the CVAE.** `reopen_candidate=false`.

## 4. Cross-stream R5 cards relevant to this stream
- `pil_control` (velocity sibling) anchors ~**78.72** on the SAME demos — the structural reference ceiling for the waypoint paradigm. Its eval action scaling `scales=[0.75,0.6,1.2], offsets=[0.75,0,0]` (verified `load_checkpoint.py:556`) -> vy in [-0.6,0.6], i.e. **the velocity sibling already commands vy that the frozen loco tracks at 78.72** — this de-risks a learned holonomic tracker (lateral locomotion is demonstrably executable, not speculative).
- B1 part-7 secondary note: d08's confirmed attention perception could fold onto the shared BC base — but only AFTER the tracker handicap is quantified (improving a head whose output the tracker discards repeats B1's error). Not the highest-value move now.

## 5. Reopen candidates in this stream
None. B1 is `reopen_candidate=false`; B0 is the human-seeded anchor (not a candidate).

## 6. What is UNKNOWN (the questions batch-2 must address)
1. **Is the tracker truly the binding constraint?** B1's analysis localizes the 15.33 pp trajectory-mode handicap to the waypoint->velocity conversion (evasive waypoints, near-straight execution), but this has never been tested by actually changing the tracker. If a tracker that restores vy + yaw does NOT lift the composite, the bottleneck is mislocated (again) — the falsification must guard this.
2. **How much of the 15.33 pp gap is vy-shaped vs yaw-shaped?** Param tuning recovers yaw only; only a learned/holonomic tracker recovers vy. A learned tracker that outputs full [vx,vy,vyaw] tests both at once and lets the behavioral fingerprint (mean|vy|, |vyaw|) attribute the gain.
3. **Realistic ceiling under frozen, anisotropic locomotion.** vy is capped at 0.6-0.8 and lateral gaits are costlier — the recovery target is *toward* pil_control 78.72, not the RL streams. The unknown is whether the learned tracker recovers a clear fraction of the 15.33 pp handicap, or whether some of it is intrinsic to a waypoint readout fed a frozen quadruped.
