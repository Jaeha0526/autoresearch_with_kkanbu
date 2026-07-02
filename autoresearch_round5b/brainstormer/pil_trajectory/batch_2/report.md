# Brainstormer Report — Stream `pil_trajectory`, Batch 2

**Stream**: pil_trajectory
**Batch**: 2
**Total iterations**: 1
**Slot filled**: yes
**Reopen candidates resolved**: n/a (none)

## Slot
- **Category**: architecture / learned holonomic waypoint->velocity tracker — replace the non-holonomic pure-pursuit conversion with a small learned MLP trained by two-stage offline IL (no demo re-collection). Drop the B1 CVAE head.
- **Motivation**: B1 (CVAE multimodal head) was ROBUSTLY FALSIFIED (3-seed 53.54, -9.85 vs the 63.39 anchor). Its mechanism analysis (parts 6-7) showed the head worked as designed (z=0 emits expert-curvature waypoints, terminal |y|=1.19 vs GT 1.17) yet the metric regressed because the DOMINANT, density-blind bottleneck is the **pure-pursuit tracker discarding the evasive waypoint content**: eval mean|vy|=0.000 (lateral channel structurally unused), |vyaw| only ~17% of the 0.75 rad/s ceiling even at d=0.16, near-straight execution. Code-verified: `trajectory_to_velocity_wrapper.py:223` hard-wires `safe_vy = base_velocity[1]  # Always 0 from pure pursuit` — the unicycle geometry zeroes lateral velocity, and only a DIFFERENT (learned/holonomic) tracker can restore it. The §5 question is resolved: the tracker is NOT eval-frozen — it lives in `load_checkpoint.py` apply_fn (the file B1 legally extended) and its params are §5/§12.5-tunable; only `evaluator.py::evaluate()` rollout + composite scoring are frozen. So pil_trajectory is NOT anchor-bounded. B1 part-7 verbatim redirect: "target the TRACKER, not the head. Drop the CVAE."
- **Concrete config**:
  - *Frozen waypoint head (byte-identical to the 63.39 anchor):* load the B0 checkpoint (`<cluster>/.../shared/b0_pil_trajectory/bc_trajectory_training_20260606_154503/checkpoints/best`), plain-MLP `TrajectoryPolicyNetwork`, core [512,256,128], horizon 10, `trajectory_scale=5.0`, k=0/66D. No gradients into the head.
  - *New learned tracker (auxiliary module, free dims):* MLP `[256,128]` -> 3D. Input = concat[ 20D head waypoints (robot frame), 64D LIDAR (`obs[5:69]`), robot vel + heading from `extract_robot_state_from_env` ]. Output = `tanh` then `scales=[0.75,0.6,1.2], offsets=[0.75,0,0]` (vy in [-0.6,0.6], matching pil_control's verified velocity range so the frozen loco's demonstrated lateral envelope is respected — pil_control already commands this vy at 78.72).
  - *Training (two-stage offline IL, NO re-collection):* forward the frozen B0 head over the demo obs in `v5_clean_trajectory.hdf5` -> its PREDICTED 20D waypoints; pair each with the expert velocity [vx,vy,vyaw] at the same timestep from `v5_clean.hdf5` (same demos). MSE on velocity. ~150k steps, batch 1024, lr 1e-3 (constant or cosine — optimization-side, §5-legal), early stopping. Training on the head's OWN predicted waypoints (not GT) removes the two-stage train/eval distribution shift. 1+2 staged seeds (1, then 2 & 3 unless seed-1 craters <10%).
  - *Eval wiring (FLAG FOR CODE-REVIEWER):* extend `load_checkpoint.py` apply_fn so the `policy_type=="trajectory"` branch routes the head's waypoints -> learned tracker MLP -> [vx,vy,vyaw], REPLACING the `trajectory_to_velocity_jit` call (L516). `evaluator.py` rollout + 6-density sweep + composite scoring UNCHANGED. This is a network-side boundary call with explicit B1 precedent (the `cvae_trajectory` rebuild branch); state it in the handoff for code-reviewer sign-off.
- **Expected outcome**: 3-seed mean composite clearly exceeds the 63.39 B0 anchor (target band ~70-75 — recovering a clear fraction of the 15.33 pp trajectory-mode handicap toward the velocity sibling pil_control 78.72), gain concentrated at up-weighted high densities (d=0.08/0.12/0.16). Behavioral fingerprint flips from B1: eval mean|vy| > 0.1 m/s and |vyaw| at d>=0.12 rising well above ~17% of ceiling. NOT expected to beat the RL streams (83-86).
- **Expected falsification**: Hypothesis H (the pure-pursuit waypoint->velocity tracker — not the waypoint head — is the binding constraint on pil_trajectory, and a learned holonomic tracker recovers the discarded evasion) is **FALSIFIED if the 3-seed mean 6-density composite does not exceed the 63.39 B0 anchor by >= 3 pp.** Mechanism corroboration required for a positive claim: eval mean|vy| > 0.1 m/s AND |vyaw| at d>=0.12 above ~25% of the 0.75 rad/s ceiling (vs B1's ~17%); if composite rises but neither evasion channel engages, the gain is not tracker-recovered evasion and the redirect is unvalidated.
- **Immutables self-check**: pass — all 8 §5 immutables respected. (1) Perception LIDAR only — tracker uses LIDAR + waypoints + proprioceptive robot state the existing pure-pursuit already reads, no depth/camera. (2) Locomotion frozen — tracker emits velocity to the frozen loco, no gradients in. (3) Env fundamentals fixed — no physics/room/obstacle edits. (4) Eval pipeline fixed — `evaluator.py::evaluate()` sweep + composite weighting unchanged; only the §5/§12.5-tunable `trajectory_config` + the network-side apply_fn conversion (B1 precedent, flagged for code-reviewer). (5) Training-data scale fixed — reuses existing paired ~10k demos via a frozen-head forward pass, no re-collection. (6) Core MLP (512,256,128) immutable — head's core frozen/byte-identical; tracker is an auxiliary module with free dims [256,128]. (7) Env = Go1NavigationForestEnvV5. (8) No curriculum — offline BC on the fixed demo distribution, fixed eval densities, no density/reward/goal schedule; LR schedule is optimization-side (permitted).
- **Anchor reference**: `null` (pil_trajectory is a paradigm stream — ADR 0009; bar is its own anchor 63.39 at `state/anchors/pil_trajectory.json`).
- **Source iteration**: [iteration_1.md](iteration_1.md)

## Reopen candidates (this stream, prior batches)
| Candidate | Verdict (retry / drop) | Eased conditions if retry | Source iteration |
|---|---|---|---|
| (none) | n/a | n/a | n/a |

B1 is `reopen_candidate=false`; B0 is the human-seeded anchor (not a candidate).

## Skipped slot (if applicable)
n/a — slot filled.

## Summary table
| Slot | Category | Proposal one-liner | Status |
|---|---|---|---|
| 1 | architecture / learned holonomic tracker | Replace non-holonomic pure-pursuit with a small learned MLP tracker outputting full [vx,vy,vyaw], trained by two-stage offline IL on the existing paired demos atop the frozen B0 waypoint head; breaks the structural vy=0 wall to recover the evasion B1 proved the tracker discards. | filled |
