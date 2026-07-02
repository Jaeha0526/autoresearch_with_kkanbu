# Summary so far — Stream `pil_trajectory`, Batch 1

## Current state relevant to this stream

The stream's batch-0 anchor (`state/anchors/pil_trajectory.json`) is the
number-to-beat: `composite_weighted = 63.39` (the WEIGHTED 6-density composite per
program.md §2; ADR 0003 mean-of-density central tendency). It is `single_seed: true`
but `provisional: false` (all six densities present), so per program.md §4.5 it **is**
a valid numeric comparison threshold — batch-1 must propose a modification of the
batch-0 recipe that BEATS 63.39. Because it is single-seed there is no CI band, but
JAX/MJX eval drift (~several pp, CLAUDE.md) means a sub-few-pp "win" is within noise.

Per-density success (from `state/anchors/pil_trajectory.json`): 0.01->98, 0.02->94,
0.04->77, 0.08->62, 0.12->48, 0.16->45. The shape is the classic density cliff — strong
in sparse forests, degrading monotonically; the weighted composite is dominated by the
0.08/0.12/0.16 tiers (weights 1.5/2.0/2.5), so improvements at high density move the
score most.

Batch-0 recipe (`experiment_cards/pil_trajectory/batch_0/B0.json`): BC trajectory,
`policy_type="trajectory"`, `horizon=10`, `trajectory_scale=5.0` (immutable invariant,
program.md §12.5), core MLP `[512,256,128]` + LIDAR attention, **`action_history_len=0`
-> 66D obs** (legacy "V3" = V5 obs[:, :66] slice, not a different env), `lr=1e-3`
CONSTANT schedule, batch 1024, seed 42, early-stopped ~118.5k (best 108.5k), dataset
`v3_clean_trajectory_v2.hdf5`. The B0 card explicitly directs: run batch-1 at **k=0**
too so the obs-dim change isn't a silent confound on every comparison.

**Dominant failure mechanism (stream context, program.md §12.5 + §13.6):** trajectory
mode historically underperforms velocity mode, especially at high density. The worked
MAF/oscillation case (§13.6): waypoints -> Pure Pursuit -> velocity; with MAF=0 and a
memoryless policy in a *symmetric* dense forest, the robot stops to rotate, LIDAR
doesn't change while stationary, the ambiguous left/right decision flips with noise ->
vyaw oscillation, no forward progress, timeout. The principled fix was 3-step action
history (k=0/66D -> k=3/75D); MAF=0.3 had previously *hidden* the bug via forced forward
drift acting as an implicit commitment mechanism. R5 treats perceptual-symmetry
resolution as solved-but-instrumented, not the central thing to re-investigate.

## Relevant prior websearch reports

None. This is batch 1 (N=1) and `websearches/pil_trajectory/` has no batch_0 report.

## Known open questions (for this batch)

- **Why does trajectory mode underperform velocity** at high density even though
  waypoint actions are theoretically richer? (program.md §12.5 open question.)
- **Pure-pursuit `lookahead_index`** (which waypoint PP chases) is kkanbu-tunable — what
  value best trades smoothness vs reactivity in dense clutter? (B0 trained at one value;
  R5 memory notes eval needs lookahead_index=5, a known confound source.)
- **Action-history k** (0..3, default k=1 in §12.5 but B0 = k=0): does adding history to
  the *trajectory* head recover the oscillation fix without the obs-dim confound? Card
  asks batch-1 to stay at k=0 for clean comparison.
- **Horizon** (default 10) and **waypoint representation** (absolute vs relative /
  spacing) — does a shorter effective horizon or curvature-aware target help dense tiers?
- Optimization-only levers permitted under §5 (no new losses/paradigms/architecture):
  lr schedule (B0 is constant), warmup, batch size, early-stopping patience.
