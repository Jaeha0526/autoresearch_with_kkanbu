# Brainstormer Report — Stream `d08`, Batch 1

**Stream**: d08 (totally-new / anchorless) — proposed topic rename:
`d08_density_invariant_set_encoder`
**Batch**: 1
**Total iterations**: 1
**Slot filled**: yes
**Reopen candidates resolved**: n/a (no prior d08 batches)

## Slot
- **Category**: novel perception architecture — density-invariant LIDAR
  set-encoder head (PointNet set view) feeding the immutable core MLP.
- **Motivation**: §12.8 asserts a set view of LIDAR is "density-invariant by
  construction," but this has never been *measured* on the V5 six-density sweep.
  d08 tests whether that structural inductive bias actually buys OOD-density
  robustness — a genuine finding about *why* policies generalize across density
  (win or lose). The perception head is orthogonal to all 5 training paradigms,
  so it is a legitimate "totally new idea outside the 5 paradigm streams."
- **Concrete config**:
  - *Vehicle (isolates the head):* PIL-control velocity BC —
    `python src/navigation/main.py train pil-control
    data/imitation/forest/v5_clean.hdf5` at k=1 (69D; slice via
    `tools/slice_obs_to_hist1.py`), same optimizer/schedule/steps as the
    pil_control baseline. Reuse existing demos; no regeneration.
  - *New module:* `PointNetLidarHead` in `src/navigation/networks/`. Each of the
    64 LIDAR beams → 2D point `(r·cosθ, r·sinθ)` (LIDAR-only, geometry kept);
    shared per-point MLP φ: 2→64→128; symmetric max-pool ⊕ mean-pool → 256 →
    linear → 128-dim global descriptor. Concatenate with 2D goal + 3D (k=1)
    action history → **immutable core MLP (512,256,128)** → 3D velocity. Selected
    via a `perception_head` flag in the PIL student network / `pil_forest_config`;
    default flat-MLP head left unchanged.
  - *Comparison:* set-head student vs the existing flat-MLP PIL-control baseline
    (same data/vehicle/core); full six-density eval through
    `Go1NavigationForestEnvV5/pil_control/evaluation_config.py`.
  - *Seeds:* seed 1 first; seeds 2+3 only if not cratered/falsified (§4.4);
    single-seed final permitted if falsified (§12.6).
- **Expected outcome**: composite (high-density-weighted, §2) should move via
  *high-density* success. Target: set-head high-density retention ratio R exceeds
  flat-MLP baseline R by ≥5 pp; absolute composite plausibly in the 78–86 band
  (around/above pil_control 78.7, possibly toward the pure_rl/privileged_rl
  ceiling if the OOD-shape gain is real). The reportable *finding* is the
  retention-ratio delta, not the absolute number.
- **Expected falsification**: Hypothesis H_d08 (a density-invariant PointNet
  set-encoder LIDAR head generalizes to OOD density better than a flat-MLP head,
  training paradigm/data/core-MLP held fixed) is **FALSIFIED if** the set-head
  student's high-density retention ratio R = mean(success at δ∈{0.08,0.12,0.16}) /
  success(δ=0.04) does **not** exceed the flat-MLP PIL-control baseline's R by at
  least 5 percentage points (no larger OOD-relative advantage than in-distribution).
- **Immutables self-check**: pass — all 8 §5 immutables respected (positive
  evidence per item in `iteration_1.md`): LIDAR-only points (1); frozen loco,
  navigation-only training (2); unchanged V5 physics/room/obstacles (3); standard
  six-density eval + fixed composite weights (4); reused ~10k demos, no scale-up
  (5); set encoder is an aux module BEFORE the unchanged core MLP, only input-layer
  width adapts (6); V5 env (7); fixed δ=0.04 demos, no curriculum — LR/warmup are
  permitted optimization schedules (8).
- **Anchor reference**: `null` (d08 anchorless by construction — §4.5 table / §12.6).
- **Source iteration**: [iteration_1.md](iteration_1.md)

## Reopen candidates (this stream, prior batches)
| Candidate | Verdict (retry / drop) | Eased conditions if retry | Source iteration |
|---|---|---|---|
| (none — first d08 batch) | n/a | n/a | n/a |

## Skipped slot (if applicable)
n/a — slot filled.

## Summary table
| Slot | Category | Proposal one-liner | Status (filled/skipped) |
|---|---|---|---|
| 1 | novel perception architecture | PointNet density-invariant LIDAR set-encoder head (BC vehicle) feeding immutable core MLP; tests whether structural set-invariance flattens the OOD-density drop vs a flat-MLP head | filled |
