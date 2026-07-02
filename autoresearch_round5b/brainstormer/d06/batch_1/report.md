# Brainstormer Report — Stream `d06`, Batch 1

**Stream**: d06 (hybrid — combination/improvement)
**Committed topic**: `d06_density_invariant_perception` (orchestrator may rename the stream
subdir to `d06_density_invariant_perception/`; this batch's files were written to the literal
`brainstormer/d06/batch_1/` path per the invocation's output-path directive).
**Batch**: 1
**Total iterations**: 1
**Slot filled**: yes
**Reopen candidates resolved**: n/a (no prior batches)

## Slot
- **Category**: cross-paradigm hybrid — privileged asymmetric actor-critic (mechanism transfer)
  + density-invariant PointNet LIDAR set-encoder (auxiliary perception head around the immutable
  core MLP).
- **Motivation**: All five paradigms collapse on the up-weighted OOD densities (δ=0.12-0.16)
  despite holding ID — a ceiling that looks like a property of the *task formulation/perception*,
  not the method (program.md §13.5). Flat-vector LIDAR encoders are trained on δ=0.04 occupancy
  statistics and drift OOD. A permutation-invariant set encoder is **density-invariant by
  construction** (§12.8); stacking it on the strongest paradigm (privileged_rl, 85.83) tests
  whether the two strongest available levers compose to break the shared OOD ceiling.
- **Concrete config**:
  - Base = `src/navigation/configs/Go1NavigationForestEnvV5/privileged_rl/training_config.py`,
    `strategy="privileged_rl"` (asymmetric AC: privileged critic reads `privileged_state`,
    LIDAR-only actor). V5 env, frozen loco, ~15M PPO steps, privileged/pure default reward
    weights, `action_history_len=1` (R5 default).
  - Actor architecture change ONLY: PointNet set-encoder on the 64 LIDAR beams — per-beam
    `(sin θ_i, cos θ_i, norm_range_i)` → shared per-point MLP [64,64] → symmetric max-pool →
    128-D global embedding → concat with 2-D base/goal + 3-D (k=1) action history → **core MLP
    (512,256,128) unchanged** → 3-D velocity. New aux module under `src/navigation/networks/`
    (e.g. `pointnet_lidar_encoder.py`); critic unchanged.
  - Train at fixed δ=0.04 throughout, no curriculum; only LR/warmup schedules (permitted).
  - Eval: unified `main.py evaluate` with the privileged_rl V5 eval config, six-density sweep,
    det flags. Builder must register the new actor network class so the evaluator's loader
    instantiates it (flag to experiment-builder).
  - Seeds: seed 1 first; seeds 2,3 unless seed-1 composite < 10% (cratered gate, §4.4).
- **Expected outcome**: weighted composite > privileged_rl anchor 85.83, target ~89-90 (+~3.7),
  gain concentrated in the up-weighted OOD cells (δ=0.16: 64→~76; δ=0.12: 89→~91) with ID cells
  (δ≤0.04) held ≥ anchor. Mechanism: max-pool invariance to the *number* of obstacle returns →
  less feature drift from the δ=0.04 training manifold to high δ.
- **Expected falsification**: Hypothesis H — a density-invariant PointNet LIDAR encoder on a
  privileged asymmetric actor-critic improves OOD density generalization — is FALSIFIED if the
  weighted composite does not exceed the privileged_rl anchor (85.83) by ≥1.5 pp, i.e. the
  high-density cells (δ=0.12, δ=0.16) do not improve over the privileged_rl anchor.
- **Immutables self-check**: pass — all 8 §5 immutables respected (positive evidence per item in
  `iteration_1.md` §"Immutables self-check"): LIDAR-only actor (privileged critic reads state,
  not a new modality, and is training-only); frozen loco; env fundamentals untouched; six-density
  eval pipeline unchanged; no demo scale-up (online RL, no demos); **core MLP (512,256,128) kept —
  PointNet is an auxiliary head, only first-layer input width adapts**; V5 env; fixed δ=0.04, no
  curriculum (only LR/warmup schedules vary).
- **Anchor reference**: `["privileged_rl"]` — lineage derives from the privileged_rl asymmetric-AC
  recipe; interesting-threshold = max referenced anchor mean = **85.83**. privileged_rl is
  non-provisional and non-abandoned (valid per ADR 0009).
- **Source iteration**: [iteration_1.md](iteration_1.md)

## Reopen candidates (this stream, prior batches)
| Candidate | Verdict (retry / drop) | Eased conditions if retry | Source iteration |
|---|---|---|---|
| (none — d06 has no prior batches) | n/a | n/a | n/a |

## Skipped slot (if applicable)
n/a — slot filled.

## Summary table
| Slot | Category | Proposal one-liner | Status (filled/skipped) |
|---|---|---|---|
| 1 | cross-paradigm hybrid (privileged AC + density-invariant PointNet) | Add a permutation-invariant PointNet LIDAR set-encoder (aux head around the fixed core MLP) to the privileged asymmetric actor-critic to break OOD density collapse; bar = privileged_rl 85.83 | filled |
