# Brainstormer Report — Stream `d07`, Batch 1

**Stream**: d07 (hybrid — combination/improvement)
**Batch**: 1
**Total iterations**: 1
**Slot filled**: yes
**Reopen candidates resolved**: n/a (no prior d07 batches)
**Proposed topic / subdir rename**: `d07_density_aug_consistency`

## Slot
- **Category**: cross-paradigm hybrid — representation domain-generalization
  (PIL-Control BC + density-perturbation LIDAR augmentation + same-scene consistency loss)
- **Motivation**: OOD high-density collapse is the dominant cross-paradigm failure and the
  only regime the composite rewards (δ=0.12 @2.0×, δ=0.16 @2.5×). If the collapse is a
  representation overfit to the single training density's LIDAR sparsity statistic, then
  manufacturing multiple effective densities from the one δ=0.04 source via input
  augmentation, plus a consistency regularizer that pulls same-scene views together,
  should yield a density-invariant policy that lifts the tail — without touching the env's
  fixed training density. Distinct from d06's likely offline→online taker: this base is
  purely supervised (no RL stage), so it cannot be confused with any offline→online combo.
- **Concrete config**: Base = PIL-Control velocity BC on the existing canonical demos
  `data/imitation/forest/v5_clean.hdf5` (reused, not regenerated), recipe matched to the
  pil_control anchor (core MLP 512,256,128 via `pil_forest_config.py`; `--num-steps 600000
  --batch-size 1024 --learning-rate 1e-3 --lr-schedule cosine --warmup-steps 1000`;
  `action_history_len` matched to the anchor's k, obs_dim=66 ⇒ k=0). Added mechanism (only
  delta vs anchor): in `bc_trainer.py`, per minibatch build TWO augmented views of the
  64-beam LIDAR slice `obs[2:66]` — (i) beam dropout (random fraction p → no-return/
  max-range sentinel), (ii) range resample/jitter — with p drawn i.i.d. per-sample from a
  FIXED `U(0, p_max=0.4)`, CONSTANT across all training steps (no ramp). BC loss on each
  view vs the shared expert velocity; consistency loss = L2 between the two views'
  penultimate feature vectors (SelfReg-style, no negatives), `λ_consistency=0.5` (sweep
  {0.1,0.5,1.0} only if seed-1 underperforms). Eval via the per-stream
  `Go1NavigationForestEnvV5/pil_control/evaluation_config.py`. Seeds: 1+2 staging.
- **Expected outcome**: weighted composite. pil_control tail = 70% (δ=0.12) / 62%
  (δ=0.16); expect +6–10 pp on each tail cell while holding saturated low-δ cells, raising
  composite from the pil_control anchor 78.72 toward ~82–85 (Δ ≈ +3 to +6 composite
  points, concentrated at δ≥0.08).
- **Expected falsification**: Hypothesis H (density-perturbation LIDAR augmentation + a
  same-scene consistency regularizer on PIL-Control BC produce a density-invariant
  representation that lifts the OOD high-density tail) is FALSIFIED if the weighted
  composite does not exceed the pil_control anchor (78.72) by ≥ 3 pp, OR the mean of the
  δ=0.12 and δ=0.16 success rates does not rise ≥ 5 pp above the pil_control anchor tail
  (above the ±1.4 pp eval floor; use XLA-deterministic flags for the ±0.3 pp floor).
- **Immutables self-check**: pass — all 8 §5 immutables respected. (1) LIDAR-only:
  augmentation touches only `obs[2:66]`, no depth/camera. (2) Loco frozen: BC trains nav
  policy only, no gradients into the loco checkpoint. (3) Env fundamentals fixed:
  augmentation perturbs the emitted observation, not physics/room/obstacle-gen. (4) Eval
  pipeline fixed: standard six-density sweep + fixed composite weighting. (5) Data scale
  fixed: reuses ~10k `v5_clean.hdf5`; on-the-fly views, no 10× scale-up. (6) Core MLP
  immutable: consistency loss reads the existing penultimate activation, adds no core
  layer. (7) Env V5: demos+eval on V5, no V3. (8) No curriculum: training density stays
  δ=0.04 fixed; augmentation strength p ~ FIXED U(0,0.4) i.i.d. per step with no ramp —
  input augmentation is not a change to the env's obstacle density. (full positive
  evidence in iteration_1.md §4.5)
- **Anchor reference**: ["pil_control"]  (per ADR 0009 — single-paradigm lineage; threshold = max referenced anchor mean = 78.72)
- **Source iteration**: [iteration_1.md](iteration_1.md)

## Reopen candidates (this stream, prior batches)
| Candidate | Verdict (retry / drop) | Eased conditions if retry | Source iteration |
|---|---|---|---|
| none | n/a | n/a | n/a |

## Skipped slot (if applicable)
n/a — slot filled.

## Summary table
| Slot | Category | Proposal one-liner | Status (filled/skipped) |
|---|---|---|---|
| 1 | representation-DG hybrid | PIL-Control BC + density-perturbation LIDAR augmentation + same-scene consistency loss → density-invariant policy that lifts the OOD tail | filled |
