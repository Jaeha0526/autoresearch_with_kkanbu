# Summary So Far — Brainstormer, Stream `d07`, Batch 1

## 1. This stream-batch's websearch findings
(source: `autoresearch_round5b/websearches/d07/batch_1/report.md`)
- **The only target that scores is the OOD high-density tail.** The best paradigm
  (privileged_rl 85.8) still collapses ~99%→~64% from δ=0.04→δ=0.16; the composite
  up-weights δ=0.12 (2.0×) / δ=0.16 (2.5×). A worthwhile hybrid must lift the tail,
  not polish saturated in-distribution densities. Pick a mechanism whose *theory of
  action is density invariance*.
- **Distinct-from-d06 angle #1 (cheapest, most on-point):** a base paradigm
  (PIL-Control BC, anchor 78.7) + **density-perturbation LIDAR augmentation**
  (beam-dropout / sparsify / range-resample, arXiv:2311.10845, 2007.13373) +
  **contrastive/consistency loss** (SelfReg, arXiv:2104.09841) pulling features of
  the same scene across perturbations together. "Single source as multiple density
  domains" (DDFE, arXiv:2312.12098) is the precedent that this exact construction
  generalizes across LIDAR densities. **Legal under §5**: augmentation acts on the
  observation, not the env's fixed δ=0.04 — it is NOT curriculum.
- **Distinct angle #2:** multi-teacher distillation (privileged_rl + pure_rl +
  pil_control → one LIDAR student via DAgger, Parkour-in-the-Wild arXiv:2505.11164).
  Heavier infra (3 teachers + DAgger loop); tests whether ensembling paradigm priors
  raises the ceiling.
- **Treat BC+RL residual / offline→online as second-tier for d07** — it is the family
  most likely to collide with d06's canonical hybrid (offline→online). Avoid unless
  clearly differentiated.

## 2. Project conventions for this stream
Verbatim from program.md §12.6 and §12.8:
- §12.6: "**d06–d07**: combination / improvement of the paradigm streams.
  Cross-paradigm hybrids (e.g., offline→online), architectural extensions on top of
  a paradigm result, or transfer of a paradigm mechanism to another paradigm. The
  brainstormer designs freely. Because streams run in parallel (§4.2), batch-1 designs
  from paradigm *priors* (blind to siblings); batches 2–4 fold in whatever sibling
  results have completed."
- §12.8: "**PointNet** (set view): permutation-invariant; density-invariant by
  construction." … "Specifying a non-default LIDAR architecture is an available design
  decision in any stream's slot proposal (assuming it doesn't violate the core-MLP
  immutability — auxiliary perception heads around the core are free)."
- §5: "**Network architecture around the core MLP** — attention branches,
  action-history encoders, density-conditioning heads. The core MLP hidden sizes
  (512, 256, 128) are immutable; auxiliary modules around it are free."
- §5 (curriculum): "Optimization-side schedules (LR, warmup, batch size, exploration
  noise / entropy coefficient) are permitted — these are not curriculum." (Input
  observation augmentation with a *fixed* strength distribution is likewise not a
  change to the training distribution's obstacle density.)

## 3. Within-stream prior cards (R5)
None. `d07` is a hybrid stream with **no batch-0** card and no `d07` anchor
(`state/anchors/` holds only the 5 paradigm anchors). Batch-1 designs from paradigm
priors, blind to siblings (§12.6, §4.2).

## 4. Cross-stream R5 cards relevant to this stream
None readable at design time — all streams run in parallel from t=0 (ADR 0012); no
sibling experiment cards exist yet. Available context is the 5 paradigm anchors only.

## 5. Reopen candidates in this stream
None (no prior d07 batches).

## 6. What is UNKNOWN
1. **Which cross-paradigm hybrid most directly attacks OOD high-density collapse**
   while staying distinct from d06's likely offline→online taker?
2. **Does a density-invariant representation transfer the in-distribution skill of a
   strong-but-collapsing base to the OOD tail?** The PIL-Control BC base scores 78.7
   overall but its tail is 70% (δ=0.12) / 62% (δ=0.16). If the failure is a
   *representation* that overfits to the training density's LIDAR statistics, then
   manufacturing multiple effective densities from the single δ=0.04 source (via input
   augmentation) + a same-scene consistency regularizer should pull the policy toward
   features invariant to beam sparsity — lifting the tail without touching env density.
3. **Is the gain attributable?** The intervention must isolate one mechanism
   (augmentation+consistency) on an otherwise-matched BC recipe, so any tail lift is
   attributable to density invariance and not to a confounded change of base paradigm.
4. **Floor on signal:** anchors are single-seed; eval-determinism floor is ±0.3 pp
   only with XLA-deterministic flags (else ~±1.4 pp). A tail lift below that is noise.

## Available anchors (for anchor_reference selection, ADR 0009)
| Stream | Anchor mean | provisional | abandoned |
|---|---|---|---|
| privileged_rl | 85.83 | no | no |
| pure_rl | 83.00 | no | no |
| pil_control | 78.72 | no | no |
| pil_trajectory | 63.39 | no | no |
| offline_rl | 62.98 | no | no |
(`state/streams/` absent → no abandoned streams. All 5 are valid reference candidates.)
