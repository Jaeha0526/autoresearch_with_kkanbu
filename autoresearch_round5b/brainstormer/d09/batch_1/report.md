# Brainstormer Report — Stream `d09`, Batch 1

**Stream**: d09 (totally-new idea, anchorless) — committed topic: `d09_density_invariance_reg`
**Batch**: 1
**Total iterations**: 1
**Slot filled**: yes
**Reopen candidates resolved**: n/a (no prior d09 batches)

> Suggested subdir rename for the orchestrator: `brainstormer/d09_density_invariance_reg/`.

## Slot
- **Category**: density-invariance regularization (new training mechanism: LIDAR observation-space
  augmentation simulating other densities + explicit invariance/consistency loss). Distinct from d08's
  world-model / JEPA predictive direction.
- **Motivation**: Attack the central question (§13.1) directly — is OOD density generalization
  bottlenecked by density-*sensitive* LIDAR features? Manufacture invariance by penalizing behavioral
  divergence across density-shifted *views of the same δ=0.04 scene*, never changing the env density.
  Yields a transferable, falsifiable statement about the source of generalization (§1).
- **Concrete config**:
  - Substrate: BC velocity trainer (`bc_trainer.py`) on the fixed `data/imitation/forest/v5_clean.hdf5`
    (~10k scale). Mirror pil_control B0 recipe for the paired control: action_history_len=0 (obs 66D),
    ~600k steps, batch 1024, lr 1e-3 cosine, warmup 1000.
  - Aux #1 — input-space LIDAR density augmentation: per sample build a second view of the 64 beams;
    fraction p~U[0.1,0.3] of beams split between *occlude* (beam←beam·U[0,1], denser view) and *clear*
    (beam←beam+U[0,1]·(1−beam), sparser view) + range jitter N(0,0.02) clipped [0,1]; non-LIDAR dims
    untouched; perturbation distribution FIXED across all steps.
  - Aux #2 — consistency loss: `L = L_BC(clean) + λ·MSE(π(clean,sg), π(aug))`, λ=1.0; both views share
    the immutable (512,256,128) core; no new layers (output-consistency only).
  - Runs: A = baseline (aug off, λ=0, internal control, should reproduce ~pil_control 78.72 curve);
    B = treatment (aug on). 1+2 seed staging; seeds 2&3 only if B not cratered/falsified at seed 1.
  - Eval: unified `main.py evaluate` with the pil_control eval config (pil_mode=True), six-density sweep,
    determinism flags — eval pipeline unchanged.
- **Expected outcome**: treatment B lifts the OOD tail vs control A — target +3 to +6 pp success at
  δ=0.08/0.12/0.16 → +2 to +4 pp weighted composite, with δ=0.04 within ~±1 pp of A (smaller ID↔OOD gap
  = the §13.1 deliverable). Metric that moves: the OOD-up-weighted composite, driven by δ≥0.08 success.
- **Expected falsification**: Density-invariance regularization is FALSIFIED if treatment B's
  OOD-weighted composite does not exceed the paired un-augmented control A by more than the ±0.3 pp
  eval-determinism floor, AND per-density success at δ≥0.08 shows no gain over A. (Single-seed kill
  permitted per §4.4 paradigm-discovery clause.)
- **Immutables self-check**: pass — all 8 §5 immutables respected (positive evidence per item in
  iteration_1.md §4.5 self-check). Load-bearing items: #3 (augmentation is on the observation tensor in
  the data loader, NOT the simulator — env density stays δ=0.04), #5 (perturbed *views* of existing
  demos, unique-demo count unchanged, no 10× scale-up), #8 (perturbation distribution is constant across
  all training steps — observation-noise regularization, not a density curriculum/schedule).
- **Anchor reference**: `null` (d08/d09 anchorless by construction; bar = the falsification clause).
- **Source iteration**: [iteration_1.md](iteration_1.md)

## Reopen candidates (this stream, prior batches)
| Candidate | Verdict (retry / drop) | Eased conditions if retry | Source iteration |
|---|---|---|---|
| none | n/a | n/a | n/a |

## Skipped slot (if applicable)
n/a — slot filled.

## Summary table
| Slot | Category | Proposal one-liner | Status |
|---|---|---|---|
| 1 | density-invariance regularization | BC + on-the-fly LIDAR density-shift view augmentation + output-consistency loss (λ=1.0), paired vs un-augmented control, targeting OOD δ≥0.08 | filled |
