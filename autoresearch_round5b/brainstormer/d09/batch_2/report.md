# Brainstormer Report — Stream `d09`, Batch 2

**Stream**: d09 (totally-new, anchorless paradigm-discovery; `anchor_reference=null`, bar = card `expected_falsification`)
**Batch**: 2
**Total iterations**: 1
**Slot filled**: yes
**Reopen candidates resolved**: n/a (none exist)

## Slot
- **Category**: Proximity-gated (open-space-only) density-invariance consistency penalty — asymmetric / **gate-the-WHERE**; a clean SINGLE matched-variable change vs `d09-B1` (adds only a per-sample obstacle-proximity mask to B1's identical loss). Run PAIRED: A = un-augmented control, B = gated treatment.

- **Motivation**: B1 established at the weight level that its lambda=1.0 UNIFORM density-invariance consistency penalty is a LIDAR DESENSITIZER — it halves the LIDAR->command Jacobian gain (vyaw 2.20->1.07), LIDAR-specific, goal-gain preserved. Its entire composite win (+1.98 pp, CI spans 0) is open-space oscillation-freeze removal (the §13.6 yaw-flip) plus a seed-variance collapse; obstacle-avoidance competence gain is ~ZERO and the SAME uniform gain cut blunts genuine near-obstacle steering, leaving collisions unchanged everywhere and WORSE at d=0.08 (10.3->14.0). The win and the harm are one mechanism separated only by obstacle proximity. Gating the penalty to open-space samples should keep the freeze-removal while restoring near-obstacle gain — directly attacking the collision wall that caps the OOD curve (§13.1: smallest ID/OOD gap). B1 part-7 recommends exactly this; websearch (L2C2/SPReD/GUIDE/SVEA/SADA/SCPL) supplies the named precedent that state-local smoothing beats uniform.

- **Concrete config**:
  - Substrate identical to B1: BC velocity trainer (`src/navigation/imitation/bc_trainer/bc_trainer.py`) on the fixed `data/imitation/forest/v5_clean.hdf5` (~10k scale); `action_history_len=0` (66D obs); ~600k steps; batch 1024; lr 1e-3 cosine; warmup 1000.
  - Augmentation identical to B1: per-sample second LIDAR view — fraction p~U[0.1,0.3] of the 64 beams split between occlude (beam<-beam*U[0,1]) and clear (beam<-beam+U[0,1]*(1-beam)) + range jitter N(0,0.02) clipped [0,1]; non-LIDAR dims untouched; perturbation distribution FIXED across all steps.
  - **The ONLY change vs B1** — a per-sample open-space gate on the consistency term:
    `L = L_BC(clean) + lambda * g(s) * MSE(pi(clean, stop_grad), pi(aug))`, lambda=1.0,
    `g(s) = 1[d_min(s) >= tau]`, where `d_min(s)` = min over the 64 CLEAN normalized beams (0=close, 1=far), and `tau` = the dataset MEDIAN per-sample d_min, computed once from `v5_clean.hdf5` and FROZEN for the whole run (single data-driven value, no sweep). Gate uses the clean view -> deterministic per sample. Near-obstacle samples (d_min < tau) get NO consistency penalty -> full LIDAR->yaw gain preserved.
  - Arms (paired, co-located on one node): **A** = un-augmented control (aug off, lambda=0; should reproduce ~pil_control 78.8 curve and reground the baseline); **B** = gated treatment.
  - Seeds: 1+2 staging (seed 1; launch seeds 2&3 unless cratered or hypothesis falsified at seed 1 — d09 may finalize single-seed if falsified, §4.4).
  - Eval: `python src/navigation/main.py evaluate <pil_control eval config> --checkpoint <ckpt> --density-only`, `pil_mode=True`, six-density sweep, XLA determinism flags ON. Report best-seed alongside mean (B1 tail-cap reminder).

- **Expected outcome**: paired B-A composite ~ +1.5 to +3 pp (>= B1's +1.98, because the d=0.08 regression is erased rather than incurred). The decisive read is the PER-DENSITY signature, not the composite: d=0.08 collision B-A ~ 0 (vs B1 uniform's +3.7) -> the d=0.08 composite turns non-negative (B1 had -1.67); d=0.04/0.12/0.16 timeout/freeze reductions RETAINED (B-A timeout < 0, matching B1). Net: gated should weakly DOMINATE B1's uniform per-density profile — same freeze-removal, no collision regression — and may restore the high-competence tail (best-seed recovery) since near-obstacle reactivity is no longer blunted. Mechanism cross-check available via the promoted `consistency_penalty_lidar_sensitivity_probe.py` (predict: near-obstacle LIDAR->yaw Jacobian gain ~ un-augmented A; open-space gain still cut).

- **Expected falsification**: H_d09b2 — that adding the open-space proximity gate (regularize only d_min >= tau samples) to B1's lambda=1.0 consistency penalty PRESERVES near-obstacle LIDAR->yaw gain (no collision regression) AND RETAINS the open-space freeze-removal — is FALSIFIED if, on the co-located paired B-A vs the un-augmented control, EITHER (i) the d=0.08 collision rate rises by >= +2 pp (reproducing the uniform penalty's 10.3->14.0 regression, with the paired bootstrap CI on the harmful side of 0) OR (ii) the d=0.12/0.16 timeout reductions vanish (B-A timeout >= 0, i.e. freeze-removal lost). Either failure means the gate did not separate the freeze-fix from the avoidance-harm along the obstacle-proximity axis. Report the paired composite CI plus the per-density collision and timeout B-A vectors (and best-seed vs mean). [If (i) fires but (ii) holds, the collision driver is the forward-commit shift, not the gain cut — a clean re-pointing of the search, per B1 part 7.]

- **Immutables self-check**: pass — all 8 §5 immutables respected (positive evidence recorded in `iteration_1.md` §4.5): (1) LIDAR-only aug+gate signal; (2) loco frozen, no gradients into it; (3) env untouched — augmentation perturbs the observation, not physics/room/obstacle-gen; (4) eval pipeline = unified six-density sweep with fixed composite weighting, unchanged; (5) same ~10k `v5_clean.hdf5`, NO re-collection (SAFE-GIL excluded), gate is a loss mask not new data; (6) core MLP (512,256,128) immutable, output-consistency only, gate is a scalar mask; (7) Env = V5; (8) no curriculum — train density fixed at d=0.04, perturbation distribution fixed, tau computed once and frozen, lambda constant; only LR cosine+warmup schedules (optimization-side, permitted).

- **Anchor reference**: null (d09 is anchorless by construction per ADR 0009; the bar is this card's `expected_falsification` clause).

- **Source iteration**: [iteration_1.md](iteration_1.md)

## Reopen candidates (this stream, prior batches)
| Candidate | Verdict (retry / drop) | Eased conditions if retry | Source iteration |
|---|---|---|---|
| (none — B1 was a filled slot, `reopen_candidate=False`; no previously-skipped d09 candidates) | n/a | n/a | n/a |

## Skipped slot (if applicable)
Not applicable — slot filled.

## Deferred alternative (deliberately NOT bundled this batch)
A fixed-dataset near-obstacle BC REWEIGHTING (Balanced-BC 2508.06319 / DR-BC 2510.01479 — upweight near-obstacle samples in the BC loss, NO new demos, §5-legal) is a DISTINCT, in-spec collision lever that targets the collision wall directly. It is held back from this slot to keep B2 a clean single-variable change vs B1 (so B-A and B-vs-B1 are both attributable to the gate alone). It is the natural d09 batch-3 arm — either standalone or, once the gated penalty's freeze-vs-collide separation is confirmed, additively combined (freeze-fix + competence-fix address disjoint failure modes; NovaDrive/CIMRL precedent says additive is the default, watch for interference). The gate-the-WHAT (J-SIGR selective-Jacobian) template was weighed and rejected for this slot because it changes the loss FORM (more than one variable vs B1), confounding the gated-vs-uniform comparison.

## Summary table
| Slot | Category | Proposal one-liner | Status |
|---|---|---|---|
| 1 | proximity-gated consistency penalty (gate-the-WHERE), paired A/B | Add an open-space-only gate (regularize d_min>=tau samples only) to B1's lambda=1.0 density-invariance penalty — single-variable test of whether gating keeps the freeze-removal while erasing the d=0.08 collision regression | filled |
