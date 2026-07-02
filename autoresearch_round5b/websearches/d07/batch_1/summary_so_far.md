# summary_so_far — Stream `d07`, Batch 1

`d07` is a **hybrid (combination/improvement)** stream. There is **no batch-0**
and no `d07` anchor. At batch-1 the design comes from **paradigm priors**
(program.md §12.6), blind to siblings — all streams run in parallel from t=0
(§4.2). The orchestrator instructs this stream to pick a hybrid angle **distinct
from d06**. The canonical "obvious" hybrid named in §12.6 is offline→online; d06
is the likely taker, so d07 should favor a different cross-paradigm mechanism.

## Current state relevant to this stream

No `d07` experiment cards yet. The relevant benchmarks are the five paradigm
anchors (`state/anchors/*.json`, single-seed, weighted composite per §2; per-
density central tendency is the mean, ADR 0003):

- `privileged_rl` = **85.8** (strongest; per-density 99/100/99/91/89/**64** at δ 0.01→0.16)
- `pure_rl` = **83.0**
- `pil_control` = **78.7**
- `pil_trajectory` = **63.4** (underperforms; §12.5 known issue)
- `offline_rl` = **63.0** (expert-only data caps value-based gains; §12.3)

**Dominant failure mechanism (cross-paradigm):** OOD **high-density collapse**.
Even the best policy falls ~99%→**~64%** from δ=0.04 to δ=0.16 (4× density). The
composite up-weights these OOD densities (2.5× at δ=0.16), so a worthwhile hybrid
must lift the δ=0.12/0.16 tail, not the saturated in-distribution regime. Anchors
are single-seed: movement within seed noise is not signal (eval determinism floor
±0.3 pp only with XLA-deterministic flags; else ~±1.4 pp).

The MAF/perceptual-symmetry oscillation problem (§13.6) is solved-but-instrumented
(k=1 action history in V5); not the thing to re-investigate without reason.

## Relevant prior websearch reports

None — batch 1; `d07` has no batch_0 directory.

## Known open questions (this stream's topic)

1. Which cross-paradigm hybrid most directly attacks **OOD high-density collapse**?
2. Distinct-from-d06 angles to scout: (a) **representation-learning + paradigm**
   (density-invariant LIDAR encoder — PointNet/contrastive auxiliary head feeding
   the immutable (512,256,128) core); (b) **policy distillation / multi-teacher
   ensemble** into one LIDAR student; (c) **BC+RL hybrid** (BC-regularized PPO,
   RLPD, residual RL on a BC base); (d) **data-augmentation hybrid** (LIDAR
   augmentation / structured noise — must NOT vary training obstacle density, §5).
3. Field signal on each angle's **OOD/distribution-shift** generalization, and
   what is cheap to wire around a frozen core MLP + LIDAR-only constraint.

## Hard constraints to honor (§5)

LIDAR-only; frozen locomotion; immutable core MLP `(512,256,128)` (auxiliary
modules around it free); V5 env; train at a single fixed δ=0.04 (no curriculum);
~10k-scale demos.
