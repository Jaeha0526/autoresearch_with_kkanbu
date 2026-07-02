# Summary So Far — Stream `d08`, Batch 3

## Current state relevant to this stream

d08 is **anchorless** (no `state/anchors/d08.json`); the bar is each batch card's
`expected_falsification` clause, not a numeric composite anchor. The stream's thesis (committed in
batch-1, `websearches/d08/batch_1/report.md`) is **induce density-invariance by training OBJECTIVE,
not by data coverage** — a contrastive auxiliary wrapping the frozen (512,256,128) core MLP on a
LIDAR-Attention BC student, since training density is fixed at δ=0.04 and the real test is the
OOD-dense tail (δ→0.16). Both attempts to date are NEGATIVES:

- **d08-B1** (InfoNCE count-perturbation aux): DECISIVELY FALSIFIED, noaux 83.06 ≫ aux 34.22.
- **d08-B2** (InfoNCE density-invariance aux, clearance-preserving positives + clearance-probe
  checkpoint selector): TWO-SIDED FALSIFIED (per `experiment_cards/d08/batch_2/B2.json`):
  none 83.56 ≫ clearance 51.67 ≫ count 34.89, AND the clearance-probe selector ANTI-predicts
  navigation (bc_val ≫ clearance_probe by 19–27 pp every arm).

**Dominant failure MECHANISM (B2 part 6, per-checkpoint verified — the load-bearing input for
batch-3):** the aux did NOT destroy clearance information — it is fully retained NONLINEARLY
(RBF-kernel probe R² ~0.79, flat across BC training). It destroyed **how clearance MODULATES the
command** — the density-conditioned "slow-down-and-turn-more as clutter rises" reflex. Aux arms
ACCELERATE into clutter (mean vx rises with density; carry ~1.05 vx to within ~1 m of contact),
take straighter paths, lower vyaw jitter → collision-dominated, ~0 timeouts. The linear-probe
"collapse" (0.411→0.121) was the representation axis warping affine→task-shaped geometry, NOT info
loss — which is exactly why a linear-probe-R² checkpoint selector anti-predicts closed-loop
performance (it picks the undertrained 100k ckpt over the finished 600k best). Diagnostic promoted:
`tools/probe_format_vs_content_erosion_curve.py`.

## The B2 fork (card part 7, verbatim thesis)

kkanbu opened a **single-experiment fork**. Thread (ii): can a contrastive objective be made
invariant to nuisance far-density while remaining SENSITIVE to the clearance→command gain — i.e.
invariant in the INPUT representation but explicitly NOT invariant in the MAPPING? The resolving
experiment: a **gain-conditioned contrastive arm** where positives are matched on realized
clearance→command RESPONSE (or push apart states whose optimal braking differs) rather than on
clearance VALUE — vs no-aux and the champion's DAgger direction, single seed, same two-sided
falsifier (OOD-dense composite must beat no-aux AND the clearance→command Jacobian probe must stay
intact). Thread (i) fallback: abandon invariance-auxiliaries entirely and pivot to the d07 route.

## Cross-stream context

Champion is **d07-B3 = 92.43** (possibly ~95 pending d07-B4 grid) via eval-time safety-filter
tuning on a DAgger distillation. d08's IBC/contrastive line sits ~9 pp below. Open question for
kkanbu: does the IBC/aux paradigm continue (gain-conditioned fork) or pivot toward the DAgger line.

## Relevant prior websearch (batch_2 report)

- Named the B1/B2 failure: contrastive FEATURE SUPPRESSION / shortcut solutions (Robinson NeurIPS
  2021); latent-partition / invariant+equivariant splits (CIPER, Structured-Contrastive);
  action-bisimulation (2024) as the navigation analog of controllability-preserving invariance.
- These addressed preserving the input feature; they did NOT address preserving the input→action
  MODULATION — which B2 proved is the actual locus of harm.

## Known open questions (batch-3 territory)

1. Contrastive / representation objectives whose similarity is defined by DOWNSTREAM ACTION or
   VALUE (policy-similarity / behavioral metrics), not by input augmentation.
2. Making a representation SENSITIVE to a mapping/gain while INVARIANT to a nuisance input axis
   (Jacobian-preserving or gain-conditioned objectives).
3. Whether the invariance-auxiliary program is categorically wrong here vs. wrong-object — and what
   the field says about when to abandon auxiliary objectives for direct distillation.
