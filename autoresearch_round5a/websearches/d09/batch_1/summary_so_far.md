# summary_so_far — Stream `d09`, Batch 1

## Current state relevant to this stream

`d09` is a **new / totally-new-idea** stream (`project.yaml streams[8]`,
`class: new`) and is **anchorless**: per program.md §4.5 and §12.6 the
`card.anchor_reference = null`. The bar is the card's `expected_falsification`
clause, NOT a paradigm anchor. There are no `experiment_cards/d09/` cards yet
and no `state/anchors/d09.json` (verified: `experiment_cards/d09/` is empty;
`state/anchors/` holds only the 5 paradigm streams). So there is no prior
in-stream result or dominant in-stream failure mechanism to benchmark against —
this is batch 1 of a fresh exploration.

The success metric is the **six-density weighted composite** (densities
`[0.01,0.02,0.04,0.08,0.12,0.16]`, weights `[1,1,1,1.5,2,2.5]`, divisor 9.0;
program.md §2). Training is at a **single fixed density δ=0.04 with no
curriculum** (immutable, project.yaml `immutables`), so the composite rewards
**out-of-distribution density survival** at the heavier-weighted dense densities
(0.08–0.16). This reframes d09's job: not an in-distribution bump, but a
mechanism that survives the OOD shift to denser forests.

Immutables that bound every d09 proposal (project.yaml + program.md §5):
LIDAR-only perception (no depth/camera), **frozen locomotion**, **immutable
`(512,256,128)` core MLP** (auxiliary modules around it are free, §12.8),
`Go1NavigationForestEnvV5`, 30 m room, train δ=0.04, no curriculum.

## Distinctness constraint vs sibling d08

d08 is the OTHER totally-new stream and has already committed its batch-1
direction (read from `websearches/d08/batch_1/report.md` "For the brainstormer"):
a **contrastive density-invariance auxiliary loss** wrapping the frozen core,
with a **reserved later-batch mechanism B** = a PointConv/KDE **density-reweighted
encoder**. d08 therefore **owns the density-invariance representation territory**
(both the contrastive loss and the density-reweighted encoder). d09 must pick a
**distinct** §12.6 territory and must NOT re-attack density-invariant encoding.

## Relevant prior websearch reports

A prior d09 batch-1 attempt died before persisting a report; its iteration files
(now removed for a clean restart) had converged on a *density-invariant /
canonicalized LIDAR encoding* — which **overlaps d08's owned territory** and is
therefore explicitly being avoided this run. No usable d09 report from a prior
batch (this is batch 1).

## Candidate distinct territories (program.md §12.6)

Territories d09 may take that do NOT collide with d08's density-invariance pick:
world models (DreamerV3 family), transformer / recurrent policy backbone,
generative obstacle prediction as an auxiliary task, and the project-specific
**episode-50 / perceptual-symmetry decision-stability** thread (program.md §13.6:
"decision stability under perceptual symmetry" is a live, solved-but-instrumented
question — temporal commitment under symmetric left/right ambiguity in dense
forests). All must be auxiliary modules around the frozen core MLP.

## Known open questions

1. Which distinct territory has the cleanest **falsifiable mechanistic story**
   for OOD density survival (not just added capacity)?
2. Does a temporal/predictive auxiliary (obstacle prediction, world-model latent,
   sequence backbone) buy genuine OOD competence, or just coverage that masks it
   (the grokking / "powerful-autoencoder pitfall" concern raised in d09's prior run)?
3. Can the chosen mechanism be isolated as a single-variable A/B vs the
   LIDAR-Attention baseline under the immutable single-density / no-curriculum
   control?
