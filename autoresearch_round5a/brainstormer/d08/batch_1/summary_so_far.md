# Summary So Far — Brainstormer, Stream `d08`, Batch 1

Stream `d08` is a **new / totally-new-idea** stream (project.yaml `streams[*]`, class `new`,
specificity `totally_new_idea`), **anchorless by construction** (program.md §12.6: d08-d09 slots
set `card.anchor_reference = null`; the bar is the card's `expected_falsification` clause). This is
batch 1 — there is no human-seeded batch 0 for d08 (`experiment_cards/d08/` does not exist) and no
stream anchor JSON (`state/anchors/` holds only the 5 paradigm streams). So there is no prior recipe
to mutate; this batch designs from paradigm priors + the d08 websearch.

## 1. This stream-batch's websearch findings
Source: `autoresearch_round5a/websearches/d08/batch_1/report.md` (+ iterations 1-3).
- kkanbu (in the websearch consult) **committed the slot territory**: a **contrastive
  density-invariance auxiliary loss ("mechanism A")** wrapping the **frozen (512,256,128) core MLP**
  — architecture untouched. It closes the train-δ=0.04 → test-δ=0.16 OOD gap by a *learned invariant
  baked into the representation*, NOT by data coverage. (report.md "kkanbu's territory pick";
  iteration_3.md verbatim ENOUGH.)
- **Positive-pair recipe is cheap and curriculum-free**: positives = the δ=0.04 training scene vs a
  **stochastically decimated/duplicated obstacle (or LIDAR-return) view of the SAME scene**.
  Manufactured by subsampling the fixed δ=0.04 set (DepthContrast / PointContrast / Poisson-disk
  decimation precedent — report.md Turn 2, Term 2). This is augmentation of a single scene, not a
  training-distribution shift.
- **De-risked in control**: contrastive-invariance auxiliary losses already work in RL/control
  (Contrastive-RL, ADAT, C2RL — report.md Turn 2, Term 1). Not an untested transfer from point-cloud
  registration.
- **Critical design caveat flagged by websearch**: forest "density" is obstacle COUNT, not raw 3D
  point density — the decimation analog must operate on **obstacles / LIDAR beam returns**, not a raw
  point cloud (report.md "For the brainstormer", bullet 3). The brainstormer must have kkanbu specify
  exactly what gets decimated.
- **Deferred (do NOT stack now)**: mechanism B (PointConv/KDE density-reweighted encoder) reserved
  for its own clean single-variable slot — A+B would confound two interventions (iteration_3.md (i)).

## 2. Project conventions for this stream
Verbatim from program.md §12.6 (d06–d09 / d08–d09 portion):
- "**d08–d09**: totally new ideas outside the 5 paradigm streams. Candidate territories: world models
  (DreamerV3 family), transformer policy backbones, generative obstacle prediction as auxiliary task,
  episode-50 universal-failure mitigations."
- "d08-d09 slots are **anchorless** (`card.anchor_reference = null`); the bar is the card's
  `expected_falsification` clause, not a paradigm anchor."
- "The mechanical cratered gate of §4.4 governs seed-2+3 launch — including the 'hypothesis falsified
  at single-seed level' clause that lets a paradigm-discovery slot stop at seed 1 without ad-hoc
  orchestrator discretion." (i.e., **single-seed feasibility is acceptable** for d08.)
Verbatim from program.md §12.8 (architecture conventions, relevant to the proposed baseline):
- "**PointNet** (set view): permutation-invariant; density-invariant by construction." /
  "**Attention** (LIDAR-Attention): empirically strongest baseline at narrow density gaps; relies on
  learned bias rather than structural invariance." (The proposed falsifier pits the invariance
  auxiliary against this learned-bias LIDAR-Attention baseline.)

## 3. Within-stream prior cards (R5)
None. `experiment_cards/d08/` does not exist; this is the stream's first slot. No `state/anchors/d08.json`.

## 4. Cross-stream R5 cards relevant to this stream
None populated yet — no other stream has a completed card whose part 7 references d08 (the
`experiment_cards/` tree has no d08-relevant cross-references at brainstorm time; streams run in
parallel per ADR 0012, so batch-1 designs blind to siblings per §12.6).

## 5. Reopen candidates in this stream
None (no prior d08 batch).

## 6. What is UNKNOWN (the questions kkanbu's proposal must pin down)
1. **What exactly gets decimated to form the positive view?** Forest density = obstacle COUNT, so the
   positive must be a count-perturbed view of the SAME δ=0.04 scene. Must specify: decimate obstacles
   then re-raycast LIDAR, or decimate/duplicate LIDAR beam returns directly? And the perturbation
   magnitude / distribution (Poisson-disk? random drop fraction?).
2. **Where does the auxiliary loss attach** so the (512,256,128) core MLP stays bit-for-bit immutable
   (§5)? The contrastive head must live in an auxiliary module around the core, not alter core widths.
3. **On which paradigm's training does the auxiliary ride?** (e.g., a LIDAR-Attention BC/PIL-control
   student, or an RL student) — and is the LIDAR-Attention baseline (the comparison arm) the
   same training paradigm minus the auxiliary?
4. **The expected_falsification clause** — since d08 is anchorless, this clause IS the bar. It must
   name the metric (OOD-weighted 6-density composite), the comparison (vs LIDAR-Attention baseline),
   and the Δ / CI condition crisply.
5. **Single-seed staging**: does seed-1 alone suffice to falsify the discovery hypothesis (§12.6 /
   §4.4)?
