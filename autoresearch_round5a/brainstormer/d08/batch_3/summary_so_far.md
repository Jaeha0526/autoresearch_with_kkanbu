# Summary So Far — Brainstormer, Stream `d08`, Batch 3

Stream `d08` is a **paradigm-DISCOVERY** stream (`class: new`, `totally_new_idea`),
**ANCHORLESS** by construction (`card.anchor_reference = null`, program.md §12.6 / §7).
The bar is the card's own two-sided `expected_falsification` clause, not a paradigm
anchor. d08's running thesis across B1→B2 is the "invariance-by-training-objective (IBC/
contrastive aux) rather than by data coverage" line.

## 1. This stream-batch's websearch findings
(`autoresearch_round5a/websearches/d08/batch_3/report.md`, 3 convergent hits)
- **The gain-conditioned/response-matched contrastive arm kkanbu named for B3 IS a
  named, benchmarked precedent — Policy Similarity Embeddings (PSE/PSM, Agarwal et al.
  ICLR 2021)**: positives keyed on ACTION/behavioral similarity ("do these states demand
  the same braking response?"), not on input value. A variant of a published baseline,
  not a novelty — position it as such (report §"For the brainstormer").
- **B2's gain-flattening failure has a named mechanistic principle + published fix
  (Peng et al. 2026, "What to Ignore, What to React")**: a pure invariance objective is
  SILENT on what should change → it suppresses task-relevant sensitivity. Remedy = pair
  invariance (on nuisance far-density) with an explicit SENSITIVITY objective (force the
  policy to CHANGE under clearance-altering perturbations) and/or per-dim selective
  masking. This is exactly the "invariant in input, sensitive in mapping" object.
- **Drop probe-R²/BC-val checkpoint selection — KNOWN result (robomimic, Mandlekar et al.
  2021)**: val-loss/last-ckpt underperforms rollout-selected best by 10–100%. Select on
  CLOSED-LOOP rollout success (or the clearance→command Jacobian probe). This confound-fix
  is orthogonal to any aux redesign and should ship regardless.
- **The websearch explicitly does NOT force a branch of the fork.** Both threads have
  support: (ii) gain-conditioned aux is now literature-well-posed; (i) pivot-off-aux to
  the d07 DAgger route (~9 pp ahead) remains the honest fallback.

## 2. Project conventions for this stream (program.md §12.6 verbatim)
- "**d08–d09**: totally new ideas outside the 5 paradigm streams. Candidate territories:
  world models (DreamerV3 family), transformer policy backbones, generative obstacle
  prediction as auxiliary task, episode-50 universal-failure mitigations."
- "d08-d09 slots are **anchorless** (`card.anchor_reference = null`); the bar is the
  card's `expected_falsification` clause, not a paradigm anchor."
- "The mechanical cratered gate of §4.4 governs seed-2+3 launch — including the
  'hypothesis falsified at single-seed level' clause that lets a paradigm-discovery slot
  stop at seed 1 without ad-hoc orchestrator discretion." (`seed_protocol.paradigm_discovery_streams: [d08, d09]`)
- program.md §12.8 (architecture, applies across paradigms): "only auxiliary modules
  around the immutable core MLP are free"; LIDAR-Attention = "empirically strongest
  baseline at narrow density gaps; relies on learned bias rather than structural invariance."

## 3. Within-stream prior cards (R5)
- **d08-B1** (`experiment_cards/d08/batch_1/B1.json`, complete, single-seed falsified):
  InfoNCE contrastive aux above frozen core on LIDAR-Attention BC student; positives =
  re-raycast LIDAR of a count-perturbed (uniform[0,0.5] drop/add) copy of the SAME δ=0.04
  scene. **VERDICT: FALSIFIED** — aux composite 34.22 vs no-aux 83.06 (−48.8 pp),
  collision-dominated, GLOBAL (already −30 pp at δ=0.01). Mechanism: count-perturbation
  moves nearest clearance by 0.33 m, so "invariance to count" entailed "invariance to
  clearance"; probe R² on nearest-obstacle-dist collapsed 0.417→0.018; braking law
  INVERTED (peak vx at min clearance). BC fit itself was fine (val loss ~identical).
- **d08-B2** (`experiment_cards/d08/batch_2/B2.json`, complete, single-seed falsified):
  Re-enabled InfoNCE but perturbed ONLY obstacles OUTSIDE the k-nearest set
  (Δclearance→0 BY CONSTRUCTION, build-verified mean|Δclearance| = 0.000000 m). 3 aux-arms
  {none / clearance-preserving / B1 count} × 2 selectors {bc_val / clearance-probe}.
  **VERDICT: FALSIFIED** — clearance-aux 51.67 vs no-aux 83.56 (−31.9 pp); probe R²
  collapsed 0.411→0.121 ANYWAY despite Δclearance=0. Mechanism (the load-bearing finding):
  InfoNCE preserved WHAT clearance is (RBF R² ~0.79, flat — info intact) but destroyed HOW
  clearance MODULATES the command (the "slow-down-and-turn-more-as-clutter-rises" reflex).
  **The failure is in the input→action MAPPING, not the representation.** Aux arms
  ACCELERATE into clutter, take straighter paths, lower vyaw jitter. Selector metric
  (clearance-probe) ANTI-selected (none/clearance both worse under it).
- Stream anchor JSON: none (anchorless; no `state/anchors/d08.json`).

## 4. Cross-stream R5 cards relevant to this stream
- **d07 DAgger champion line** (surfaced by the orchestrator + B2 part 7): d07-B1
  privileged-teacher→LIDAR-student DAgger distillation is the cross-stream champion the
  fork's thread (i) would pivot toward; the orchestrator reports the d07 champion line at
  **~92.43** composite (later batches B2–B4 refine/frozen-wrap it), ~9 pp ahead of d08's
  best no-aux baseline (~83.5). This is the concrete "honest fallback" alternative kkanbu
  weighs against a third aux batch. (Cross-stream, surfaced only because B2 part 7 names it
  and it defines the opportunity cost of the fork.)

## 5. Reopen candidates in this stream
- none. (B1 `reopen_candidate: false`; B2 `reopen_candidate: false`.)

## 6. What is UNKNOWN — the fork kkanbu must resolve this batch
The single decision: **is a THIRD aux-conditioning variant a genuine new paradigm
hypothesis worth one more d08 batch, or is the discovery conclusion already reached?**

- B2 part 7 (kkanbu's own words) sharpened the open question to thread (ii): "can a
  contrastive objective be made invariant to nuisance far-density while remaining
  SENSITIVE to the clearance→command gain — invariant in the input representation but
  explicitly NOT invariant in the mapping?" and named the exact next experiment: "a
  gain-conditioned contrastive arm where positives are matched on realized clearance→
  command response (or explicitly push apart states whose optimal braking differs) rather
  than on clearance value, against no-aux and the champion's DAgger direction, single
  seed, same two-sided falsifier."
- The websearch confirms this object is now literature-well-posed (PSE = the template;
  Peng 2026 = pair invariance with an explicit sensitivity term) — so thread (ii) is a
  well-posed, single-axis hypothesis, NOT a repeat of the falsified invariance operator.
- BUT: d08 is discovery, and TWO batches have now falsified aux-conditioning variants.
  A valid competing paradigm conclusion is **"aux-conditioning is the wrong lever for this
  task"** — itself a legitimate discovery finding — with the batch better spent on a
  different d08-flavored hypothesis (world-model, transformer backbone, generative
  obstacle prediction, episode-50 mitigation).
- kkanbu decides which. Whatever it picks, two design invariants carry over regardless:
  (a) **checkpoint selection must NOT use representation-axis metrics** (robomimic /
  Mandlekar 2021 + the B2 anti-selection burn) — select on closed-loop rollout or the
  clearance→command Jacobian; (b) the falsifier must be **two-sided** per stream
  convention (a positive gain condition AND a mechanism-intact condition).
- Also unknown for kkanbu to weigh: if thread (ii), is the sensitivity objective a
  behavior-keyed (PSE) positive-construction change, an explicit added sensitivity/anti-
  invariance loss term, or both — and is that still "auxiliary module above the frozen
  core" (§5-legal) or does it cross into the core mapping (must stay auxiliary).
