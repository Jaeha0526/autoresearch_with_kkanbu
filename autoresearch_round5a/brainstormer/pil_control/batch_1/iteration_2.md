# Iteration 2 — Stream `pil_control`, Batch 1

(Same session `e01917ec-34cc-4928-8504-7972474764e5`, learn=False, profile
`scientist`. This turn ONLY completes the schema fields the turn-1 token cap cut
off — it introduces no change to the turn-1 proposal. Not a new proposal; the
slot was already covered in iteration_1.)

## Prompt to kkanbu
Your previous answer was cut off mid-sentence ("...if the mechan"). Please complete the response by providing exactly these remaining schema fields, and nothing that changes the proposal already given (DART-style per-feature Gaussian input-noise augmentation, σ_rel=0.10, single mutation off B0, 66D/k=0, LIDAR encoder fixed, 3 seeds):

1. Finish the expected-outcome sentence (the composite estimate).
2. expected_falsification: one sentence of the form 'Hypothesis H about stream pil_control is FALSIFIED if metric M does not move by Δ'.
3. anchor_reference: confirm the value (this is a paradigm stream).

## kkanbu response
(graph-confidence 0.793; llm_confidence 0.70; flagged=false; turn 2.)

1. Expected outcome: the composite_weighted should move up off the pil_control anchor of 78.72 toward roughly 80–81 — a modest +1.5 to +2.5 — driven almost entirely by the OOD-tail densities the weighting leans on, because if the mechanism is genuinely smoothing the input manifold rather than just memorizing, the per-feature Gaussian noise at σ_rel=0.10 should buy density-invariance at the high-density tail without costing in-distribution competence; anything larger than that I'd distrust as overreach from a single mutation.

2. expected_falsification: 'The hypothesis that DART-style per-feature input-noise augmentation (σ_rel=0.10) induces a density-invariant rather than density-memorized LIDAR circuit on stream pil_control is FALSIFIED if the OOD-tail composite_weighted does not move by at least +1.0 above the pil_control anchor across the 3 seeds.'

3. anchor_reference: confirmed — [pil_control], value 78.72, provisional:false. That's the right and only bar here; this is a single-axis mutation off the pil_control B0, so the paradigm stream it derives from is the honest comparator, and I won't borrow privileged_rl's higher number to flatter the result.

## Brainstormer note on anchor_reference (ADR 0009 field-policy, not a proposal change)
Per ADR 0009 the `anchor_reference` FIELD value for a paradigm stream is `null`
(a paradigm-stream slot is scored against its own `state/anchors/{stream}.json`,
not an external reference). kkanbu's "[pil_control], 78.72" is exactly that own-anchor
comparator, i.e. it agrees with the `null` field-policy — it explicitly declined to
borrow another stream's number. Report records `null` (paradigm stream) and notes
kkanbu confirmed pil_control's own 78.72 as the comparator.

## Status
- Slot covered: yes
- Skipped this turn (with reason): no
- Reopen candidates resolved: n/a (none existed)
- Extra context kkanbu requested: none

## Immutables self-check (§4.5 — run on the proposed config; positive evidence per item)
1. LIDAR only: noise perturbs the existing 66D obs (2 base + 64 LIDAR); no depth/camera/RGB feature added — OK.
2. Locomotion frozen: offline BC updates only the student policy; no gradients into the loco checkpoint — OK.
3. Env fundamentals fixed: augmentation acts on dataset inputs, not env physics/room/obstacle logic — OK.
4. Eval pipeline fixed: standard six-density sweep, fixed composite weighting; only training changes — OK.
5. Data scale fixed: augments the fixed v5_clean.hdf5[:, :66], no re-collection, no 10× scale-up — OK.
6. Core MLP (512,256,128): held verbatim per config — OK.
7. Env = V5: B0 and eval use Go1NavigationForestEnvV5 — OK.
8. No curriculum: σ_rel=0.10 constant across all training steps; no obstacle-density schedule, δ training distribution untouched; input-noise is a fixed regularizer, not a density curriculum — OK.
All 8 clear → loop broken.
