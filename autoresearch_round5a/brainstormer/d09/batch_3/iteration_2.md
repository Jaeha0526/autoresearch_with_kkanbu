# Iteration 2 — Stream `d09`, Batch 3

## Prompt to kkanbu
(verbatim — neutral completion request for the truncated turn-1 answer; NOT a leading hint)

Your previous answer was cut off mid-sentence at "if the lift is uniform across all". Please COMPLETE it. Re-state in full (no need to repeat category/motivation/concrete config, which were complete):

- expected outcome (finish the sentence and the thought: which metric should move, by how much vs the d09 OFF baseline 77.6, and why; what the OOD-concentrated / density-discriminative signal is, and what pattern would mean window-slide / capacity reshuffle rather than a real safety circuit)
- expected_falsification (one complete sentence in the form: 'Hypothesis H about stream d09 is FALSIFIED if metric M does not move by Δ' — encode the OOD δ0.16-braking-restored ≥ a stated threshold, composite beats 77.6, and the no-δ0.12-giveback / OOD-concentration requirement)

## kkanbu response (verbatim)

Expected outcome — finishing the thought: the lift must be OOD-concentrated, not uniform. If the gain is uniform across all densities, that's exactly the window-slide / capacity-reshuffle signature I distrust, not a real safety circuit. The metric I want to move is δ0.16 success: it should rise ≥+4pp vs the d09 OFF baseline (77.6 composite), restoring the reactive braking-commitment at the densest, most OOD band — that's the density-discriminative signal, because a genuine safety circuit reasserts close-range braking precisely where clutter forces the conflict, and leaves the already-easy low-density bands alone. The composite should clear 77.6, but only on the strength of the OOD tail, with δ0.12 holding rather than getting traded back. The diagnostic that separates a real circuit from a reshuffle: if δ0.16 rises only by giving back δ0.12 (the weight-2.5-vs-2.0 cancellation I saw in the entropy window-slide), or if the lift smears evenly across δ0.01–0.08, that's capacity moving around, not invariance — the same coverage-vs-generalization worry I hold from Chollet. I want the gain located in the OOD band, mechanistically, or it isn't a result I'd believe.

Expected falsification — one sentence: The hypothesis that stream d09's geometry-gated braking-commitment term induces a genuine density-invariant safety circuit is FALSIFIED if δ0.16 success does not rise ≥+4pp with close-range braking restored AND the composite does not beat 77.6 driven by that OOD tail — equivalently, it is falsified if any δ0.16 gain is bought by a δ0.12 giveback or if the lift is not OOD-concentrated (i.e. it smears uniformly across δ0.01–0.08), since either pattern means window-slide / capacity reshuffle rather than a real safety circuit.

## Immutables self-check (§4.5) — run on the full config (iter-1 concrete config + iter-2 outcome/falsifier)
Positive evidence per program.md §5 immutable:
1. Perception LIDAR only: the safety-value head reads the frozen-core penultimate (fed by the V5 75D obs = base + 64-beam LIDAR + action history) plus a raw LIDAR clearance summary; no depth/camera/RGB feature is introduced — OK.
2. Locomotion frozen: this is a BC velocity student (3D velocity command); the joint-controller checkpoint is untouched, no gradient path into it — OK.
3. Environment fundamentals fixed: trains on the existing V5 demos; no change to physics, the 30×30 m room, or obstacle-generation logic — OK.
4. Evaluation pipeline fixed: the falsifier reads δ0.16 success + the weighted composite from the standard six-density sweep; no eval-pipeline change requested — OK.
5. Training-data scale fixed: reuses the existing ~10k-scale mixed demo set (incl. collision trajectories already present per the websearch/offline_rl precedent); CCBF-style labeling is a re-use of the SAME demos, no 10× scale-up — OK.
6. Core MLP (512,256,128) immutable: the safety-value head is fed a STOP-GRADIENT detached copy of the penultimate and has its own free dimensionality (§12.8), so value-learning never reshapes the trunk; the core MLP hidden sizes are unchanged — OK. (The value-GRADIENT shaping term deliberately flows into the policy output — that is an added LOSS, legal for a d09 discovery slot per §5 "What CAN be changed" and §12.8; the "no new losses" negation is a d10/d11-only rule, not a §5 immutable. Core-MLP SIZE is untouched.)
7. Env = Go1NavigationForestEnvV5: the d09 OFF recipe and its eval config are V5; no V3/new variant — OK.
8. No curriculum: training is at the fixed δ=0.04 demo density with no density/room/reward schedule across steps; the phasic update split and the danger-shell γ are optimization-side / fixed constants, not a training-distribution ramp — OK.

All 8 clear → break.

## Status
- Slot covered: yes
- Skipped this turn (with reason): no
- Reopen candidates resolved: n/a (none in this stream)
- Extra context kkanbu requested: none
- Immutables self-check: PASS — all 8 §5 immutables respected
