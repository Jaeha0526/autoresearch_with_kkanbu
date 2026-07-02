# Iteration 2 — Stream `d07`, Batch 3

## Prompt to kkanbu
(verbatim)

Your previous answer was cut off right at the `anchor_reference` field. Please give ONLY the anchor_reference now: a list of 1 or 2 paradigm stream names from {pure_rl, privileged_rl, offline_rl, pil_control, pil_trajectory} whose anchors this experiment's lineage derives from. (Context: the d07 champion this filter wraps is the privileged-teacher → LIDAR-student DAgger distillation, whose own anchor_reference was [privileged_rl]=85.83; the interesting-threshold for the slot will be max(referenced anchor means).) Reply with just the list and one sentence of justification.

## kkanbu response
(verbatim)

anchor_reference = [privileged_rl]. The whole lineage is the privileged-teacher → LIDAR-student distillation, and privileged_rl=85.83 is both the teacher's paradigm and the sharp OOD-cliff case the hybrid is built to close — so it's the only honest bar; adding pil_control would just dilute the threshold with a stream this experiment doesn't actually derive from.

⚑ Flagged for review (graph: 0.60, llm: 0.42): The relevant entries are low-confidence (conf=0.30) passive observations of prior answers in this exact research thread, not core values. I'm extrapolating the single-anchor choice from the stated lineage facts (champion's own anchor was [privileged_rl]) and from the person's general preference for compact, non-diluted invariants rather than from any high-confidence preference about anchor_reference conventions.

(graph confidence 0.605; llm_confidence 0.42; flagged=true — the flag is meta-uncertainty about anchor-convention preference, not about the proposal substance; the choice is consistent with the champion d07-B1's own anchor_reference=[privileged_rl].)

## §4.5 Immutables self-check (run on the iteration-1 concrete config)
The proposal is an INFERENCE-TIME output filter on the frozen champion student (zero retraining, byte-identical policy weights), which makes most immutables vacuously satisfied. Positive evidence per item:
1. Perception LIDAR only: the gate computes closing speed and inverse-TTC from the existing 64-beam LIDAR ranges + the policy's own emitted (v_x,v_y); no depth/camera/RGB feature added — OK.
2. Locomotion frozen: filter clamps the 3D velocity COMMAND emitted to the frozen loco controller; no gradients into and no fine-tuning of the joint-controller checkpoint — OK.
3. Environment fundamentals fixed: no change to physics, the 30×30 m room, or obstacle generation — eval scenes untouched — OK.
4. Evaluation pipeline fixed: scored on the standard six-density sweep {0.01..0.16} with the fixed composite weighting; only target density varies; fall-rate is logged as an additional metric, not a change to the pipeline — OK.
5. Training-data scale fixed: NO training occurs (inference-time filter); the frozen champion was distilled on the existing ~10k-scale δ=0.04 demos; no scale-up — OK.
6. Core MLP (512,256,128) immutable: the policy weights are byte-identical; the filter is a post-hoc wrapper on the network OUTPUT, an auxiliary module around the core, not a change to hidden sizes — OK.
7. Env = Go1NavigationForestEnvV5: unchanged; champion was trained/eval'd on V5 — OK.
8. No curriculum: no training at all, so no training-time density/room/reward schedule exists to vary; the frozen champion's δ=0.04 queries are fixed; τ is an inference-time filter scalar swept ACROSS RUNS (a hyperparameter sweep), not ramped within a run — OK.

All 8 clear → proceed to break (no neutral immutables iteration required).

## Status
- Slot covered: yes (proposal complete incl. anchor_reference)
- Skipped this turn (with reason): no
- Reopen candidates resolved: n/a (none in this stream)
- Extra context kkanbu requested: none
