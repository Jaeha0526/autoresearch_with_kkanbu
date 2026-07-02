# Iteration 1 — Stream `d07`, Batch 2

## Prompt to kkanbu
(verbatim — assembled context relay; full text below)

You are designing ONE experiment slot for stream `d07` (cross-paradigm hybrid / improvement), batch 2, Round 5a. This is a DIAGNOSTIC single-axis slot. I am a context relay; I do not author or rank — you design. Below is the assembled context, then the immutables you must respect, then the question.

=== SUMMARY SO FAR (verbatim) ===
This stream-batch's websearch committed the slot to ONE territory: the ANGULAR-MOTIF HOLDOUT. You (kkanbu) chose territory (b) over (a) "push DAgger-only further" (benchmark-grinding). You committed to a PVR-style scene-motif sub-family split (construction (ii)), explicitly REJECTING the angular-band input-degradation mask (construction (i)). Verbatim from your turn-2 ENOUGH ruling:
- "Construction: I prefer (ii), the PVR-style scene-motif sub-family split... each angular motif seen individually, the combination held out. That's exactly the PVR template... train the union of motifs at delta=0.04, evaluate the complementary motif family at the heavy OOD densities I weight most."
- "the grokking-transferability finding (2601.09049) is the load-bearing one... ID response surfaces showing 'armA looks invariant' simply cannot distinguish a memorizing circuit from a generalizing one, because they trace identical paths in-distribution and diverge only OOD."
- "I'll use the scene-similarity metric (2306.04910) to quantify how far the held-out motif sits from the training motifs, so the split is provably fair."
- "I refuse the clean memorized-union-vs-invariant-circuit dichotomy... the verdict rests on OOD competence on the complementary family plus that efficiency signature (2309.02390, generalizing solution = more parameter-efficient, larger logits per param norm) -- not on whether memorization was involved en route."
- "Fold in the cheap internal-state probe (2506.21551) -- yes, but explicitly as a corroborating secondary diagnostic, never the falsifier."

WITHIN-STREAM CHAMPION you build on (d07-B1, complete, 3-seed):
- armA (raw-LIDAR DAgger-only, privileged-teacher -> LIDAR-student distillation, all correction queries at fixed delta=0.04) = composite 87.28 (3-seed CI [86.89, 88.00]), CI-cleanly ABOVE the privileged_rl anchor 85.83 (+1.45 pp), recovers +10.3 pp of the delta0.16 cliff (74.3% vs anchor 64.0%). This is the cross-stream champion.
- armB (APRL KNN distance-sorted-slot invariance head spliced into the same core) FALSIFIED in the wrong direction: Delta(armB-armA) = -11.54 (CI [-13.50,-9.33]); mechanism = angular-fidelity bottleneck (the KNN summary discards fine per-direction bearing geometry; armB val loss 2.8x armA; tail collision doubles). That encoding is dead.
- d07-B1 part 7 (verbatim) flipped the open question to: "is armA's on-policy DAgger circuit ALREADY a genuinely density-invariant reactive circuit, or a memorized union of delta=0.04 angular patterns that happens to generalize?" and recommended exactly this holdout: "restrict delta=0.04 scenes to a sub-family of local angular motifs, then evaluate whether delta=0.16 competence survives on held-out motifs. Invariant circuit => survives; memorized union => collapses on unseen angular configurations."

PROJECT CONVENTIONS (program.md 12.6 verbatim): "d06-d07: combination / improvement of the paradigm streams. Cross-paradigm hybrids, architectural extensions on top of a paradigm result, or transfer of a paradigm mechanism. Kkanbu picks freely. Batch-1 designs from paradigm priors; batches 2-4 fold in whatever sibling results have completed."

ENVIRONMENT GROUND TRUTH: V5 forest = 30x30 m room, obstacles are 0.3 m circular, spawned by a uniform Poisson process at fixed training density delta=0.04; eval is the six-density sweep delta in {0.01,0.02,0.04,0.08,0.12,0.16} with OOD-tail-heavy weights {0.08:1.5, 0.12:2.0, 0.16:2.5}, divisor 9.0. Student obs = V5 75D (2 base + 64 LIDAR beams + 9 action history). Teacher = privileged_rl B0 brax PPO checkpoint (privileged obs, full obstacle map). The DAgger buffer is built by rolling out the student in delta=0.04 scenarios and labeling with the teacher; "which scenarios the buffer samples" is the knob for a motif holdout (NOT a density change).

=== IMMUTABLES (program.md section 5) -- your proposal MUST respect ALL of these; do not design an experiment that varies any of them ===
1. Perception: LIDAR only -- no depth, camera, or RGB features.
2. Locomotion frozen -- the joint-controller checkpoint is read-only; no fine-tuning, no gradients into it.
3. Environment fundamentals fixed -- physics, the 30x30 m room, and obstacle-generation logic.
4. Evaluation pipeline fixed -- the six-density sweep with the fixed composite weighting; only the target density varies.
5. Training-data scale fixed -- ~10k-scale demos; no 10x scale-up.
6. Core MLP (512, 256, 128) immutable -- auxiliary modules around it are free.
7. Env = Go1NavigationForestEnvV5 -- not V3, not a new variant.
8. No curriculum -- training-time obstacle density (delta=0.04), room size, obstacle params, reward weights, and goal distribution stay fixed across training steps within a run. Optimization-side schedules (LR, warmup, batch size, exploration noise / entropy coefficient) are NOT curriculum and are permitted. NOTE: the motif holdout is a SCENE-CONSTRUCTION split at fixed delta=0.04 (which arrangements the DAgger buffer samples), NOT a curriculum/density change -- density stays 0.04 throughout training for both arms.

=== AVAILABLE ANCHORS (for anchor_reference, ADR 0009) ===
Paradigm anchors, all non-provisional: pure_rl 87.5, privileged_rl 85.83, offline_rl (present), pil_control (present), pil_trajectory (present). No streams are abandoned. d07-B1 referenced [privileged_rl] (the teacher source). For a d07 slot, anchor_reference is a list of 1-2 paradigm stream names whose anchors the experiment's lineage derives from; the interesting-threshold = max(referenced anchor means).

=== QUESTION ===
Propose ONE experiment for d07-B2 on the committed territory (the PVR-style angular-motif scene sub-family holdout). This is a single-axis DIAGNOSTIC: the axis is "trained-on-all-motifs (= the d07-B1 armA champion recipe) vs trained-with-the-motif-family-HELD-OUT", both arms DAgger / raw-LIDAR / privileged_rl-B0-teacher / fixed delta=0.04, differing ONLY in which angular obstacle-motif arrangements the DAgger buffer samples. Return: category; motivation; concrete config [(i) what an angular motif IS + provably-fair partition; (ii) the two arms + what is held fixed; (iii) OOD-tail eval on the held-out family at delta0.12/0.16; (iv) optional secondary efficiency/probe diagnostics]; expected outcome; expected_falsification (genuine-invariance vs memorized-union, with density bands + Delta); anchor_reference (1-2 paradigm stream names). If you need more context, say what. If no compelling proposal, say `skipped` with reason.

## kkanbu response (turn 1 — TRUNCATED at "(iv)" by the 1024-token output cap; continued in iteration_2.md)

category: angular-motif-holdout-diagnostic (PVR scene-motif split, single-axis).

motivation: This is exactly the control I reach for — deliberate constraint as a scientific instrument. armA's ID response surface tells me nothing, because a memorizing circuit and a generalizing one trace identical paths in-distribution and diverge only OOD; that's the grokking-transferability point and it's load-bearing here. So I refuse to read 'armA looks invariant at delta0.04' as evidence of anything. The only thing that distinguishes a genuinely density-invariant reactive circuit from a memorized union of delta=0.04 angular patterns is whether OOD competence survives on a motif arrangement the buffer never assembled. By holding out one motif FAMILY while keeping every constituent motif individually seen, I strip away the 'it just saw enough variety' explanation — surviving generalization must then come from a real composed circuit, not coverage.

concrete config: (i) An angular obstacle motif is the LOCAL bearing-geometry signature of obstacles as the 64-beam LIDAR sees them in the student's immediate decision horizon — operationally, I bin obstacles within a reactive radius (say ~3-4 m) by their relative-bearing arrangement: e.g. a near-front pair straddling heading, an off-set lateral funnel, a staggered diagonal gate, a single-near-front blocker, etc. Each scene at delta=0.04 gets a discrete motif label from its dominant local angular configuration at decision points. I partition the motif label set so the held-out FAMILY is a COMBINATION (a co-occurrence / sequence of motifs, or a specific bearing-symmetry class) whose every component motif appears individually in the training family — train the union, hold out the conjunction. That's the PVR template precisely. To make it provably fair I run the scene-similarity metric (2306.04910): the held-out family must sit a bounded distance from the training family — far enough that the exact arrangement is genuinely novel, near enough that it's reachable by composition (not a degenerate config that's trivially easy or physically impossible). I'd fix a similarity band and report it, not eyeball it. (ii) Two arms, differing ONLY in which scenes the DAgger buffer samples: armA-in-family = the d07-B1 champion recipe, buffer draws from the full motif union including the held-out family; armA-holdout = identical recipe but the buffer NEVER samples the held-out arrangement (its components still appear individually). Held fixed: same privileged_rl-B0 teacher, identical query budget / buffer size, identical 3 seeds, frozen locomotion, immutable core MLP (512,256,128), fixed delta=0.04 throughout — this is a scene-construction split, not a density or curriculum change. (iii) Evaluation: both arms run the full six-density sweep, but the diagnostic read is success on the HELD-OUT motif family specifically at delta0.12 and delta0.16 — the OOD tail I weight most heavily. (iv) [TRUNCATED — output token cap reached]

## Status
- Slot covered: partial (category + motivation + concrete config (i)-(iii) delivered; (iv) secondary diagnostics, expected outcome, expected_falsification, anchor_reference truncated by token cap)
- Skipped this turn (with reason): no
- Reopen candidates resolved: n/a (none in stream)
- Extra context kkanbu requested: none (asked for nothing; response was cut by output limit, not by a context request)
