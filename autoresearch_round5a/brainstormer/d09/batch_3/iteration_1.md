# Iteration 1 — Stream `d09`, Batch 3

## Prompt to kkanbu
(verbatim — full context packet + program.md §5 immutables block + d08/d09 tailored question)

You are designing one experiment for stream `d09` (paradigm-DISCOVERY: totally new ideas outside the 5 paradigm streams), batch 3, in the round-5 quadruped-navigation autoresearch loop. d09 is ANCHORLESS — the bar is your `expected_falsification` clause, not a paradigm anchor; `anchor_reference` is `null` by construction.

Below is the full context packet (the websearch findings, project conventions, and the two prior d09 cards' mechanism results), then the immutables you must respect, then your question.

=== CONTEXT PACKET (summary_so_far.md sections 1, 2, 3, 6 verbatim) ===
[Sent verbatim: summary_so_far.md §1 websearch findings (Fork A commitment, V-OCBF/CCBF/ABS/Hsu feasibility, PPG detached-gradient guard, rejected forks), §2 project conventions (program.md §12.6, §12.8, §5 core-MLP + no-curriculum verbatim quotes), §3 within-stream prior cards (d09-B1 FALSIFIED opposite-sign capacity-theft mechanism; d09-B2 FALSIFIED downstream-filter with the δ0.16 collapsed-braking smoking gun), §6 the open design question. See summary_so_far.md for the full text.]

=== IMMUTABLES (program.md §5) — your proposal MUST respect all 8 ===
Your proposal MUST respect these program.md §5 immutables. Do not design an experiment that varies any of them:
1. Perception: LIDAR only — no depth, camera, or RGB features. (§5 "Perception modality")
2. Locomotion frozen — the joint-controller checkpoint is read-only; no fine-tuning, no gradients into it. (§5 "Locomotion layer")
3. Environment fundamentals fixed — physics, the 30×30 m room, and obstacle-generation logic. (§5 "Environment fundamentals")
4. Evaluation pipeline fixed — the six-density sweep with the fixed composite weighting; only the target density varies. (§5 "Evaluation pipeline")
5. Training-data scale fixed — ~10k-scale demos; no 10× scale-up. (§5 "Training data scale")
6. Core MLP (512, 256, 128) immutable — auxiliary modules around it are free. (§5 "Network hidden sizes")
7. Env = Go1NavigationForestEnvV5 — not V3, not a new variant. (§5 "Env")
8. No curriculum — training-time obstacle density (δ=0.04), room size, obstacle params, reward weights, and goal distribution stay fixed across training steps within a run. Optimization-side schedules (LR, warmup, batch size, exploration noise / entropy coefficient) are NOT curriculum and are permitted. (§5 "Training distribution is fixed throughout training")

=== YOUR QUESTION ===
Propose one experiment for a totally new idea outside the 5 paradigm streams. The websearch committed you to Fork A — the clearance/closing-speed safety-value auxiliary head, trained into the BC objective, PPG-style detached-gradient isolated, single-axis ON-vs-OFF A/B against the d09 OFF baseline (77.6 composite), targeting the measured smoking gun (collapsed vx-braking at the ~0.75m danger shell + halved turn-away gradient at δ0.16), with the OOD-concentrated δ0.16-braking falsifier. Single-seed feasibility is acceptable (orchestrator may not launch seeds 2+3 if seed 1 falsifies the discovery hypothesis). `anchor_reference` is null (anchorless by construction).

Return:
- category
- motivation
- concrete config (the aux value's exact formulation — reach-avoid vs CBF closing-speed value, learned from which demo subset; where the head reads from and how the gradient isolation is wired so it is genuinely B1-proof; how the value SHAPES the braking/turn law during training, i.e. the loss coupling, given the BC target itself carries the vy=0 / collapsed-brake artifact; the single ON/OFF axis; what differs from the d09 OFF baseline; any builder-free knobs)
- expected outcome (which metric should move, by how much vs the d09 OFF baseline 77.6, and why; OOD-concentrated)
- expected_falsification (one sentence: 'Hypothesis H about stream d09 is FALSIFIED if metric M does not move by Δ' — the OOD δ0.16-braking-restored clause, no δ0.12 giveback)

If you need more context, say what you need. If no compelling proposal exists, say so explicitly and propose `skipped` with reason.

## kkanbu response (verbatim, TRUNCATED at max_tokens=1024 — completed in iteration 2)

category: discovery — learned reach-avoid safety-value head, gradient-isolated, that shapes the braking/turn law from clearance rather than imitating the BC artifact.

motivation: For me this comes down to the smoking gun B2 handed us: the OOD-tail failure is upstream, in the control law — vx doesn't brake at the 0.75m shell at δ0.16 and the turn-away gradient is halved. B1 taught the hard lesson that any shared-trunk aux objective steals the avoidance gain, so the whole game here is to shape the circuit WITHOUT re-coupling into the trunk gradient. And critically, the BC target itself carries the collapsed-brake artifact, so I refuse to couple the head to imitating actions — that would just relearn the disease. The clean idea is to learn the clearance/closing-speed value where it lives, and let it shape the policy through the value GRADIENT, not through more action-imitation.

concrete config: Train a CCBF-style reach-avoid safety value V(s) on the FULL mixed demo set including the collision trajectories (the project has them — that's what CCBF needs), labeling states near collision as unsafe and successful-clearance states as safe, so V learns a smooth clearance/closing-speed surface. The head reads from a DETACHED copy of the frozen-core penultimate (stop-gradient on the input) plus the raw LIDAR clearance summary — it has its own dimensionality (free per §12.8) and NEVER writes gradient back into the (512,256,128) trunk. That is the B1-proof wiring: PPG-style phasic isolation, the trunk is literally fed sg(.) so there is no shared-trunk gradient to reallocate. The coupling to behavior is the key choice: instead of regressing the (artifact-bearing) BC action, I add a value-gradient shaping term on the policy output — penalize commanded velocity that increases closing speed when V says the margin is thin, i.e. a CBF-decrease constraint ∇V·f(s,a) ≤ -γV penalized at the policy head, applied in a separate phasic update so it never contaminates the safety value's own learning. Single ON/OFF axis: shaping term ON vs OFF (λ=0), everything else fixed at the d09 OFF recipe (LIDAR-Attention + 3-step-action-history velocity student). What differs from OFF: only the gradient-isolated safety-value head and its value-gradient shaping term. Builder-free knobs: the danger-shell γ and the safety/unsafe labeling distance threshold — pilot, no literature constant.

expected outcome: I expect movement concentrated at δ0.16 — the braking response at the 0.75m shell should partially restore (vx dropping back below ~0.9 where it currently stays ~0.95) and the turn-away gradient should steepen back toward its δ0.04 magnitude. Composite should rise modestly over 77.6, but the signal I actually care about is OOD-concentrated and density-discriminative: if the lift is uniform across all [TRUNCATED — continued in iteration_2]

## Status
- Slot covered: partial (response truncated at max_tokens; expected_outcome cut off, expected_falsification missing)
- Skipped this turn (with reason): no
- Reopen candidates resolved: n/a (none in this stream)
- Extra context kkanbu requested: none (asked nothing; was mid-answer)
