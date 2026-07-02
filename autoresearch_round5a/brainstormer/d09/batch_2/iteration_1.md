# Iteration 1 — Stream `d09`, Batch 2

## Prompt to kkanbu
(verbatim, single session b0459b02-cf8e-4e32-b571-cfd1c11a14b6, learn=False, profile scientist)

> You are designing ONE experiment slot for stream `d09` (totally-new-idea, anchorless), batch 2, of a Go1 quadruped LIDAR-navigation research program. Below is the full context packet, then the immutables you must respect, then the question.
>
> === CONTEXT PACKET (summary_so_far.md, verbatim) ===
>
> ## 1. This stream-batch's websearch findings
> - Committed territory (b): amplify/protect the COMMITTED GOAL-FOLLOWING CONTROL CIRCUIT, not another perceptual auxiliary. d09-B1's forensics showed avoidance competence lives in a high-gain committed control circuit decoupled from perceptual fidelity, so density-invariance is hunted in CONTROL, not representation.
> - PRIMARY instantiation the websearch leans to: HyRL-style hysteresis on the velocity command — a commitment module layered AROUND the immutable core MLP (512,256,128). Preferred over generic policy-inertia (PIC) because hysteresis targets the topological symmetric-left/right-around-obstacle flip-flop specifically, not blanket smoothing (Chollet "coverage masks competence" guard). Precedent: HyRL (arxiv 2204.00654); PIC (2103.02287) is the fallback lever.
> - HARD design constraint (the B1 lesson, load-bearing): no shared-trunk gradient that re-steals control gain. If the slot adds any aux objective sharing a gradient path with the control trunk, use PCGrad gradient surgery (2001.06782). DAAC separate-branch composition is the isolation precedent held in reserve (adds a confounding 2nd axis).
> - SHARP falsifier (anchorless bar): delta=0.16 OOD-tail success must improve over the d09-B1 OFF arm's 69% @ delta=0.16 by >=5 points AND the weighted composite must beat 77.6, with the gain CONCENTRATED at the OOD tail (coverage-vs-commitment control). A/B partner = the d09-B1 OFF arm.
>
> ## 2. Project conventions
> - program.md §12.6: d08-d09 are totally new ideas; ANCHORLESS (anchor_reference=null); the bar is the card's expected_falsification clause. The cratered gate of §4.4 (incl. "hypothesis falsified at single-seed level") governs seed-2+3 launch.
> - program.md §12.8: a non-default LIDAR architecture / auxiliary perception head AROUND the core is a kkanbu-available design decision (core-MLP immutability must hold).
> - program.md §13.6 (the commitment precedent): in the MAF/oscillation case study, forced forward motion "was acting as an implicit commitment mechanism, not just a smoothness prior"; the principled fix was 3-step action history so "the policy ... commits to its prior choice rather than flipping."
>
> ## 3. Within-stream prior card
> - d09-B1 (complete, single-seed seed_1; seeds 2+3 on HOLD): FALSIFIED, OPPOSITE SIGN. Added an occluded-LIDAR-occupancy-completion predictive aux head (lambda=0.2) to a LIDAR-Attention + 3-step-action-history velocity student; OFF = identical params, lambda=0. Composite ON=46.1 vs OFF=77.6 (delta=-31.5); delta=0.16 success ON=20% vs OFF=69%; OOD-tail-concentrated but NEGATIVE; collision-dominated, monotone-worsening with density.
> - Mechanism: the aux objective REALLOCATED shared-trunk control gain — inflated LIDAR pathway (gain x3, attention rank x9) while STARVING the goal-following pathway's control gain (x0.21) and lowering total control authority (x0.33). OFF clears obstacles via a HIGH-GAIN COMMITTED GOAL-VECTOR GEOMETRY circuit, NOT instantaneous LIDAR reactivity; OFF's command-change rises steeply as an obstacle looms (<1m swerve), ON stays flat -> drives into trees while "seeing" them richly.
> - Open follow-ups the card names: is this fixed-budget capacity-theft vs an optimization-path artifact? Resolver = decouple pathways (stop-gradient into the control trunk, or a capacity-matched parallel/separate branch) so a secondary objective can't steal control gain.
> - d09 anchor: none (anchorless).
>
> ## 4. Cross-stream context (light)
> - d07-B1 (seed-1): an APRL invariance HEAD hurts via an angular-fidelity bottleneck; the delta=0.16 weak spot is an on-policy reactive-fidelity/control problem, not a perception or temporal-credit problem.
> - d11 (seed-1): horizon-shorten = myopia, NOT the delta=0.16 fix — blanket temporal tweaks don't recover the OOD tail.
>
> ## 5. Reopen candidates
> none.
>
> ## 6. UNKNOWN (the question for this slot)
> d09-B1 proved the density-invariant competence lives in a high-gain committed goal-following control circuit, and that a shared-trunk secondary objective starves that circuit. UNKNOWN: can a commitment/decision-stability module — layered AROUND the immutable core MLP, without re-stealing control gain — AMPLIFY that committed circuit enough to recover (and beat) the OOD tail it currently loses to collisions? Sub-unknowns: (1) where the lever sits (post-hoc module on the velocity command, no gradient into the core, vs an added objective needing PCGrad); (2) what is committed (the topological left/right flip-flop via hysteresis on heading/lateral-velocity sign, vs blanket command smoothing — the latter rejected by the coverage-masks-competence guard); (3) single-axis A/B vs the EXACT d09-B1 OFF baseline; (4) gain must concentrate at the OOD tail (delta=0.08-0.16).
>
> === IMMUTABLES (program.md §5 — your proposal MUST respect these; do not vary any) ===
> Your proposal MUST respect these program.md §5 immutables. Do not design an experiment that varies any of them:
> 1. Perception: LIDAR only — no depth, camera, or RGB features.
> 2. Locomotion frozen — the joint-controller checkpoint is read-only; no fine-tuning, no gradients into it.
> 3. Environment fundamentals fixed — physics, the 30x30 m room, and obstacle-generation logic.
> 4. Evaluation pipeline fixed — the six-density sweep with the fixed composite weighting; only the target density varies.
> 5. Training-data scale fixed — ~10k-scale demos; no 10x scale-up.
> 6. Core MLP (512, 256, 128) immutable — auxiliary modules around it are free.
> 7. Env = Go1NavigationForestEnvV5 — not V3, not a new variant.
> 8. No curriculum — training-time obstacle density (delta=0.04), room size, obstacle params, reward weights, and goal distribution stay fixed across training steps within a run. Optimization-side schedules (LR, warmup, batch size, exploration noise / entropy coefficient) are NOT curriculum and are permitted.
>
> === QUESTION ===
> Propose one experiment for a totally new idea outside the 5 paradigm streams, on the COMMITTED territory above (amplify/protect the committed goal-following control circuit; the websearch leans to HyRL-style hysteresis on the velocity command as a commitment module layered AROUND the immutable core). Single-seed feasibility is acceptable. Return: category; motivation; concrete config (architecture: exactly where the commitment module sits relative to the frozen core MLP and whether any gradient enters the core; hyperparams; data; modifications; what differs from the d09-B1 OFF baseline — the single axis); expected outcome (which metric should move, by how much vs the d09-B1 OFF arm's composite 77.6 / 69% @ delta=0.16, and why; locus OOD tail); expected_falsification (one sentence); anchor_reference = null. If you need more context, say so. If no compelling proposal exists, propose `skipped` with reason.

## kkanbu response
(verbatim; session b0459b02-cf8e-4e32-b571-cfd1c11a14b6, turn 1, confidence 0.823, llm_confidence 0.7, flagged false. NOTE: response truncated mid-sentence at the default 1024-token cap inside the expected_falsification clause; completed verbatim in iteration_2.)

> Category: post-hoc commitment hysteresis on the velocity command (zero-gradient-into-core). Motivation: B1 was a gift of an informatively-wrong result — it proved the avoidance competence lives in a high-gain committed goal-vector circuit, and that ANY shared-trunk objective steals that gain and drives the robot into trees it 'sees' richly. So the clean move isn't to add another objective at all — the surest way not to re-steal control gain is to touch the trunk with zero gradient. That's the cheapest reliable route here: don't retrain the circuit, amplify the commitment it already expresses. The B1 forensics give the exact signature to target — OFF's command-change rises steeply as an obstacle looms (<1m swerve), and the OOD-tail failures are collision-dominated topological flip-flops, not a smoothness problem. So I commit the left/right sign specifically, not blanket smoothing — blanket smoothing is exactly the coverage-masks-competence trap, and d11 already showed blanket temporal tweaks don't recover the tail.
>
> Concrete config: Take the EXACT d09-B1 OFF arm (LIDAR-Attention + 3-step-action-history velocity student, lambda=0) — frozen, no retraining. Layer a HyRL-style hysteresis module strictly DOWNSTREAM of the core MLP output: it reads the core's commanded heading / lateral-velocity sign and applies a hysteretic deadband on the topological left/right-around-obstacle decision — once the policy has committed to passing an obstacle on one side, the sign-flip requires crossing a wider threshold to reverse. No gradient enters the core; locomotion stays frozen; perception stays LIDAR-only; training distribution untouched (this is a test-time module, immutable #8 is trivially safe). The single axis vs OFF is exactly this command-side hysteresis layer — one knob (the deadband width / dwell), nothing else differs. Hold the threshold as the only swept hyperparam.
>
> Expected outcome: the metric that should move is delta=0.16 OOD-tail success, concentrated at delta=0.08-0.16 where the flip-flop collisions live — I'd expect it to clear the >=5-point bar over OFF's 69% (target ~75-80%) and pull the weighted composite above 77.6, with NO movement (or a tiny dip) in-distribution at delta=0.04, because that's the coverage-vs-commitment control: if the gain were uniform across densities it would be smoothing, not commitment. The mechanism is that I'm stabilizing the exact sign-decision B1 showed OFF wins by and ON loses by — amplifying the committed geometry without competing for its gain.
>
> Expected_falsification: The hypothesis that a zero-gradient command-side hysteresis module amplifies the committed goal-following circuit in stream d09 is FALSIFIED if delta=0.16 OOD-tail success does not improve over the d09-B1 OFF arm's 69% by >=5 points with the gain [TRUNCATED AT TOKEN CAP — completed in iteration_2]

## Status
- Slot covered: yes (proposal fully specified; only the tail of the expected_falsification sentence was truncated by the token cap)
- Skipped this turn (with reason): no
- Reopen candidates resolved: n/a (none)
- Extra context kkanbu requested: none
- Immutables self-check: all 8 clear (test-time downstream module, no gradient into core, no retraining) — see report. Only follow-up needed = recover the truncated falsification clause verbatim.
