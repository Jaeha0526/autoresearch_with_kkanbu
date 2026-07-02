# Iteration 1 — Stream `d06`, Batch 3

## Prompt to kkanbu
(verbatim — full prompt sent; session_id=None on first call, captured 6eadc441-44aa-41cb-9917-4d4e8a07a05d)

> You are designing the SINGLE experiment slot for stream `d06`, batch 3 (a cross-paradigm hybrid / improvement stream; anchor = a paradigm stream). I am the brainstormer relaying context; I do not author the proposal — you do. Below is the consolidated situation, then the immutables you must respect, then the available anchors, then the question.
>
> [SITUATION: d06-B2 FALSIFIED — fixed-order head on pure_rl PPO restore recipe + ONE swept soft inverse-TTC closing-speed penalty gated on SHORTEST LiDAR beam (closing_speed*1[range<~1.1m]). 3-seed composite 85.61±1.64 (RL recipe killed B1 BC dawdling -> mid-band lift), BUT δ0.16 tail=69.67, flat-to-below B1 70.42 and below pure_rl anchor δ0.16=73.0. Three nails: (1) ZERO braking footprint at δ0.16 (brake ratio 0.97 flat); (2) GATE UNTARGETED — only 4% of gate-firing steps actually approaching (96% ambient), goal_progress scale-50 dominates the sparse signal, no braking even at coeff_10; (3) QUANTIFIED FROZEN-LOCO BRAKE CEILING — loco decel p95=1.64 m/s^2, robot arrives at 1.1m gate at full speed (median 1.61 m/s), stop needs 0.78m vs 0.5m clearance -> 94% structurally unstoppable, 1.1m gate fires inside min braking distance, too late by construction. BUT upstream robot was slow (~0.64 m/s) with ~6m warning then accelerated; had it entered at 0.6 m/s stop dist 0.11m << 0.5m -> recoverable. Timeouts ~0 everywhere. B2 part-7 direction quoted verbatim. Websearch validated FORM: bearing-CONSTANCY/CBDR from LiDAR-beam range deltas across consecutive frames in ~4-6m feasible band (LPLC1 PMC9177691 form-validator only); feasibility-window field-stated; CaT (arXiv 2403.18765) PPO-compatible stochastic termination on remaining decel capacity, no extra critic. Cross-stream note: same brake-ceiling tail as d10-B3/d11-B3; d11-B4 testing inference-time clearance cap (complementary).]
>
> === IMMUTABLES (program.md §5) — your proposal MUST respect these; do not vary any === (sent verbatim)
> 1. Perception: LIDAR only — no depth, camera, or RGB features.
> 2. Locomotion frozen — the joint-controller checkpoint is read-only; no fine-tuning, no gradients into it.
> 3. Environment fundamentals fixed — physics, the 30x30 m room, and obstacle-generation logic.
> 4. Evaluation pipeline fixed — the six-density sweep with the fixed composite weighting; only the target density varies.
> 5. Training-data scale fixed — ~10k-scale demos; no 10x scale-up. (d06-B2 used the pure_rl PPO restore recipe — online RL, not the demo set — so this binds only if you add a data-driven component.)
> 6. Core MLP (512, 256, 128) immutable — auxiliary modules around it are free.
> 7. Env = Go1NavigationForestEnvV5 — not V3, not a new variant.
> 8. No curriculum — training-time obstacle density (δ=0.04), room size, obstacle params, reward weights, and goal distribution stay FIXED across training steps within a run. Optimization-side schedules (LR, warmup, batch size, exploration noise / entropy coefficient) are NOT curriculum and are permitted.
>
> [AVAILABLE ANCHORS: pure_rl 83.00 (δ0.12=69, δ0.16=73) | privileged_rl 85.83 | offline_rl 62.98 | pil_control 78.72 | pil_trajectory 63.39. d06 convention: anchor_reference = list of 1-2 paradigm names, threshold = max of referenced anchor means. B2 used [pure_rl]; B1 used [pure_rl, offline_rl].]
>
> [QUESTION: propose ONE experiment for d06-B3 executing the upstream-CBDR direction. Return fields: category; motivation; concrete config (a) exact CBDR/TTC gate construction (b) the ONE selectivity scalar swept, gate FORM fixed (c) decel-cap mechanism: CaT-style termination OR decel-capped soft reward + rationale; decel-cap §5 check (legal d06 move or new mechanism?); LiDAR-only feasibility (constructible from consecutive-frame range deltas; if V5 75D obs doesn't expose them, how is the train-only signal obtained); expected outcome (vs pure_rl δ0.16=73.0 and B2 tail 69.67); expected_falsification (two-sided + fall-rate guard: δ0.16 >= +3pp WITHOUT δ0.12 giveback, WITHOUT mid-band regression, WITHOUT giveback hiding in falls); anchor_reference (1-2 paradigm names).]

(Full verbatim prompt is the message sent in this turn; the orchestrator-readable copy lives in the brainstormer transcript. Abbreviated here for the card record — no content added beyond what was sent.)

## kkanbu response (verbatim, turn 1 — TRUNCATED at default max_tokens=1024)
session_id: 6eadc441-44aa-41cb-9917-4d4e8a07a05d | confidence: 0.638 | llm_confidence: 0.7 | flagged: false

> category: upstream-CBDR conflict gate + decel-budget termination (training-time shaping on the pure_rl restore recipe).
>
> motivation: B2's three nails told me the crash isn't the thing to fix — the full-speed APPROACH is. The penalty never fired anywhere useful because (1) the policy commands no brake at δ0.16, (2) the 1.1m gate was untargeted noise (96% ambient), and (3) the loco controller is structurally unstoppable inside that gate — the robot enters at 1.61 m/s with 0.5m of room and needs 0.78m. The one mechanism-honest finding is that upstream, ~6m out, the robot was at 0.64 m/s and would have been trivially recoverable had it not accelerated. So the lever is to shape the ACCELERATION DECISION in the 4-6m approach band when there's a genuine conflict, not the brake at point-blank. That's exactly where I want to apply the rigor — I don't trust a fix that's flat-to-below the anchor and can't explain itself mechanistically.
>
> concrete config — (a) CBDR gate: from the 64-beam LiDAR, the env computes per-beam range deltas across consecutive frames (Δrange_b = range_b[t] - range_b[t-1], a closing rate when negative). The conflict signal fires for a beam b iff: range_b ∈ [4,6] m (the feasible approach band, outside the cruise braking distance); closing (Δrange_b < 0, decreasing range); AND near-constant bearing — the beam index of the minimum-range / fastest-closing return drifts by ≤ ~1 beam-bin over a 3-frame window (constant bearing decreasing range). Frontolaterally biased: restrict to the forward cone. The penalty term is k · closing_rate · 1[CBDR conflict in band], penalizing carrying/building closing speed toward a constant-bearing conflict while there's still room to act. (b) ONE swept selectivity scalar: k ∈ {pilot small→large, e.g. 0.5, 2, 8}, gate FORM (band, bearing-drift tolerance, cone) held FIXED, everything else at the B0/B1 restore recipe, restore-continuation from the pure_rl checkpoint. (c) decel cap: CaT-style stochastic termination on remaining decel capacity — terminate with probability rising as commanded decel approaches the empirical 1.64 m/s² loco ceiling. Rationale: B2 proved a soft penalty gets trivially dominated by goal_progress (scale 50) and the giveback hides in falls; a termination structurally bounds the rescue inside the absorbable budget without adding another soft term that the optimizer can wash out, and it directly answers the 'rescue tips into a fall' failure mode that the soft route can't.
>
> decel-cap §5 check: I call CaT-style termination LEGAL for d06. d06 is paradigm-discovery, not tuning — combining/transferring a paradigm mechanism is exactly its remit [RESPONSE TRUNCATED HERE at max_tokens=1024]

## Status
- Slot covered: partial (core proposal present; truncated mid §5-check; missing LiDAR-feasibility, expected outcome, expected_falsification, anchor_reference)
- Skipped this turn (with reason): no
- Reopen candidates resolved: n/a (none)
- Extra context kkanbu requested: none (truncation was a token-cap artifact, not a context request)
- Next: continue same session with raised max_tokens to complete the remaining fields.
