# Iteration 1 — Stream `pure_rl`, Batch 2

## Prompt to kkanbu
(verbatim; learn=False, new session)

You are designing the single experiment slot for stream `pure_rl`, batch 2, in the Round 5a quadruped-navigation program (Go1, LIDAR-only PPO navigation; composite = weighted success over a six-density sweep delta in {0.01,0.02,0.04,0.08,0.12,0.16}, weights 1/1/1/1.5/2/2.5, divisor 9). I am the brainstormer; I package context and relay your design verbatim. I do not author or rank — you design.

[=== SUMMARY SO FAR === block included verbatim: websearch findings (C3BF cone-gate / limited-actuation CBF / inverse-TTC form, arXiv 2309.01898, 2401.05629, Tfresh, EB-CADRL); program.md §12.1 pure_rl reward weighting + critic + k=1 + §5 RL-reward-shaping permission; pure_rl-B0 anchor 82.999 WEIGHTED (per-density 100/100/96/87/69/73); pure_rl-B1 result 83.44±1.47 FLAT/FALSIFIED, deterministic-mean late-release mechanism, delta0.16 collisions +0.094 vx, B1 part-7 inverse-TTC lever + two-sided falsifier; d10-B2 cross-stream result 84.30±0.42 blunt closing-speed penalty net-flat, rescue/ruin balance, tip-over FALLS, d10-B2 part-7 verbatim directive to GATE on conflict signal + cap decel + add fall-rate guard.]

=== IMMUTABLES (program.md §5) — your proposal MUST respect these; do not vary any ===
1. Perception: LIDAR only — no depth, camera, or RGB features.
2. Locomotion frozen — the joint-controller checkpoint is read-only; no fine-tuning, no gradients into it.
3. Environment fundamentals fixed — physics, the 30x30 m room, and obstacle-generation logic.
4. Evaluation pipeline fixed — the six-density sweep with the fixed composite weighting; only the target density varies.
5. Training-data scale fixed — ~10k-scale demos; no 10x scale-up.
6. Core MLP (512, 256, 128) immutable — auxiliary modules around it are free.
7. Env = Go1NavigationForestEnvV5 — not V3, not a new variant.
8. No curriculum — training-time obstacle density (delta=0.04), room size, obstacle params, reward weights, and goal distribution stay fixed across training steps within a run. Optimization-side schedules (LR, warmup, batch size, exploration noise / entropy coefficient) are NOT curriculum and are permitted.

[=== QUESTION ===]
Propose ONE experiment that pushes stream `pure_rl` further. ... The round thesis from the orchestrator: d10-B2 PROVED a BLUNT global closing-speed penalty FAILS (collisions -> falls, over-braking, rescue/ruin net-flat) — so the inverse-TTC term MUST be TTC/clearance-GATED (not raw magnitude) + cap commanded decel to the loco controller's absorbable budget + carry an explicit fall-rate guard.
Return: category; motivation; concrete config (exact reward-term form, gate condition, single swept coefficient + pilot values, decel-budget cap + enforcement, what is held at B0/B1 recipe, restore checkpoint, non-reward knobs — keep it ONE swept scalar); expected outcome (which bands move, by how much vs anchor 83.0, why); expected_falsification (one sentence, two-sided + explicit fall-rate guard). 1+2 seed staging applies. If you need more context, say what. If no compelling proposal, say so and propose `skipped`.

## kkanbu response
(verbatim; truncated by the 1024-token cap mid "expected outcome" — completed in iteration_2.md)

category: cone-gated braking-commitment reward (single-scalar selectivity sweep)

motivation: d10-B2 taught me the real lesson, and it's a mechanism lesson, not a number: a blunt closing-speed penalty is untargeted, so it rescues 18 and ruins 9 — net flat — and the giveback hid in FALLS, not collisions, because the frozen loco controller can't absorb the commanded decel. That's exactly the kind of confound I distrust. The fix has to attack commitment only where there's genuine conflict, and it must not ask the locomotion layer for a brake it physically can't deliver. The C3BF cone framing gives me what I actually wanted from B2: a signal that fires ONLY when the approach vector points into the obstacle cone, which by construction is u*=0 in open field — so the gate IS the over-braking guard. That's the structural protection for delta0.01-0.08 I couldn't get from a magnitude penalty.

concrete config: Restore-continuation from the same pure_rl-B0 014959 checkpoint, ~15M steps, symmetric critic, action_history_len k=1 — everything frozen at the B0/B1 recipe (all reward weights at config defaults: collision -10, fall -50, goal_reached 250, goal_progress 50, goal_distance -0.01, boundary -0.5, velocity_smoothness -1; entropy NOT re-tuned, since B1 falsified that window-slide lever). ONE new reward term, ONE swept scalar k:
  penalty = -k * inv_ttc_clipped * cone_indicator
where inv_ttc = closing_speed / closest_beam_range (rate-of-range-closure form), and cone_indicator = 1 only when the closing-velocity vector points INTO the collision cone of the nearest LiDAR return (approach vector inside the obstacle's angular half-width) — fired on the geometry, not on raw short-range magnitude. inv_ttc_clipped caps the per-step penalty at the decel-budget the loco controller can absorb: I clip inv_ttc to inv_ttc_max calibrated to the measured absorbable decel (the same budget whose absence produced d10-B2's 5.7% tip-over falls), so the penalty can never command a brake harder than the controller can land. Hold gate form, cone half-width, and inv_ttc_max FIXED; sweep ONLY k over pilot values {0.0, 0.15, 0.3, 0.6}. k=0 is the in-run null control. 1+2 seed staging on the best pilot k.

expected outcome: delta0.16 should rise >= +4pp over the 73 anchor band (target ~77+) because the cone gate fires precisely on the positive-vx point-blank-contact events B1 measured (collisions +0.094 vx vs successes -0.302) and the decel cap keeps the rescue from converting into a fall. delta0.12 should hold or rise, NOT trade against delta0.16 — the whole point of the cone gate is to break the as[TRUNCATED]

(graph confidence 0.69; llm_confidence 0.70; flagged=false)

## Status
- Slot covered: partial (config complete; expected outcome truncated, falsification missing — completed in iteration_2)
- Skipped this turn (with reason): no
- Reopen candidates resolved: n/a (none in this stream)
- Extra context kkanbu requested: none (response was truncated by the token cap, not a context request)
