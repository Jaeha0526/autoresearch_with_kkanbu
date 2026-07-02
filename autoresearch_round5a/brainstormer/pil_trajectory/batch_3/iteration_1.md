# Iteration 1 — Stream `pil_trajectory`, Batch 3

## Prompt to kkanbu
(Full context package sent verbatim: summary_so_far.md §1-6 verbatim; the program.md §5 IMMUTABLES block verbatim with the 8 numbered items plus the stream-specific immutables — LIDAR fixed 64-beam 2D ring NO FOV/beam change, trajectory_scale=5.0, horizon=10, pure-pursuit train/eval-consistent; then the §12.5 tailored task.)

The task block, verbatim:
> Propose ONE experiment in PIL-Trajectory for this batch-3 slot. On turn 2 of the batch-3 websearch you already committed this stream to lever (b): a collision-aware auxiliary re-selection/nudge module around the fixed core-MLP, trained at fixed sensing, with the mandatory coverage-blind-vs-sensed-but-committed diagnostic in the falsifier, reported against the static-lo3 baseline. Now turn that commitment into a concrete buildable single-axis proposal.
> Return: category; motivation (your words); concrete config (the precise module FORM — safety-scored candidate re-selection OR lateral-offset nudge on the committed plan; how it attaches as an auxiliary head around the immutable core MLP; what it is trained on / how, at fixed sensing; the pure-pursuit conversion and how you keep it train/eval-consistent; the mandatory coverage-blind-vs-sensed-but-committed instrumentation; and what the static-lo3 baseline arm is). Make exactly the changes your hypothesis intends, all relative to the B0 trajectory recipe; keep it single-axis/attributable. expected outcome; expected_falsification (one sentence, MUST tie to a measured DROP in sensed-but-committed collisions).
> The 1+2 seed staging protocol applies. If no compelling proposal exists, say so explicitly and propose `skipped` with reason.

(Full prompt text stored in the consult; the immutables block and summary_so_far were included verbatim ahead of the task block above.)

## kkanbu response (verbatim — TRUNCATED by max_tokens at the expected-outcome field; continued in iteration_2)
category: collision-aware lateral-offset nudge head on the committed plan (auxiliary, fixed core-MLP), with the coverage-vs-commitment falsifier as the load-bearing instrument.

motivation: B2 already told me the binding constraint isn't the lookahead knob — it's the committed waypoint plan itself, which bends early then re-commits to goal-bearing into a still-closing obstacle. B1 ruled out memory. So I want exactly ONE clean test of whether the dense-tier failure is convertible at fixed sensing, and I refuse to let a composite number stand in for that answer. For me this comes down to attributability: static_lo3 already hands me a free +11pp at eval-time, so any lift I claim must be BEYOND lo3 AND tied to a measured drop in sensed-but-committed collisions. Otherwise I've just slid the window, which is the trajectory<velocity neat-filing I distrust. I also want the coverage-blind split measured first, because if the immutable 64-beam ring never sampled the obstacle, that's a paradigm dead-end, not something any module can rescue — and that's a genuine, reportable verdict either way.

concrete config: Keep the B0 bc_trajectory recipe entirely (lr 1e-3 constant, batch 1024, patience 20, horizon 10, scale 5.0, v5_clean_trajectory, no restore) and the immutable core MLP frozen as the plan generator. Single axis added: a small auxiliary lateral-offset head that takes the core-MLP's 20-dim committed plan plus the 64-beam ring encoding and emits ONE bounded signed lateral offset δ applied to the near-field waypoints (the ones pure-pursuit actually chases), gated to fire only when an obstacle is sensed inside the danger window. I choose the lateral-offset NUDGE form over FDM/ITS candidate re-selection because re-selection needs a candidate set the single committed BC plan doesn't give me, and the nudge stays train/eval-consistent and respects core immutability cleanly. Train the head on v5_clean_trajectory at fixed δ=0.04 sensing — supervise δ toward the demo's clearance-preserving lateral correction where the committed plan would otherwise close on a sensed obstacle, zero offset elsewhere. Pure-pursuit conversion is identical to training at eval (chase the nudged plan with static lookahead_index=3 in BOTH), so I keep it train/eval-consistent. Mandatory instrumentation: at every dense-tier collision, sample the full 64-beam ring at decision time and split into (i) coverage-blind — ring never sampled the obstacle, immutable dead-end — vs (ii) sensed-but-committed — plan saw it and committed anyway. Baseline arm = static_lo3 on FROZEN B0 (74.39 composite), no head, so the head's gain is attributable beyond the free lookahead win.

expected outcome: I expect movement concentrated in the dense tail d0.12 [TRUNCATED — token limit; completed in iteration_2]

(graph confidence 0.655, llm_confidence 0.70, flagged=false)

## Status
- Slot covered: partial (config complete; expected outcome + falsification truncated)
- Skipped this turn (with reason): no
- Reopen candidates resolved: n/a (none exist)
- Extra context kkanbu requested: none (answer was truncated by token budget, not a context request)
