# Iteration 1 — Stream `pil_trajectory`, Batch 5

## Prompt to kkanbu
(verbatim; full text packed the summary_so_far.md contents, the §5 immutables block, the
per-slot framing constraints, and the pil_trajectory tailored question)

> You are designing the single experiment slot for stream `pil_trajectory`, batch 5 (trajectory-BC line). Below is the packed context, then the immutables you must respect, then the question.
>
> === SUMMARY SO FAR (verbatim) ===
> [full contents of summary_so_far.md sections 1–6: websearch findings (RELABEL lever / CLIC / VFH-valley-path / velocity-stage ceiling / frac_sensed_but_committed decoupler); program.md §12.5 conventions; within-stream cards B0–B4; reopen candidates none; the two UNKNOWNs + the decouple requirement]
>
> === IMMUTABLES (program.md §5 — your proposal MUST respect these; do not vary any) ===
> 1. Perception: LIDAR only — no depth, camera, or RGB features.
> 2. Locomotion frozen — the joint-controller checkpoint is read-only.
> 3. Environment fundamentals fixed — physics, the 30×30 m room, and obstacle-generation logic.
> 4. Evaluation pipeline fixed — the six-density sweep with the fixed composite weighting; only the target density varies.
> 5. Training-data scale fixed — ~10k-scale demos; no 10× scale-up. NOTE: a DERIVED/relabeled target computed deterministically FROM the existing v5_clean/v5_clean_trajectory LIDAR+expert data is allowed (canonical bundle immutable, but a geometric function of it is legal-in-kind). No new data collection.
> 6. Core MLP (512, 256, 128) immutable — auxiliary modules around it are free.
> 7. Env = Go1NavigationForestEnvV5.
> 8. No curriculum — training-time obstacle density (δ=0.04), room size, obstacle params, reward weights, goal distribution stay fixed across training steps within a run. Optimization-side schedules (LR, warmup, batch size, exploration noise / entropy) are NOT curriculum and are permitted.
> Additional framing constraints for THIS slot (confirm you honor them): (i) the RELABEL changes the TARGET, keeping the BC/MSE objective — it is NOT a new loss term; (ii) the inference-time velocity-aware reroute is legal ONLY as a DIAGNOSTIC CEILING measurement (upper bound), NOT a shippable policy, because it touches the frozen eval/pure-pursuit path — the deliverable composite must be the relabeled head on the immutable eval path.
>
> === QUESTION ===
> Propose one experiment in PIL-Trajectory that resolves the two open questions above. The websearch has committed the lever (clearance-RELABEL of the nudge-head target, derived map-free from the canonical LIDAR ring via VFH/valley-path), so design the concrete recipe. Return: category; motivation; concrete config [(a) exact clearance-relabel TARGET definition; (b) the ARMS incl. optional inference-time velocity-aware reroute DIAGNOSTIC arm; (c) which parts stay frozen; (d) the frac_sensed_but_committed decoupler read]; expected outcome (vs B3 baseline 78.48 / anchor 63.39); expected_falsification (one sentence); anchor_reference (null for a paradigm stream — confirm). Also explicitly confirm the three framing constraints (i)–(iii). If you need more context, say what you need. If no compelling proposal exists, say so and propose skipped with reason.

## kkanbu response (verbatim; truncated by the 1024-token default at "Expected outc" — continued in iteration_2)

Category: supervision-target relabel (clearance-derived), with a decoupled velocity-stage diagnostic ceiling.

Motivation: B4 was decisive in exactly the way I like — it didn't just fail, it told me *why*: the defect is the label, not the loss weighting. Expert-lateral δ is only 19% recoverable from the head's own input and agrees with the open side at chance (50.8%), while a ring-clearance target is 88% recoverable from the identical input. That's a learnability gap I can't explain away within my framework, so it's the trigger to act. But I refuse to conflate learnability with competence — an 88%-learnable target being fit cleanly is not the same as the closed loop acquiring the missing brake/reroute. And RPP/DWPP raise a sharper worry I have to take seriously: the brake may structurally live in the velocity stage, so a lateral-only nudge could be geometrically incapable of expressing it regardless of how good the label is. The whole point of this slot is to *decouple* those two failure modes rather than file them together.

Concrete config — (a) TARGET: Naive-Valley-Path on the canonical 64-beam ring. Per horizon step, take the 64-beam LIDAR, identify candidate gaps (contiguous beams above a clearance threshold), select the widest gap = the valley, and take the max-min-clearance heading as the valley direction. Project that heading against the frozen core-MLP committed near-field waypoint to get the signed lateral margin, then define δ_target as the bounded lateral offset (clipped to the existing δmax) that moves the waypoint toward the valley centerline — i.e. the offset that maximizes the minimum clearance margin along that segment. It's a deterministic geometric function of existing LIDAR + horizon-10 waypoints; scale and objective untouched. (b) ARMS: {A0 = expert-label control = exact B3 nudge recipe; A1 = clearance-relabel target (identical head, gate, δmax, only the supervision target swapped); A2 (diagnostic, non-shipped) = inference-time clearance-regulated velocity/lookahead reroute in the pure-pursuit stage on the frozen relabeled student, in the class of B2}. (c) FROZEN: core MLP (512,256,128), the sensed-conflict gate, δmax, lookahead_index, trajectory_scale=5.0, and the B0/B3 recipe otherwise. The ONLY thing that varies between A0 and A1 is the target definition — that's my clean control. (d) DECOUPLER: reuse tools/supervision_target_diagnostics.py, read frac_sensed_but_committed at d0.12 and d0.16, pre-registered as the discriminator. If A1 fits the target but frac_sensed_but_committed stays pinned at 1.0, that's the structural-ceiling signature; if A2 (velocity-stage) is the only arm that unpins it, the ceiling lives in the velocity stage exactly as RPP/DWPP predict.

Expected outc[...truncated by token limit; continued in iteration_2.md]

(Graph-level confidence 0.872; llm_confidence 0.7; flagged=false.)

## Status
- Slot covered: partial (config complete; expected outcome / falsification / anchor confirmation truncated)
- Skipped this turn (with reason): no
- Reopen candidates resolved: n/a (none for this stream)
- Extra context kkanbu requested: none (answer was truncated by the token cap, not a context request)
