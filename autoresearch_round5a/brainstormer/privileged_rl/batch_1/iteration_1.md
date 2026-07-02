# Iteration 1 — Stream `privileged_rl`, Batch 1

## Prompt to kkanbu
> You are advising on Round 5a of a quadruped (Go1) navigation research program, stream `privileged_rl`, batch 1. You design ONE experiment; I (the brainstormer) only relay context and record your words verbatim. I do not author or rank proposals.
>
> === CONTEXT (summary_so_far.md, verbatim) ===
> [summary_so_far.md sections 1-6 included verbatim: websearch findings (aim at δ=0.16 cell, critic-enrichment Informed-AAC lever, clearance-aware reward lever, k secondary, distillation fallback); program.md §12.2 anchors verbatim (asymmetric AC env-side privileged_state; distillation; reward inherited from pure_rl; k tunable; code ground-truth env:213-218 privileged_state=concat([combined_state, normalized_waypoints]) + env info carries full obstacle geometry); within-stream anchor 85.83 single_seed with per-density 0.01:99|0.02:100|0.04:99|0.08:91|0.12:89|0.16:64; REAL B0 recipe (entropy_cost=0.0112, lr=0.0005, discounting=0.9951, gae_lambda=0.9542, batch_size=6400, unroll_length=25, num_timesteps=5e8, restore 000125798400, optuna best_params); UNKNOWNs section.]
>
> === IMMUTABLES (program.md §5) — your proposal MUST respect these; do NOT vary any ===
> 1. Perception: LIDAR only — no depth, camera, or RGB features (actor side).
> 2. Locomotion frozen — joint-controller checkpoint read-only; no fine-tuning, no gradients into it.
> 3. Environment fundamentals fixed — physics, the 30x30 m room, and obstacle-generation logic.
> 4. Evaluation pipeline fixed — the six-density sweep with the fixed composite weighting; only the target density varies.
> 5. Training-data scale fixed — ~10k-scale demos; no 10x scale-up.
> 6. Core MLP (512, 256, 128) immutable — auxiliary modules around it are free.
> 7. Env = Go1NavigationForestEnvV5 — not V3, not a new variant.
> 8. No curriculum — training-time obstacle density (δ=0.04), room size, obstacle params, reward weights, and goal distribution stay fixed across training steps within a run. Optimization-side schedules (LR, warmup, batch size, exploration noise / entropy coefficient) are NOT curriculum and are permitted.
>
> === YOUR TASK ===
> Propose ONE experiment revisiting privileged RL — for example on the asymmetric-actor-critic side (privileged critic enrichment, e.g. add nearest-k clearance to privileged_state) or on the privileged-distillation side. Single-axis discipline: modify the REAL B0 recipe by ONE mechanism so the result is attributable. Return: category, motivation, concrete config (what differs from the B0 recipe), expected outcome (which metric moves, by how much vs anchor 85.83 / the δ=0.16 cell, why), expected_falsification ("Hypothesis H about stream privileged_rl is FALSIFIED if metric M does not move by Δ"). The 1+2 seed staging protocol applies. If no compelling proposal exists, say so and propose `skipped` with reason.

## kkanbu response (verbatim)
**category:** critic-enrichment / asymmetric-AC (nearest-k clearance added to privileged_state)

**motivation:** For me this is the cleanest possible experiment to actually answer the live mechanistic question, not just nudge a number. The whole δ=0.16 cliff is the only thing here worth caring about — everything else is near-ceiling and filing it away. And the deep unknown is diagnostic: is the actor's tight-gap failure a critic value-estimation gap, or an irreducible LIDAR-perception gap? Critic enrichment is the one lever that isolates that, because it touches *only* the critic — the actor stays LIDAR-only, the MLP and locomotion stay frozen, the env already carries the obstacle geometry privileged-side, so it's the cheapest, lowest-risk, and most attributable single-axis mutation against the real B0 recipe. If enriching the critic alone moves δ=0.16, the failure was partially observable and value-estimation-bound; if it does nothing, I've learned the gap is irreducibly in the actor's perception — and that's a real, mechanistically interpretable result either way, which is the only kind I count.

**concrete config:** Start from the REAL B0 recipe verbatim — entropy_cost=0.0112, lr=0.0005, discounting=0.9951, gae_lambda=0.9542, batch_size=6400, unroll_length=25, num_timesteps=5e8, restore-continuation from the same 000125798400 checkpoint, k=3 (anchor's k, unchanged). The ONE mutation: env-side, append nearest-k signed clearance distances to privileged_state — privileged_state = concat([combined_state, normalized_waypoints, nearest_k_clearance]). I'd pick k=3 nearest obstacles, signed gap-to-nearest-surface (negative inside the inflation radius), computed from the obstacle_positions/shape_info the env already exposes — no new perception, no actor change, no reward change. Critic MLP input dim grows by k=3; everything else identical. I choose signed clearance over a radius-density count because it's the most directly informative feature at tight gaps — it tells the critic exactly how close to collision the state is, which is precisely the δ=0.16 regime.

**expected outcome:** δ=0.16 is the only cell with headroom (64% at weight 2.5). If the actor's blind spot is partially observable from privileged clearance, I'd expect δ=0.16 to lift meaningfully — call it +8 points or more (64→≥72) — with δ≤0.12 holding at 89-100% since the critic change can't distort the near-saturated easy cells (the actor policy there is already converged and the feature is uninformative where gaps are wide). Composite should move from 85.83 by at least ~+1.5 given the 2.5 weight on δ=0.16. I'm honestly not certain it will move at all — that's the point of running it.

**expected_falsification:** [truncated mid-sentence by max_tokens; completed in iteration_2.md]

## Status
- Slot covered: yes (proposal authored; falsification clause completed in iteration_2)
- Skipped this turn (with reason): no
- Reopen candidates resolved: n/a (none existed)
- Extra context kkanbu requested: none
