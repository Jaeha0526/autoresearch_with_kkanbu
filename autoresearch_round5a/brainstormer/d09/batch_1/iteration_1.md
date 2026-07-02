# Iteration 1 — Stream `d09`, Batch 1

## Prompt to kkanbu
You are designing the single experiment slot for Round-5a stream `d09` (a "totally new idea outside the 5 paradigm streams"), batch 1. You already committed this stream's territory in the websearch phase — feeding it back so you design within it.

=== summary_so_far.md (verbatim) ===
[full summary_so_far.md contents — sections 1,2 (program.md §12.6/§12.8 verbatim quotes),3,4 (d08 distinctness),6 (UNKNOWNs)]

=== IMMUTABLES (program.md §5 — your proposal MUST respect these; do not design an experiment that varies any) ===
1. Perception: LIDAR only — no depth, camera, or RGB features.
2. Locomotion frozen — joint-controller checkpoint read-only; no gradients into it.
3. Environment fundamentals fixed — physics, the 30×30 m room, obstacle-generation logic.
4. Evaluation pipeline fixed — the six-density sweep with the fixed composite weighting; only the target density varies.
5. Training-data scale fixed — ~10k-scale demos; no 10× scale-up.
6. Core MLP (512, 256, 128) immutable — auxiliary modules around it are free.
7. Env = Go1NavigationForestEnvV5 — not V3, not a new variant.
8. No curriculum — training-time obstacle density (δ=0.04), room size, obstacle params, reward weights, and goal distribution stay fixed across training steps within a run. Optimization-side schedules (LR, warmup, batch size, exploration noise / entropy coefficient) are NOT curriculum and are permitted.

=== YOUR TASK ===
Propose one experiment for stream d09 within your committed territory (c) predictive obstacle-GEOMETRY auxiliary. Return: category, motivation, concrete config (aux head architecture/dims, predictive target, host trainer + baseline it modifies, loss weight, exactly what differs from the LIDAR-Attention + action-history baseline; respect all 8 immutables + d08 distinctness), expected outcome (six-density weighted composite, emphasizing OOD 0.08–0.16), expected_falsification (one sentence, capacity-matched-ablation sharp falsifier), anchor_reference (must be null). Single-variable A/B vs the LIDAR-Attention + action-history baseline, immutable δ=0.04 single-density / no-curriculum control. Single-seed feasibility acceptable. If no compelling proposal exists, say so and propose skipped with reason.

## kkanbu response (verbatim; truncated at max_tokens, continued in iteration_2)
category: predictive-local-geometry-aux / occluded-occupancy-completion

motivation: My whole research bet is that the cheapest reliable route to a density-invariant competence is the right training objective, not extra capacity or data coverage. The Fang result is exactly the ablation shape I've wanted — predictive auxiliaries carry generalization at SMALLER capacity, which lets me disentangle predictive-gain from representational slack. Here's the mechanistic story for why a predictive obstacle-geometry head should buy OOD dense-density survival: at δ=0.04 the LIDAR-Attention baseline learns a density-conditioned bias — it memorizes 'what sparse returns feel like.' When you push to 0.08–0.16, returns crowd and occlude, and that learned bias is off-distribution. Forcing the auxiliary head to PREDICT occluded/local obstacle geometry from the partial LIDAR return makes the network build a structural model of obstacles-as-geometry rather than obstacles-as-density-statistics. That structural prior is what should transfer when density goes up, because the geometry of a single obstacle is invariant to how many of them there are. Critically — and to honor the d08 distinctness constraint — this is NOT a density-invariant or reweighted encoder. The head predicts local geometric structure (occluded occupancy), it does not normalize features against density.

concrete config: Predictive target — occluded/short-horizon LIDAR-occupancy completion. From the current LIDAR scan, mask a held-out angular sector (and/or predict the next-step occupancy ring, ATPPNet-style, but at the FIXED δ=0.04 only — no rollout at OOD densities, immutable #8 respected), and have the aux head reconstruct the occupancy of the masked/occluded region. Aux head — a small predictive decoder (~2-layer MLP, e.g. 128→128→occupancy-ring-bins) reading off the frozen-core penultimate (128) representation; core MLP (512,256,128) stays immutable, head sits around it. Host trainer — same trainer as the LIDAR-Attention + action-history baseline; I add the auxiliary loss (binary occupancy / smooth-L1 on occupancy logits) with a single loss weight λ≈0.1–0.3, tuned only enough that it doesn't dominate the policy loss. What differs from baseline: ONLY the predictive auxiliary objective. Same LIDAR-Attention front end, same action-history input, same param count.

The capacity-matched ablation is the heart of it, and it's where I refuse to let myself overreach from a single number: the OFF arm keeps the IDENTICAL auxiliary-head parameters and the same latent width — the head still exists and still maps to outputs, but its predictive objective is detached (λ=0, or the head trained on a shuffled/uninformative target). Representational slack held fixed. So any movement in the OOD composite attributes to the predictive MECHANISM, not to extra capacity. That is exactly the control I build de[TRUNCATED — continued in iteration_2]

## Status
- Slot covered: partial (proposal core complete; expected outcome / falsification / anchor_reference continued in iteration_2)
- Skipped this turn (with reason): no
- Reopen candidates resolved: n/a (none in this stream)
- Extra context kkanbu requested: none
