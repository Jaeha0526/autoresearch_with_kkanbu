# Iteration 1 — Stream `offline_rl`, Batch 1

> RE-FIRE: the original iteration_1 recorded a kkanbu-unreachable failure (MCP
> not attached to that subagent dispatch). kkanbu is now attached; this file is
> rewritten to record the successful consult. The prompt below is the staged
> prompt from the original dispatch with `summary_so_far.md` inlined verbatim
> where the placeholder sat.

## Prompt to kkanbu
You are the taste oracle for an autoresearch loop on Go1 quadruped LIDAR navigation. I need ONE offline-RL experiment proposal for stream `offline_rl`, batch 1. Below is the full context, then the immutables you must respect, then the question.

=== SUMMARY SO FAR (context) ===

## 1. This stream-batch's websearch findings
- PRIMARY lever (your prior steer this batch): milder conservatism targeting the OOD-density tail (eval densities 0.12/0.16, where the anchor collapses). Either MCQ-style mild pessimism (MCQ 72.8 vs IQL 59.9 on non-expert data; needs a trainer mod) or CQL with a tuned/reduced cql_alpha (already wired, cql_alpha=1.0 default). Training is at a single density (0.04) but eval is a 6-density sweep, so "generalization beyond support" is the literal failure mode.
- SECONDARY / diagnostic lever: return/trajectory reweighting of the mixed f21 dataset (Yue et al., trajectory weighting). Drop-in for the existing IQL/CQL trainer, no architecture change. You wanted it run AS A DIAGNOSTIC — instrument whether it moves the OOD tail vs merely the in-distribution mean.
- SET ASIDE: Cal-QL / offline->online (needs an online phase; breaks the fixed-distribution control).
- BEAT-BAR: composite must clear the anchor CI upper (65.94), not just the 62.98 point estimate; weight is on 0.12/0.16, so report per-density tail, not just composite.

## 2. Project conventions (program.md §12.3 / §5 / §12.8, verbatim)
- Action space: 3D body-frame velocity (v_x, v_y, v_yaw) for EVERY offline-RL algorithm (IQL, CQL, TD3+BC); none output a trajectory; action_dim always 3.
- Trainers wired: IQL, CQL only. TD3+BC has actor/critic networks but NO end-to-end trainer; AWR/AWAC not implemented. A slot proposing TD3+BC/AWR/AWAC must include the trainer wire-up in scope (SLURM-ALGO cap applies).
- Defaults: IQL expectile=0.7, temperature=3.0; CQL cql_alpha=1.0.
- Core-MLP deviation (B0 only): B0 anchor was a LIDARAttentionGaussianActor with actor/critic width [256,256]+attention, NOT (512,256,128). The (512,256,128) core-MLP constraint is non-negotiable for every batch-1+ experiment; a batch-1+ slot should bring the policy onto the standard core (the attention block may be treated as an auxiliary module around it).
- §12.8: Attention (LIDAR-Attention) is empirically strongest at narrow density gaps; relies on learned bias rather than structural invariance. Auxiliary perception heads around the core are free.

## 3. The batch-0 anchor to improve upon (offline_rl-B0)
IQL, V5 75D obs, action_history_dim=0 (k=0), LIDAR-attention actor (actor [256,256], critic/value [256,256,256]); A*-tied path_following reward (proximity_scale=5.0); stability fix (log_std_min=-5 + policy grad-clip 1.0); dataset astar_traj_frac_f21.hdf5 (21% failures, MIXED-quality); expectile 0.7, temperature 3.0, lr 3e-4 cosine (warmup 1000, min_lr_ratio 0.01), batch 256, 600k steps (early-stopped ~200k), steps_per_update=100, target_update_rate=0.005, discount=0.99, awr_clip_max=5.0, awr_max_weight=20.0, use_layer_norm=true, critic_weight_decay=1e-4.
ANCHOR (3-seed {1,7,42}, NOT provisional): composite_weighted 62.98, CI [60.44, 65.94]. Per-density means: 0.01:98.7 | 0.02:97.7 | 0.04:92.7 | 0.08:67.3 | 0.12:44.7 | 0.16:35.0. Tail (0.12/0.16) is where it collapses.
MANDATE: batch-1 MUST port the policy onto the (512,256,128) core and re-validate vs the anchor — the port itself may shift composite.

## 4 / 5. Cross-stream cards / reopen candidates
None relevant. No reopen candidates in this stream.

## 6. UNKNOWNS for your proposal to resolve
1. The core-port is itself a structural change vs B0; §4.5 wants a single-axis modification. Is the port the "axis" (everything else held at B0 IQL values), or port + one objective change? How does composite stay attributable?
2. Which lever for the OOD tail: CQL with tuned cql_alpha (no trainer mod, but IQL->CQL is itself large), MCQ (trainer mod, cap), or reweighting-as-diagnostic on the IQL recipe?
3. Anchor tail 0.12:44.7 / 0.16:35.0. What Δ at 0.12/0.16 do you expect, and the falsification clause?
4. B0 used k=0; §5 default is k=1. Hold k=0 (attribution) or move to k=1?

=== IMMUTABLES (program.md §5 — proposal MUST respect all 8) ===
1. Perception: LIDAR only — no depth/camera/RGB.
2. Locomotion frozen (read-only checkpoint, no gradients into it).
3. Environment fundamentals fixed (physics, 30x30 m room, obstacle-gen logic).
4. Evaluation pipeline fixed (six-density sweep + fixed composite weighting; only target density varies).
5. Training-data scale fixed (~10k demos; no 10x scale-up; no re-collected demos).
6. Core MLP (512,256,128) immutable; auxiliary modules around it free.
7. Env = Go1NavigationForestEnvV5.
8. No curriculum (training-time density 0.04, room size, obstacle params, reward weights, goal distribution fixed across steps; LR/warmup/batch/exploration schedules are NOT curriculum).

=== QUESTION ===
Propose one offline-RL experiment. Hit a specific mechanism (constraint formulation: IQL expectile/temperature vs CQL value-penalty vs TD3+BC bc_alpha; or data-side/hybrid). Reuse the existing 10k-scale demo dataset; do not regenerate.
Return: category, motivation, concrete config (architecture, hyperparams, data, modifications, what differs from B0), expected outcome (which metric, by how much vs anchor composite 62.98 / tail 0.12:44.7 0.16:35.0, why), expected_falsification ("Hypothesis H about stream offline_rl is FALSIFIED if metric M does not move by Δ"). 1+2 seed staging applies. anchor_reference = null (paradigm stream).
The mandated core-MLP port must be part of the config regardless. Be explicit about whether the port is the sole axis or whether you layer one objective/conservatism change on top, and how composite stays attributable. If no compelling proposal exists, propose `skipped` with reason.

## kkanbu response
(session_id 98f76fcf-928b-4d0f-b49e-26e2175b9748, learn=False, turn 1, graph confidence 0.865, llm_confidence 0.70, flagged=false)

Make the core-port the sole axis this batch. I'm pretty opinionated about this: the port is already a structural change, and §4.5 wants single-axis. If I layer a conservatism change on top, I lose attribution — any tail movement gets confounded between 'the (512,256,128) core' and 'milder pessimism,' and I won't be able to tell which one bought the generalization. That's exactly the kind of premature, over-read result my Occam instinct would seduce me into; I refuse it here. Deliberate constraint IS the control. So: IQL, expectile 0.7, temperature 3.0, cql_alpha untouched (stay IQL, don't jump to CQL — IQL->CQL is itself huge and would wreck attribution), f21 dataset as-is, k=0 held to match B0, all B0 hyperparams frozen. The ONLY thing that moves is the policy onto the (512,256,128) core, with the LIDAR-attention block demoted to an auxiliary perception module around the core rather than the load-bearing actor width. Everything else is a literal copy of the anchor recipe.

Motivation: §12.8 says the attention is empirically strongest at narrow density gaps and leans on learned bias, not structural invariance — which is precisely why the anchor collapses in the tail (0.12:44.7, 0.16:35.0). My whole research bet is that the cheapest reliable route to a reusable invariant competence is method/representation, not coverage; porting onto the standard core forces the policy to settle into the core MLP rather than offloading onto an attention bias that doesn't generalize out of support. Category: architecture/representation port (paradigm baseline re-establishment). Expected outcome — and I'm honest that my confidence here is moderate, not high: I expect the in-support densities (0.01-0.04) to hold flat (~98/97/92), the real question is the tail. My instinct is the port is roughly composite-neutral to mildly positive — I'd predict composite lands somewhere in [62, 66], with the tail being the diagnostic: if the core genuinely carries more invariance, 0.12 should move +4-6 (toward ~49) and 0.16 +3-5 (toward ~38-40). But I'm equally interested if it DROPS — that's informative, because it would tell me the attention bias was actually doing real tail work, which reframes the whole next batch. Being informatively wrong here is the win. Falsification: H = 'porting onto the (512,256,128) core, holding the B0 IQL recipe fixed, re-establishes the paradigm baseline and does not degrade the OOD tail.' FALSIFIED if composite_weighted drops below the anchor CI lower (60.44) OR the tail (mean of 0.12/0.16) falls more than 3 points below the anchor tail mean (39.85 -> below ~36.85) on the 1+2 seed stage. If it falsifies, that's the signal the attention block was load-bearing in the tail and the next axis is how to recover that bias as a structural invariant on the standard core — not a conservatism knob.

## Immutables self-check (§4.5, positive evidence per item)
1 Perception LIDAR only: config keeps V5 75D obs (2 base + 64 LIDAR + action history), attention operates on LIDAR features, no depth/camera/RGB — OK.
2 Locomotion frozen: offline RL trains the navigation policy only; the locomotion checkpoint is not touched and no gradients flow into it — OK.
3 Environment fundamentals fixed: reuses the existing f21 dataset; no change to physics, the 30x30 m room, or obstacle-gen logic — OK.
4 Evaluation pipeline fixed: scored on the standard six-density sweep with the fixed composite weighting; only target density varies — OK.
5 Training-data scale fixed: reuses astar_traj_frac_f21.hdf5 as-is (~10k scale); no regeneration, no 10x — OK.
6 Core MLP (512,256,128): the entire axis IS porting the policy onto exactly (512,256,128) with attention demoted to an auxiliary module — directly satisfies — OK.
7 Env = V5: B0 is Go1NavigationForestEnvV5 75D; the port holds V5 — OK.
8 No curriculum: static offline dataset; fixed δ=0.04 training provenance; no density/room/reward schedule across steps — OK.
All 8 clear.

## Status
- Slot covered: yes
- Skipped this turn (with reason): no
- Reopen candidates resolved: n/a (none existed in this stream)
- Extra context kkanbu requested: none
