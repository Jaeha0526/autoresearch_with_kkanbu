# Iteration 1 — Stream `d10`, Batch 1

> Note: an earlier dispatch of this subagent could not reach the kkanbu MCP
> (tool not mounted in that context) and recorded a no-fill. This is the
> re-fire: kkanbu was reachable (active profile `scientist` = `${KKANBU_PROFILE}`),
> the consult completed, and this file records the actual Q&A. `learn=False`,
> single session_id `ce6db800-4fc9-41d3-9c94-db28afbd7ca0`.

## Prompt to kkanbu
> You are advising on a Round-5a TUNING slot (stream d10, batch 1). Tuning is "defined
> by negation": no new losses, no new paradigms, no architectural changes, network core
> immutable; any other hyperparameter is fair. Batch-1 tunes a fixed baseline paradigm
> assigned upfront. The target has been fixed by the websearcher = pure_rl (PPO).
>
> === summary_so_far.md (verbatim) ===
> [full contents of brainstormer/d10/batch_1/summary_so_far.md inlined: stream class =
> tuning within constraint; target fixed = pure_rl (PPO); anchor bar = state/anchors/
> pure_rl.json composite 83.0; websearch primary lever = PPO entropy-coefficient
> magnitude/annealing schedule vs the δ=0.12→0.16 OOD cliff (per-density 69→73);
> conditioning partner = trust-region clip (warned may be same lever, do not confound);
> fallback = pink noise (deprioritized); UNKNOWNs = entropy direction/magnitude, single
> clean A/B vs confounded multi-knob, restore-continuation vs fresh, falsification bar.]
> === end summary_so_far.md ===
>
> IMMUTABLES BLOCK — your proposal MUST respect these program.md §5 immutables. Do not
> design an experiment that varies any of them:
> 1. Perception: LIDAR only — no depth, camera, or RGB features.
> 2. Locomotion frozen — the joint-controller checkpoint is read-only; no fine-tuning,
>    no gradients into it.
> 3. Environment fundamentals fixed — physics, the 30×30 m room, and obstacle-generation
>    logic.
> 4. Evaluation pipeline fixed — the six-density sweep with the fixed composite weighting;
>    only the target density varies.
> 5. Training-data scale fixed — ~10k-scale demos; no 10× scale-up.
> 6. Core MLP (512, 256, 128) immutable — auxiliary modules around it are free.
> 7. Env = Go1NavigationForestEnvV5 — not V3, not a new variant.
> 8. No curriculum — training-time obstacle density (δ=0.04), room size, obstacle params,
>    reward weights, and goal distribution stay fixed across training steps within a run.
>    Optimization-side schedules (LR, warmup, batch size, exploration noise / entropy
>    coefficient) are NOT curriculum and are permitted.
>
> TUNING TARGET RECIPE (mutate THIS actual recipe — NOT pristine training_config.py
> defaults). pure_rl-B0 recipe:
> - rl_config: entropy_cost=0.000172, learning_rate=0.000846, discounting=0.9908,
>   gae_lambda=0.9359, batch_size=10240, unroll_length=20, num_timesteps=5e8
> - restore_checkpoint_path: .../Go1NavigationForestEnvV5_20260409_014959/training/checkpoints/000402739200
> - optuna best_params used.
> Anchor = state/anchors/pure_rl.json, composite_weighted 83.0 (single-seed,
> non-provisional, 6 densities). Per-density: 0.01:100 | 0.02:100 | 0.04:96 | 0.08:87 |
> 0.12:69 | 0.16:73. Mechanism of interest = the δ=0.12→0.16 high-density cliff.
>
> QUESTION: Propose ONE experiment attacking tuning within constraint on this PPO
> baseline. Per §5, hyperparameters/schedules ONLY. Return: category, motivation,
> concrete config (which knob(s) change, from what to what, relative to the pure_rl-B0
> recipe above; single clean A/B preferred), expected outcome (which metric/density band
> should move, by how much vs the pure_rl anchor 83.0, and why), expected_falsification
> (one sentence). anchor_reference = the pure_rl batch-0 card id, i.e. "pure_rl-B0". The
> 1+2 seed staging protocol applies. If no compelling proposal exists, say so and propose
> skipped with reason.

## kkanbu response
> Run it. Category: single-axis optimization-schedule tune — entropy-coefficient magnitude
> on the PPO recipe. Motivation: B0's entropy_cost=0.000172 is essentially zero, so the
> policy has almost no incentive to keep exploring, and my whole research instinct says the
> OOD shoulder (δ=0.12→0.16, 69→73) is exactly where a too-greedy, density-memorizing policy
> shows its seams. Higher training-time entropy is the cheapest, most-attributable lever
> that could push the policy toward a genuinely density-invariant decision circuit rather
> than one that's just overfit to δ=0.04. I want a clean A/B precisely because breadth of
> comparable trials is how a real signal separates from run-to-run luck — so entropy ALONE,
> no co-varying the trust-region clip. If I touched clip too I'd never know which knob moved
> the shoulder, and a confounded result tells me nothing about WHY.
>
> Concrete config: keep every other knob at B0 (LR=0.000846, disc=0.9908, gae_lambda=0.9359,
> batch=10240, unroll=20, timesteps=5e8). Change one thing: entropy_cost from 0.000172 →
> 0.005 held constant for the run (roughly a 30× raise to a still-modest absolute level;
> constant, not annealed, so the lever is one number and fully attributable). Apply it as a
> restore-continuation from the SAME ...014959 checkpoint B0 used — that's the most
> attributable design, since the only delta from the anchor is the entropy coefficient on
> the continuation phase, not a fresh-init confound. Expected outcome: the OOD shoulder
> densities (δ=0.12 and 0.16) should move up — I'd expect the composite to clear ~85+ vs the
> 83.0 anchor, with the 0.12 band (the weak point at 69) gaining the most, because that's
> the band where greedy exploitation should hurt invariance most. The in-distribution bands
> (0.01–0.04, already 96–100) I expect to be roughly flat or trade a point or two of
> late-training variance. expected_falsification: 'The hypothesis that raising PPO
> entropy_cost induces a more density-invariant circuit is FALSIFIED if the δ=0.12 and
> δ=0.16 success bands do not rise by at least ~+4 points over the pure_rl-B0 anchor (69→73)
> under the 1+2 seed staging.' One honest caveat to myself: if the shoulder lifts but ONLY
> because higher entropy bought broader state-space coverage rather than an actual invariant,
> that's the Chollet worry biting — so I'd want the per-density shape, not just the composite,
> to tell me whether this is genuine generalization or coverage in disguise.

## Status
- Slot covered: yes
- Skipped this turn (with reason): no
- Reopen candidates resolved: n/a (none existed — first batch of stream)
- Extra context kkanbu requested: none

## Immutables self-check (run on the returned config)
1. Perception LIDAR only: config changes only entropy_cost; V5 75D LIDAR obs untouched — OK
2. Locomotion frozen: navigation PPO training only; loco checkpoint never touched — OK
3. Environment fundamentals: no env change; physics/30×30 room/obstacle-gen unchanged — OK
4. Eval pipeline: six-density sweep unchanged; only a training knob changes — OK
5. Training-data scale: on-policy PPO, no demo-set scale-up; num_timesteps=5e8 same as B0 — OK
6. Core MLP (512,256,128): no architectural change; policy/value heads unchanged — OK
7. Env = V5: restore-continuation from the V5 ...014959 checkpoint, same env — OK
8. No curriculum: entropy_cost is an explicitly-permitted optimization knob, held CONSTANT
   at 0.005 (not a density schedule); δ=0.04, room, reward weights, goal dist fixed across
   steps — OK
=> All 8 clear. Proceed to break.
