# Iteration 1 — Stream `offline_rl`, Batch 2

## Prompt to kkanbu
You are designing the SINGLE experiment slot for stream `offline_rl`, batch 2, of the Round-5a autoresearch loop. Below is the packaged context (summary_so_far.md verbatim), then the program.md §5 immutables you must design within, then the question.

=== summary_so_far.md (verbatim) ===
# Summary So Far — Brainstormer, Stream `offline_rl`, Batch 2

## 1. This stream-batch's websearch findings
- PRECONDITION, NON-NEGOTIABLE (kkanbu in websearch): fix checkpoint selection FIRST. The B1 result is contaminated by a 50k/80k/100k cross-seed best-step confound (the earlier-step seed scored highest on the tail; q_mean sign-flips). kkanbu leans toward replacing value-magnitude best-step selection with a value-STATISTICS filter — pin the step minimizing avg-Q + Q-variance over final iterations (Kumar offline-RL-workflow heuristic), applied identically across seeds — preferred over corrected-Bellman-error ranking (the Bellman paper rendered only at abstract depth; the Q-statistics filter is cheaper and trivially cross-seed comparable).
- PRIMARY lever (kkanbu's lean): reward-SCALE (RS-LN). A single multiplier on the reward signal, DISTINCT from the +10 sparse magnitude, exploiting the already-on use_layer_norm=True. Mechanism is monotone (larger scale + LN -> NTK-dissimilarity -> downward extrapolation of inflated OOD Q); sparse-reward navigation (AntMaze-Ultra ~+280%) is the literature's biggest-win regime. Tested range c_reward 1->100 (up to 1000 on AntMaze); helps IQL specifically (PARS's infeasible-action penalty does NOT help IQL, so reward-scale is the IQL lever).
- SECONDARY / held follow-up lever: expectile tau. The natural critic-conservatism knob, but kkanbu holds it because it is NON-monotone: the B1 inflation signature pulls tau DOWN (tame over-optimistic Q) while batch-1's "milder conservatism helps OOD" pulls it UP; risk of overreading a single sweep.
- DESIGN CAUTION (kkanbu): ensure the value-stability checkpoint filter and the reward-scale knob do not interact to re-confound the cross-seed comparison (reward-scale changes Q magnitudes, which the avg-Q filter reads — make the filter's criterion scale-invariant, or normalize). Keep reward-scale strictly a multiplier, not a change to the +10 goal magnitude.

## 2. Project conventions for this stream (program.md §12.3)
- Action space: 3D body-frame velocity (v_x, v_y, v_yaw) for every offline-RL algorithm. None output a trajectory.
- Trainers wired: IQL, CQL. TD3+BC/AWR/AWAC need a trainer wire-up (in scope only if the slot includes it, subject to SLURM-ALGO cap).
- Reward shaping: computed from observations at training time (sparse_goal(+10) + dense_distance_shaping + collision_penalty).
- Known constraint: expert-only demos limit what offline RL learns beyond BC; consider hybrid offline->online or data-augmentation if pure offline plateaus.
- Core-MLP: B1 already ported the IQL actor onto the (512,256,128) core (attention auxiliary); B2 inherits that compliant baseline. use_layer_norm=True is already on.

## 3. Within-stream prior cards
- offline_rl-B0 (human-seeded anchor): IQL mixed-quality (A*-path_following, f21 dataset 21% failures), expectile 0.7 / temp 3.0, lr 3e-4 cosine, batch 256, 600k steps, use_layer_norm=True. 3-seed anchor (non-provisional): composite 62.98, CI [60.44, 65.94], per-density 0.01:98.7 / 0.02:97.7 / 0.04:92.7 / 0.08:67.3 / 0.12:44.7 / 0.16:35.0. Tail mean (0.12,0.16) = 39.84.
- offline_rl-B1 (complete, parts 1-7): SOLE axis = port the IQL actor onto the (512,256,128) core, all B0 hyperparams frozen, k=0. Verdict: 3-seed WITHIN-NOISE NULL — composite 61.46 [58.83,66.44] vs anchor 62.98; tail mean 39.50 (washed out). Mechanism: actor width is NOT the IQL bottleneck — the CRITIC is corrupt. Q-inflation peaks 281/248/488 vs sparse +10 reward, sign-flips across steps, negative selected-step q_mean on seed 2. delta=0.16 tail mode = local trapping (path-stretch < 1: 0.59/0.78/0.90) + persistent ~86 deg heading-misalignment (~1.5 rad, flat across checkpoints), timeout-dominated (30/50/46%), speed preserved. Checkpoint-timing confound: 3 seeds early-stopped at non-comparable best-steps (50k/80k/100k); best_step <-> 0.16-tail corr -0.99 (n=3). B1 part-7 prescribes B2: kill the checkpoint confound first, then sweep ONE critic-targeting knob, falsifier = tail must RISE AND heading-misalignment + sub-1 path-stretch must shrink.

## 4. Cross-stream cards relevant
None inform this slot.

## 5. Reopen candidates
None.

## 6. What is UNKNOWN
1. Is the delta=0.16 tail failure a property of the LEARNED critic or of the recipe that produces it? B1 showed the failure signature is SHARED across every checkpoint and untouched by actor capacity.
2. Can a single B0-frozen critic-side knob stabilize Q (stop the 281-488 inflation + sign-flips) AND move the tail? Websearch leans reward-scale over expectile tau.
3. The checkpoint-selection confound MUST be resolved before any critic-knob read is interpretable. What value-independent / value-statistics cross-seed step-pinning rule replaces value-magnitude best-step selection, kept scale-invariant so it doesn't re-confound with a reward-scale change?
4. Single-axis attribution: if the proposal couples a checkpoint-selection methodology fix with a reward-scale sweep, is that one axis (a confound-removal precondition + the lever) or two? Your call.
5. The falsifier must be mechanism-level: a composite/tail lift is NOT enough — the d=0.16 tail must RISE AND the trapping signature (sub-1 path-stretch + ~86 deg heading-misalignment) must shrink. Beat-bar is the anchor CI upper 65.94; weight is on 0.12/0.16, so report per-density tail.

=== program.md §5 immutables (you MUST design within these — do not vary any) ===
Your proposal MUST respect these program.md §5 immutables. Do not design an experiment that varies any of them:
1. Perception: LIDAR only — no depth, camera, or RGB features.
2. Locomotion frozen — the joint-controller checkpoint is read-only; no fine-tuning, no gradients into it.
3. Environment fundamentals fixed — physics, the 30×30 m room, and obstacle-generation logic.
4. Evaluation pipeline fixed — the six-density sweep with the fixed composite weighting; only the target density varies.
5. Training-data scale fixed — ~10k-scale demos; no 10× scale-up.
6. Core MLP (512, 256, 128) immutable — auxiliary modules around it are free.
7. Env = Go1NavigationForestEnvV5 — not V3, not a new variant.
8. No curriculum — training-time obstacle density (δ=0.04), room size, obstacle params, reward weights, and goal distribution stay fixed across training steps within a run. Optimization-side schedules (LR, warmup, batch size, exploration noise / entropy coefficient) are NOT curriculum and are permitted.

=== QUESTION ===
Propose one experiment in offline RL. Hit a specific mechanism — e.g., constraint formulation (IQL expectile/temperature vs CQL value-penalty vs TD3+BC bc_alpha sweep) or data-side / hybrid axis (offline→online: BC-init then PPO finetune; or AWR/AWAC). Reuse the existing 10k-scale demo dataset; do not regenerate.

Return: category, motivation, concrete config (algorithm, the precise axis + value(s), what stays B0/B1-frozen, what differs from existing work), expected outcome (which metric should move, by how much vs this stream's own anchor offline_rl-B0 composite 62.98 / CI upper 65.94 / tail mean 39.84, and why), and expected_falsification (one sentence: 'Hypothesis H about stream offline_rl is FALSIFIED if metric M does not move by Δ' — and per the B1 mechanism bar, the falsifier should be mechanism-level: the d=0.16 tail must RISE AND the trapping signature must shrink, not just the composite). The 1+2 seed staging protocol applies. anchor_reference for this paradigm stream is null.

If you need more context (e.g. specific numbers from B1's rollout analysis, the iql_trainer reward-scaling plumbing, or what's already in the codebase), say exactly what you need. If no compelling proposal exists, say so explicitly and propose `skipped` with reason.

## kkanbu response
Category: critic-side constraint formulation — reward-scale (RS-LN) on IQL, gated behind a value-statistics checkpoint-selection fix.

Motivation: B1 told me cleanly what the bottleneck is NOT — actor width washed out. The critic is corrupt: Q-inflation 281/248/488 against a +10 sparse reward, sign-flips, a negative selected-step q_mean on seed 2. That's not noise, that's a recipe producing a brittle critic. But I refuse to read a critic knob through a contaminated lens — the best_step↔0.16-tail correlation of −0.99 means the B1 tail signal is mostly a checkpoint-timing artifact, not mechanism. So the precondition comes first, non-negotiable: replace value-magnitude best-step selection with a scale-invariant value-statistics filter (pin the step minimizing normalized avg-Q + Q-variance over the final iterations, applied identically across seeds). I count the confound-removal + the single lever as ONE axis: the filter is a measurement precondition, not a second treatment — without it the lever read is uninterpretable, and that's exactly the kind of clean control I insist on so a surviving signal is genuinely the lever and not incidental.

Concrete config: IQL, restore-continuation on the B1-compliant (512,256,128) core, use_layer_norm=True already on. FROZEN at B0/B1: expectile 0.7, temp 3.0, lr 3e-4 cosine, batch 256, 600k steps, dataset (no regenerate), the +10 sparse goal magnitude, dense-distance + collision shaping weights. DIFFERS: (a) checkpoint selection switches to the scale-invariant Q-statistics filter; (b) ONE axis swept — c_reward ∈ {1 (control), 10, 100}, a pure multiplier on the assembled reward signal, NOT a change to the +10 goal magnitude. Crucially the filter criterion must be normalized so reward-scale's Q-magnitude change doesn't re-confound the cross-seed step-pin. I hold expectile tau OUT deliberately — it's non-monotone here (inflation pulls it down, B1's 'milder conservatism helps OOD' pulls it up), and sweeping a non-monotone knob off a single contaminated read is exactly the overreach my Occam instinct lures me into.

Expected outcome: the right primary metric is mechanism, not composite. I expect c_reward=100 + LN to drive NTK-dissimilarity → downward extrapolation of inflated OOD Q, so Q-inflation should collapse from the 281–488 range toward the ~+10 reward scale and the cross-step sign-flips should vanish. THAT is the result I actually care about. Downstream I'd expect the d=0.16 tail to rise meaningfully — call it +6–10pp on the tail mean (39.84 → high-40s) — with composite clearing the CI upper of 65.94, because the sparse-reward regime is where reward-scale wins biggest in the literature. But a score I can't explain mechanistically isn't a real result to me, so the tail lift only counts if it co-occurs with shrinking trapping: sub-1 path-stretch moving toward 1, and the ~86° heading-misalignment shrinking.

expected_falsification: Hypothesis (reward-scale stabilizes the IQL critic and that stabilization is what closes the OOD tail) about stream offline_rl is FALSIFIED if, under the scale-invariant checkpoint filter, the d=0.16 tail does not rise by ≥~+5pp AND the trapping signature does not shrink (path-stretch does not move toward ≥1 and heading-misalignment does not drop below ~1.5 rad) — even if Q-inflation falls, a tail that doesn't move means the corrupt critic was never the tail's cause.

[kkanbu graph confidence: 0.693; llm_confidence: 0.70; flagged: false]

## Status
- Slot covered: yes
- Skipped this turn (with reason): no
- Reopen candidates resolved: n/a (none exist for this stream)
- Extra context kkanbu requested: none (kkanbu produced a complete proposal on turn 1; it offered to request B1 rollout numbers / iql_trainer reward-scaling plumbing / codebase details but did not need them)

## Immutables self-check (§4.5 — positive evidence, all 8 §5 items)
1. LIDAR only: config leaves the V5 LIDAR-only obs untouched; reward-scale is a scalar multiplier on the reward, touches no perception input — OK.
2. Locomotion frozen: trains only the navigation IQL policy; no gradients into the loco checkpoint — OK.
3. Environment fundamentals fixed: no physics/room/obstacle-gen change — OK.
4. Evaluation pipeline fixed: the six-density sweep + fixed composite weighting are unchanged; the checkpoint-selection change is model selection (which training step to evaluate), not the eval sweep — OK.
5. Training-data scale fixed: reuses the existing f21 demo dataset, no regenerate, no 10× — OK.
6. Core MLP (512,256,128) immutable: inherits B1's compliant core; reward-scale is not an architecture change — OK.
7. Env = V5: unchanged — OK.
8. No curriculum: c_reward is a single fixed scalar applied uniformly to every transition for the whole run; it does NOT vary across training steps. δ=0.04, room, obstacle params, goal distribution stay fixed within a run (the multiplier differs only between runs, which §5 explicitly permits as reward-structure) — OK.
Result: all 8 clear → break the §4.4 loop at k=1.
