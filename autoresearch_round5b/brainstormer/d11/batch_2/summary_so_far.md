# Summary So Far — Brainstormer, Stream `d11`, Batch 2

## 1. This stream-batch's websearch findings
Source: `websearches/d11/batch_2/report.md` + `iteration_3.md` (fresh, resolved-champion).
- **Two §5-legal single knobs, both with interior optima.** RAISE the existing `collision` coefficient (from −10) to restore the safety side of the ratio, OR LOWER the ~0.75 m/s effective forward-speed cap (`max_velocity` vx) to enlarge reaction margin / shorten stopping distance in clutter. Field studies show an INTERIOR optimum: balanced → ~98% success, over-penalized → over-caution collapse to ~22% (websearch iter 1/3; https://www.preprints.org/manuscript/202510.2185).
- **The speed-cap knob's documented cost is throughput, not a collision/timeout regression.** Quadruped study: increasing avoidance weight "significantly improved safe navigation but at the cost of slightly slower task completion"; legged nav historically bounded velocity <1.0 m/s for safety (iter 3; https://pmc.ncbi.nlm.nih.gov/articles/PMC11902496/ , https://arxiv.org/abs/2401.17583). Above a "safety speed limit," reaction time is insufficient to avoid (iter 1; https://arxiv.org/pdf/2102.08417).
- **Freezing headroom exists.** The champion has **0% timeouts in all 18 cells** → it sits well INSIDE the interior optimum, far from the over-caution/freezing wall, so a raise/lower step has room before the documented stay-in-place failure appears. Still monitor low-density (in-distribution) success + any timeout uptick as the over-caution signature (websearch "For the brainstormer").
- **`entropy_cost` is the legal secondary fallback but DIFFUSE** (acts via exploration breadth / policy sharpness), weaker-signal than the two direct collision-geometry levers (iter 3).

## 2. Project conventions for this stream (verbatim)
program.md **§5 "Tuning (streams 10-11) defined by negation"**:
> "No new losses, no new paradigms, no architectural changes. Network core immutable. Any other hyperparameter is fair."
> "Batch-1 of each tuning stream grinds a fixed baseline paradigm assigned upfront; later batches re-target the current champion (§4.5, §12.7). Streams 10 and 11 may share or diverge on their target."

program.md **§12.7 d10–d11**:
> "**Later batches re-target the current champion** = the highest-composite `complete` card across all streams at brainstorm time … Tuning still touches only hyperparameters, so any champion … is a legal target (grind its hyperparameters, not its architecture)."
> "Eval pipeline immutability applies here too (§5) — d10-d11 has no carveout to 'fix' eval bugs locally."

program.md **§5 immutable relevant to the knob**: "Optimization-side schedules (LR, warmup, batch size, exploration noise / entropy coefficient) are permitted — these are not curriculum." Reward weights and command bounds are held constant across training steps (no schedule).

## 3. Within-stream prior cards (R5)
- **d11-B1** (`experiment_cards/d11/batch_1/B1.json`), category tuning-within-constraint / BC obs-noise. Verdict: **clean NULL / FALSIFIED** — added `obs_noise_std=0.05` to the `pil_control-B0` BC recipe; 3-seed composite 79.11 vs anchor 78.72 (Δ +0.39, CI overlaps anchor). 3-turn mechanism analysis proved the ceiling is the EXPERT'S action repertoire ({forward-at-cap, yaw-only steering}, dead lateral channel, no braking) — no pure-BC hyperparameter can add evasive OUTPUTS absent from the targets. `reopen_candidate: false`.
- **d11-B1 part 7 explicitly pre-scoped this batch**: "If the champion is an RL paradigm (privileged_rl/d10 — the likely case), tune the hyperparameter that most directly shapes the speed-in-clutter / collision-avoidance control law: the EXISTING collision-penalty reward coefficient … raise it … and/or the max forward-speed cap (lower the ~0.75 m/s cruise cap to enlarge reaction margin / shorten stopping distance in clutter); a secondary lever is PPO entropy_cost." This batch-2 direction is a direct continuation of B1's opened gap.
- No d11-specific anchor JSON exists (d11 is a tuning stream; it references other streams' champions).

## 4. Cross-stream R5 cards relevant to this stream
- **CHAMPION / TARGET — privileged_rl-B2** (`experiment_cards/privileged_rl/batch_2/B2.json`): the confirmed cross-stream champion. Recipe = B1 enriched/asymmetric-critic (+16D critic-only clearance descriptor, actor LIDAR-only 75D, restore=None from-scratch) with the single mutation `goal_progress: 50→100`. Config `configs/Go1NavigationForestEnvV5/privileged_rl/training_config.py`: `collision=-10`, `goal_reached=250`, `fall=-50`, `max_velocity=[1.5, 0.8, 1.2]` (vx cap 1.5 nominal, ~0.75 m/s effective), rl_config {entropy_cost=0.0112, lr=5e-4, discounting=0.9951, gae_lambda=0.9542, batch_size=6400, unroll=25, num_envs=256, num_timesteps=5e8}, action_history_len=3. **3-seed composite 88.80, bootstrap CI [87.22, 89.72]** (per-seed 87.22/89.72/89.44, all > B0 85.83). δ0.16 success **77.33%**, **0% timeouts in all 18 cells** → residual OOD failure (~23% at δ0.16) is **collision-GEOMETRY dominated** (δ0.16 collision 22.67%, δ0.12 13.33%; both cells 0% timeout).
- **d10** (sibling tuning stream, `experiment_cards/d10/batch_1/B1.json` only; no batch-2 yet): per orchestrator, d10-B2's distinct lever is a NEW clearance/braking reward TERM (and entropy-with-a-new-term). Redundancy guard: d11-B2 must stay to EXISTING-coefficient tuning only — no new term.

## 5. Reopen candidates in this stream
None. d11-B1 is `reopen_candidate: false`.

## 6. What is UNKNOWN
- **Which single existing knob most efficiently converts the champion's collision-geometry residual into OOD success, without re-opening the mid-band timeout the champion just eliminated?** The champion's whole gain (0% timeouts everywhere, δ0.16 → 77.33%) came from DOUBLING `goal_progress` to densify the progress gradient. RAISING `collision` would re-weight toward caution and directly ANTAGONIZE that mechanism (risking a return of the mid-band timeout tax) — a coupling risk. LOWERING the `max_velocity` vx cap is ORTHOGONAL to the reward ratio (leaves goal_progress×2 intact) and attacks the collision geometry directly (reaction margin / stopping distance).
- **How much of the "throughput cost" of a lower speed cap is actually invisible to the composite metric?** The composite scores SUCCESS RATE at each density, not completion time. A slower cruise is free to the metric as long as episodes still complete within the 3000-step (~60 s) budget — and the champion has 0% timeouts with large slack. The open question is how far the vx cap can be lowered before long-distance goals (~20–25 m per d11-B1's distance-stratified read) start crossing the time budget (the over-caution/timeout signature).
- **How large a step stays interior?** Field evidence says lower vx "only modestly." Unknown is the exact δ0.16 collision reduction per unit speed cut, and whether a modest cut moves the composite past the champion CI-lower 87.22.
