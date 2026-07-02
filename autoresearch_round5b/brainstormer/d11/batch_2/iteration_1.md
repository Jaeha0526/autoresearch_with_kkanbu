# Iteration 1 — Stream `d11`, Batch 2

## Design context considered
- **The UNKNOWNs (summary_so_far §6)**: which single existing knob converts the champion's collision-geometry OOD residual into success WITHOUT antagonizing the mechanism that made it champion; how much of a speed-cap cut is invisible to a success-rate composite; how big a step stays interior.
- **§12.7 governing convention (verbatim)**: "Later batches re-target the current champion = the highest-composite `complete` card across all streams … grind its hyperparameters, not its architecture." → the target is **privileged_rl-B2** (composite 88.80, CI [87.22, 89.72]), per the orchestrator's confirmed leaderboard.
- **§5 tuning-by-negation**: "No new losses, no new paradigms, no architectural changes. Network core immutable. Any other hyperparameter is fair." → single existing-hyperparameter mutation only.
- **Champion mechanism + residual**: 0% timeouts in all 18 cells; residual ~23% at δ0.16 is collision-GEOMETRY (δ0.16 collision 22.67%, δ0.12 13.33%). Its gain came from `goal_progress` 50→100 (densified progress gradient → recovered mid-band timeouts).
- **Websearch field evidence**: interior optimum in the collision:goal ratio (balanced ~98% vs over-penalized ~22% collapse); lowering the forward-speed cap enlarges reaction margin / shortens stopping distance with a THROUGHPUT cost, not a collision/timeout regression; a modest step only.
- **d11-B1 part-7 pre-scope**: "tune … the EXISTING collision-penalty reward coefficient … raise it … and/or the max forward-speed cap (lower the ~0.75 m/s cruise cap …); a secondary lever is PPO entropy_cost."
- **Redundancy guards (orchestrator)**: NOT `goal_progress` (privileged_rl-B2's lever); NOT a new braking/clearance term or entropy-paired-with-a-new-term (d10-B2's lever). Existing-coefficient tuning ONLY.
- **Immutables block (§4.5)** held in view for the self-check below.

## Proposal reasoning
The assigned lever menu is: (A) RAISE `collision` from −10 (modest re-balance), (B) LOWER `max_velocity` vx from 1.5, or (secondary) tune `entropy_cost`. I pick **(B) lower the vx cap**, for three converging reasons:

1. **Orthogonality to the champion's mechanism.** The champion's entire win is the `goal_progress` 50→100 doubling, which densified the progress gradient and eliminated the mid-band timeout tax (0% timeouts, all 18 cells). RAISING `collision` re-weights the reward toward caution — it directly ANTAGONIZES the densified-progress gradient and risks re-opening exactly the mid-band timeout the champion just closed (the over-caution collapse the websearch documents at ~22%). Lowering the vx cap is a COMMAND-space bound, orthogonal to the reward ratio: it leaves `goal_progress=100` and `collision=−10` untouched, so it cannot un-do the champion's mechanism. It attacks the collision geometry through a different channel (kinematics, not reward shaping).

2. **Mechanism-directness for a collision-GEOMETRY residual.** The residual is unambiguously collision, not timeout/fall (δ0.16: 22.67% collision vs 0% timeout). The failure is driving into gaps that close too tight. Reaction distance scales ~linearly with speed and braking distance ~with v², so a modest speed reduction yields a super-linear stopping-distance / reaction-margin improvement — the classic "safety speed limit" lever for legged nav (websearch iter 1/3). This is the most mechanism-aligned single knob for THIS failure.

3. **The metric barely charges for the knob's cost.** The websearch says the speed-cap's documented cost is throughput / "slightly slower completion," NOT a collision or timeout regression. Critically, the composite scores SUCCESS RATE per density, not completion time — so slower cruise is essentially FREE to the metric as long as episodes still finish within the 3000-step (~60 s) budget. The champion has 0% timeouts everywhere with large slack, so a modest cut buys OOD collision reduction at a cost the metric largely doesn't see.

**Sizing.** Field evidence: lower vx "only modestly" (too-small → efficiency drops; and too-slow risks pushing long-distance goals over the time budget → timeouts, the over-caution signature). Current `max_velocity=[1.5, 0.8, 1.2]`; vx cap 1.5 nominal (~0.75 m/s effective). I choose **vx 1.5 → 1.2** (a 20% cut of the cap; effective cruise ~0.75 → ~0.6 m/s). Sizing check against the time budget: d11-B1's distance-stratified read saw goals to ~20–25 m; at ~0.6 m/s effective, 25 m ≈ 42 s < the 60 s (3000-step × ctrl_dt 0.02) budget — a comfortable margin that keeps the change interior (away from the timeout wall) while a 20% speed cut still shortens reaction distance ~20% and braking distance ~36%. `vy` (0.8) and `vyaw` (1.2) are LEFT UNCHANGED — the single knob is the vx entry only. A more aggressive 1.5→1.0 (effective ~0.5 m/s) would push 25 m goals to ~50 s, uncomfortably close to the 60 s wall, so I reject it as risking a self-inflicted timeout regression.

**Alternatives weighed and rejected.**
- **RAISE `collision`** — legal and mechanism-plausible, but it antagonizes the champion's goal_progress×2 mechanism (re-opens mid-band timeout risk) and is the harder knob to size safely; deferred to a later d11 batch or to d10's distinct territory. Rejected as the less-clean single move for THIS champion.
- **`entropy_cost`** — legal secondary, but the websearch confirms its effect on collision safety is DIFFUSE (exploration breadth / policy sharpness), weaker-signal than a direct kinematic lever. Rejected as the primary.
- **Two-knob combo (lower vx AND raise collision)** — explicitly disallowed (single-hyperparameter tuning; §5 / orchestrator). Rejected.

**Attribution.** The mutation is applied on top of the **champion B2 recipe** (which RAN `goal_progress=100`, not the config-file default of 50), changing exactly the `command_config.max_velocity` vx entry 1.5→1.2 and NOTHING else — so any composite move is attributable to the speed-cap knob alone.

## Proposal
- **Category**: tuning-within-constraint / RL command-space single-hyperparameter (lower forward-speed cap `max_velocity` vx).
- **Motivation**: The champion (privileged_rl-B2, composite 88.80) has 0% timeouts in all 18 cells but a collision-GEOMETRY-dominated OOD residual (δ0.16: 22.67% collision, success 77.33%). Its gain came from `goal_progress`×2, which raising `collision` would antagonize. Lowering the vx cap is orthogonal to that reward mechanism and attacks the collision geometry directly (larger reaction margin / shorter stopping distance) — with a throughput cost the success-rate composite largely does not charge for, given the 0%-timeout slack.
- **Concrete config**: Fork the **privileged_rl-B2 champion build** verbatim (B1 enriched/asymmetric-critic +16D critic-only clearance descriptor, actor LIDAR-only 75D, restore=None from-scratch, rl_config {entropy_cost=0.0112, lr=5e-4, discounting=0.9951, gae_lambda=0.9542, batch_size=6400, unroll=25, num_envs=256, num_timesteps=5e8}, action_history_len=3, core MLP (512,256,128), KEEP `goal_progress=100` and `collision=−10`). In `configs/Go1NavigationForestEnvV5/privileged_rl/training_config.py` `command_config.max_velocity`, make EXACTLY ONE change: **`[1.5, 0.8, 1.2] → [1.2, 0.8, 1.2]`** (vx 1.5→1.2; vy, vyaw untouched). Held constant across all training steps (NOT a schedule). Eval config byte-identical to B2 (per-stream privileged_rl V5 eval config, six-density sweep, XLA determinism flags, L40S tier). Infra: venv_rl (brax 0.13.0 / jax 0.8.1), absolute locomotion checkpoint path, highest-numbered checkpoint select. 1+2 seed staging (seed 1 first; gate to seeds 2,3 unless seed-1 composite < 10%).
- **Expected outcome**: composite (success-rate metric) moves from 88.80 toward **~90** (Δ ≈ +1 to +2 pp), concentrated in the up-weighted OOD cells — δ0.16 collision 22.67% → ~15–18% (success 77.33% → ~82–85%), δ0.12 a smaller gain — while in-distribution δ0.01–0.04 stay ~flat (~99%, slower cruise doesn't reduce success there) and timeouts stay at 0% (headroom vs the 60 s budget). Net gain is attributable to the single vx-cap cut.
- **Expected falsification**: Hypothesis H (lowering the champion's forward-speed cap vx 1.5→1.2 enlarges the reaction margin and converts OOD collision residual into success) is FALSIFIED if the 3-seed composite mean does NOT clear the champion CI-lower **87.22** (i.e. no real gain over privileged_rl-B2) — OR if the over-caution signature appears: in-distribution δ0.04/δ0.08 success drops AND timeout rate rises above 0% (the speed cut pushed the policy past the interior optimum into completion-failure).
- **Anchor reference**: `"privileged_rl-B2"` (the current champion card; bar = its composite 88.80 / CI-lower 87.22, per §12.7 later-batch re-target).

## Status
- Slot covered: yes
- Skipped this turn (with reason): no
- Reopen candidates resolved: n/a (none; d11-B1 reopen_candidate=false)
- Immutables self-check: pass — see below

## §4.5 Immutables self-check (positive evidence, all 8)
1. **Perception LIDAR only**: actor observation is the unchanged LIDAR-only 75D (2 base + 64 LIDAR + 9 action-history); the knob is a command bound, adds no depth/camera — OK.
2. **Locomotion frozen**: `max_velocity` clips the velocity COMMAND the nav policy sends to the frozen loco checkpoint; no gradient enters loco, checkpoint read-only (referenced by absolute path) — OK.
3. **Environment fundamentals fixed**: physics, 30×30 m room, obstacle generation (intensity, boundary_safety_margin, shapes) all byte-identical to B2; `max_velocity` is the nav command-clip, not an env physics/obstacle parameter — OK.
4. **Evaluation pipeline fixed**: eval config byte-identical to B2 — same six-density sweep [0.01,0.02,0.04,0.08,0.12,0.16], same composite weighting/divisor, only target density varies — OK.
5. **Training-data scale fixed**: from-scratch brax PPO (restore=None), no demonstrations consumed; no 10× data scale-up — OK.
6. **Core MLP (512,256,128) immutable**: network unchanged (actor/critic cores identical to B2, 3D velocity output); a command-clip range is not an architecture change — OK.
7. **Env = Go1NavigationForestEnvV5**: unchanged (strategy="privileged_rl" on V5) — OK.
8. **No curriculum**: `max_velocity` vx=1.2 is held CONSTANT across all training steps (a single fixed value, NOT ramped/scheduled); training density δ=0.04, room size, obstacle params, reward weights (collision=−10, goal_progress=100 both kept), and goal distribution all fixed across steps. Lowering a constant command cap is not a training-distribution schedule — OK. (Also within §5's explicit allowance: it is neither a reward-weight schedule nor a curriculum; it is a fixed command bound.)

All 8 clear → proposal finalized.
