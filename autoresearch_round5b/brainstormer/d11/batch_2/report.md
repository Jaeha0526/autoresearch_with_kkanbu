# Brainstormer Report — Stream `d11`, Batch 2

**Stream**: d11
**Batch**: 2
**Total iterations**: 1
**Slot filled**: yes
**Reopen candidates resolved**: n/a (none)

## Slot
- **Category**: tuning-within-constraint / RL command-space single-hyperparameter — LOWER the existing forward-speed cap `max_velocity` vx on the confirmed champion recipe.
- **Motivation**: The current champion **privileged_rl-B2** (3-seed composite **88.80**, CI **[87.22, 89.72]**) has **0% timeouts in all 18 cells** but a **collision-GEOMETRY-dominated** OOD residual (δ0.16: 22.67% collision, success 77.33%; δ0.12: 13.33% collision). Its win came from doubling `goal_progress` (50→100) to densify the progress gradient. RAISING `collision` (the menu's other primary lever) would re-weight toward caution and ANTAGONIZE that mechanism, risking re-opening the mid-band timeout the champion just eliminated. LOWERING the vx cap is ORTHOGONAL to the reward ratio (leaves goal_progress×2 and collision=−10 untouched) and attacks the collision geometry directly — larger reaction margin / shorter stopping distance in clutter — at a throughput cost the success-rate composite largely does not charge for (given the 0%-timeout slack against the ~60 s episode budget). Continues d11-B1's explicitly pre-scoped part-7 direction for an RL champion.
- **Concrete config**: Fork the **privileged_rl-B2 champion build** verbatim (B1 enriched/asymmetric actor-critic +16D critic-only clearance descriptor; actor LIDAR-only 75D; restore=None from-scratch; rl_config {entropy_cost=0.0112, lr=5e-4, discounting=0.9951, gae_lambda=0.9542, batch_size=6400, unroll=25, num_envs=256, num_timesteps=5e8}; action_history_len=3; core MLP (512,256,128); **KEEP `goal_progress=100` and `collision=−10`**). In `configs/Go1NavigationForestEnvV5/privileged_rl/training_config.py` `command_config.max_velocity`, make EXACTLY ONE change: **`[1.5, 0.8, 1.2] → [1.2, 0.8, 1.2]`** (vx 1.5→1.2, a 20% cap cut; vy 0.8 and vyaw 1.2 UNCHANGED). Value held constant across all training steps (NOT a schedule). Eval config byte-identical to B2 (per-stream privileged_rl V5 eval config, six-density sweep, XLA determinism flags, L40S tier — the champion's measurement tier, fair comparison). Infra: **venv_rl** (brax 0.13.0 / jax 0.8.1, NOT the shared venv), absolute locomotion-checkpoint path, highest-numbered-checkpoint select (brax PPO writes numbered step dirs). 1+2 seed staging (seed 1 first; gate to seeds 2,3 unless seed-1 composite < 10%).
- **Expected outcome**: composite (per-density success rate, weighted) rises from 88.80 toward **~90** (Δ ≈ **+1 to +2 pp**), concentrated in the up-weighted OOD cells — δ0.16 collision 22.67% → ~15–18% (success 77.33% → ~82–85%, weight 2.5) with a smaller δ0.12 gain (weight 2.0) — while in-distribution δ0.01–0.04 stay ~flat (~99%; slower cruise does not reduce success there) and timeout stays 0% (comfortable margin vs the 3000-step / ~60 s budget for the longest ~20–25 m goals). Net move attributable to the single vx-cap cut.
- **Expected falsification**: Hypothesis H (lowering the champion's forward-speed cap vx 1.5→1.2 enlarges the reaction margin and converts OOD collision residual into success) is FALSIFIED if the 3-seed composite mean does NOT clear the champion CI-lower **87.22** (no real gain over privileged_rl-B2), OR if the over-caution signature appears — in-distribution δ0.04/δ0.08 success drops AND timeout rate rises above 0% (the speed cut pushed the policy past the interior optimum into completion-failure).
- **Immutables self-check**: pass — all 8 §5 immutables respected (positive evidence recorded in iteration_1.md §"§4.5 Immutables self-check"). Key point: the knob is a fixed COMMAND-clip bound (vx=1.2 held constant across all training steps), so it is neither a reward-weight change, an architecture change, nor a curriculum/training-distribution schedule; actor stays LIDAR-only 75D, loco frozen, env V5, eval config byte-identical to B2.
- **Anchor reference**: `"privileged_rl-B2"` (current cross-stream champion card; bar = its composite 88.80 / CI-lower 87.22, per §12.7 later-batch re-target).
- **Source iteration**: [iteration_1.md](iteration_1.md)

## Reopen candidates (this stream, prior batches)
| Candidate | Verdict (retry / drop) | Eased conditions if retry | Source iteration |
|---|---|---|---|
| (none — d11-B1 `reopen_candidate: false`) | n/a | n/a | n/a |

## Skipped slot (if applicable)
n/a — slot filled.

## Summary table
| Slot | Category | Proposal one-liner | Status (filled/skipped) |
|---|---|---|---|
| 1 | tuning-within-constraint / RL command-space single knob | Lower champion privileged_rl-B2's `max_velocity` vx 1.5→1.2 (single knob) to enlarge reaction margin and cut the collision-geometry OOD residual; bar = champion CI-lower 87.22 | filled |
