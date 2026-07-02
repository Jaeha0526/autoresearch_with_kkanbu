# Brainstormer Report — Stream `d10`, Batch 2

<!-- Persisted by orchestrator from brainstormer inline return; native Write for report .md blocked this round (batch-2 persist convention). -->

**Stream**: d10
**Batch**: 2
**Total iterations**: 1
**Slot filled**: yes
**Reopen candidates resolved**: n/a (none)

## Slot
- **Category**: tuning within constraint — add a potential-based (PBRS), velocity-coupled clearance/braking reward TERM to the confirmed champion recipe.
- **Motivation**: The champion `privileged_rl-B2` (goal_progress×2, 3-seed composite 88.80, CI [87.22, 89.72]) has a δ0.16 residual that is **collision-dominated with 0% timeouts**. d10-B1 *proved* the underlying mechanism — a density-blind, **brakeless** commit law (pre-event decel ratio >1 in every seed; robot hits obstacles at full ~1.5 m/s) — and *proved* that exploration-only levers (entropy, obs-noise) are variance-bound at δ0.16 (they redistribute variance, never install deceleration). The only §12.7-legal lever that directly attacks the proven mechanism, and is disjoint from d11 (coefficient/speed-cap) and privileged_rl-B2 (goal_progress), is a NEW velocity-coupled clearance/braking term.
- **Concrete config**: Verbatim champion `privileged_rl-B2` recipe — asymmetric actor-critic (LIDAR-only 75D actor, +16D privileged-clearance critic), `goal_progress=100`, `collision=-10`, `boundary=-0.5`, `entropy_cost=0.0112` (**KEPT**, explicit decision), `max_velocity=[1.5,0.8,1.2]`, restore=None, `num_timesteps=5e8`, core MLP (512,256,128) — PLUS **one** new reward component `clearance_braking` = `discounting·Φ(c′) − Φ(c)` (PBRS, Ng 1999), where `Φ(c)` (c = signed min-surface clearance) is normalized to `[−1,0]`, exponential near-contact (`τ=0.25`), and **gated to `c < b = boundary_safety_margin = 0.5 m`** (zero in free space). `reward_config.scales.clearance_braking = 2.0` (modest: ~0.3/step near contact at full speed — comparable to `boundary`, far below `goal_progress`/`collision`). Implemented by mirroring the env's existing potential-based `goal_progress` idiom (store `previous_min_clearance` in `info`, reuse `global_min_clearance` geometry → NO data regen). Env edit confined to the d10 worktree (isolation → no cross-stream contamination). venv_rl (brax 0.13.0 + jax 0.8.1); eval pins L40S + absolute loco checkpoint + det flags. 1+2 seed staging (§4.4). Builder smoke-test: log per-step `clearance_braking` magnitude, confirm O(0.1–0.4) near contact (guards the task-collapse mode). Mechanism verification post-eval: `tools/braking_primitive_approach_probe.py` — brake ratio and pre-event decel ratio must drop **below 1** (tool docstring lines 15-23; note the websearch summary inverted this).
- **Expected outcome**: Braking primitive installed → δ0.16 collision losses and cross-seed variance drop; δ0.16 success rises 77.33% → **~82–86%**, δ≤0.04 holds ≥95%, timeouts stay ~0. 3-seed weighted composite rises 88.80 → **~90–92**, with **CI-lower clearing the champion CI-lower 87.22**.
- **Expected falsification**: The hypothesis that a potential-based velocity-coupled clearance/braking reward term installs a decelerate-near-contact primitive that improves the champion's δ0.16 OOD survival is FALSIFIED if, across ≥3 det-flag seeds, the weighted composite does not exceed the champion CI-lower (87.22), OR the braking probe shows pre-event decel ratio ≥1 at δ0.16 (no deceleration installed), OR the δ0.16 timeout rate rises materially above ~0 (over-caution regression trading collisions for timeouts).
- **Immutables self-check**: pass — all 8 §5 immutables respected. (1) LIDAR-only actor obs unchanged; braking term computed from ground-truth clearance in the REWARD, same privileged geometry as existing boundary/collision costs. (2) Loco frozen, no gradients in. (3) Env fundamentals (physics/room/obstacle-gen) untouched; only a reward shaping term added, explicitly permitted by §5 "Reward structure (RL only) — shaping terms." (4) Eval pipeline identical. (5) No demo data / no regen / no 10× scale. (6) Core MLP (512,256,128) unchanged; reward-term add is not architectural. (7) Env = Go1NavigationForestEnvV5, no variant. (8) No curriculum — training δ fixed 0.04; term weight (2.0) and entropy (0.0112) constant across all training steps (not scheduled); activation is state-dependent, not step-dependent.
- **Anchor reference**: `"privileged_rl-B2"` (later-batch tuning re-targets the current confirmed champion card, ADR 0009/0012; composite 88.80, CI-lower 87.22 = the improvement bar).
- **Source iteration**: [iteration_1.md](iteration_1.md)

## Reopen candidates (this stream, prior batches)
| Candidate | Verdict (retry / drop) | Eased conditions if retry | Source iteration |
|---|---|---|---|
| (none) | n/a | n/a | n/a |

## Skipped slot (if applicable)
n/a — slot filled.

## Summary table
| Slot | Category | Proposal one-liner | Status (filled/skipped) |
|---|---|---|---|
| 1 | tuning within constraint (reward shaping) | Add a PBRS, velocity-coupled clearance/braking reward term (gated to d_safe band, scale 2.0, entropy kept at 0.0112) to the champion privileged_rl-B2 recipe to install a decelerate-near-contact primitive and cut δ0.16 collisions | filled |
