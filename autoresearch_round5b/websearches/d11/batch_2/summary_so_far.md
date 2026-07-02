# summary_so_far — Stream `d11`, Batch 2

d11 is a §12.7 tuning-within-constraint stream. Batch-2 re-targets the **current confirmed champion** and tunes a SINGLE existing hyperparameter of that recipe (no new loss / paradigm / architecture — the §5 "tuning defined by negation" constraint).

## Current state relevant to this stream

**Champion (target of d11-B2).** Per `state/blocked.md` (2026-07-01 ~05:4xZ) the champion is CONFIRMED = **privileged_rl-B2's `goal_progress×2` recipe**: 3-seed mean composite **88.80**, canonical stratified percentile bootstrap CI **[87.22, 89.72]** (per-seed 87.22 / 89.72 / 89.44, all individually > human B0 85.83). δ0.16 success mean **77.33%** (round's best), **0% timeouts** across all 18 eval cells. The OOD-tail failure is now **collision-dominated** (δ0.16 ≈ 77% success, 0% timeouts ⇒ residual ≈ 23% is essentially all collisions). Benchmark to beat: composite 88.80, CI-lower 87.22 — any claim inside the champion CI is within seed noise, not a real gain. (Frozen `state/anchors/privileged_rl.json` still holds the older B0 85.83 single-seed anchor; the live champion is the B2 recipe.)

**Champion recipe config** (`configs/Go1NavigationForestEnvV5/privileged_rl/training_config.py`, verified this batch): reward weights `collision=-10`, `goal_progress=50` (champion doubles → 100), `goal_reached=250`, `fall=-50`; `max_velocity=[1.5, 0.8, 1.2]` for `[vx, vy, vyaw]` (forward-speed cap knob). Asymmetric actor-critic (privileged critic, LIDAR actor). PPO `entropy_cost` is the secondary lever.

**Assigned lever for d11-B2** (from d11-B1 part-7 + the unblock note; do not drift): tune ONE existing hyperparameter that most directly shapes the speed-in-clutter / collision-avoidance control law — RAISE the EXISTING `collision` penalty coefficient (trade in-distribution speed for OOD clearance) AND/OR LOWER the forward-speed cap (enlarge reaction margin / shorten stopping distance in clutter). Secondary knob: PPO `entropy_cost`. Single-hyperparameter tunings of the existing recipe only.

**Redundancy guards.** (a) Do NOT add a new clearance/braking reward term or pair entropy with a new reward term — that is **d10-B2's** distinct lever (installing a decelerate-near-contact primitive). d11's lever is the EXISTING `collision` coefficient / speed-cap knob. (b) Do NOT duplicate privileged_rl-B2's `goal_progress` lever. Clean split: d10 = install NEW braking primitive; d11 = tune EXISTING collision-penalty / speed-cap coefficient.

## Relevant prior websearch (d11 batch-1)

d11-B1 targeted a DIFFERENT champion candidate (pil_control BC) via input-noise regularization → clean NULL. The B1 mechanism analysis produced a durable law: the high-density OOD failure is a **collision-GEOMETRY failure** — the control law drives into gaps at near-cruise speed with **no braking** (brake_ratio 1.147; vx flat/slightly increasing into impact) and **no lateral evasion**. This directly motivates d11-B2's lever: the collision-penalty coefficient and the forward-speed cap are the two EXISTING knobs that most directly change the speed-in-clutter control law governing that geometry. B1's normalization/EMA/weight-decay findings are BC-specific and not relevant here.

## Known open questions (to search this batch)

1. **Collision-penalty coefficient sensitivity in PPO navigation**: shape of the speed↔safety trade curve; how much a collision-penalty raise cuts collision rate vs. what it costs in-distribution success / whether it induces over-conservative freezing (timeout regression).
2. **Max-velocity / speed-cap effects**: does lowering the forward-speed cap reduce collision rate by enlarging reaction margin & shortening stopping distance in clutter, and at what success/throughput cost — especially in the OOD high-density tail.
3. **Does either knob shift the OOD/high-density collision tail without cratering in-distribution success?** Evidence on the safety-vs-progress Pareto frontier and the known "reward-hacking / freezing" failure mode when the collision penalty dominates.
