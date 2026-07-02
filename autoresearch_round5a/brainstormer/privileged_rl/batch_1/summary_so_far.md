# Summary So Far — Brainstormer, Stream `privileged_rl`, Batch 1

## 1. This stream-batch's websearch findings
Source: `autoresearch_round5a/websearches/privileged_rl/batch_1/report.md` (1 iteration, kkanbu signaled ENOUGH on turn 1).
- **Aim the whole modification at the δ=0.16 cell** — it is the only meaningful headroom (anchor 64% at weight 2.5); δ≤0.12 are near-ceiling (89–100%). Success target: "lift δ=0.16 without dropping δ≤0.12 below their current 89–100%."
- **Cheapest, lowest-risk lever = enrich the privileged critic (stay in asymmetric-AC).** Informed-AAC (arXiv:2509.26000, ICML 2026) shows the critic may receive privileged signals *beyond* current `privileged_state` (e.g. dense-obstacle geometry / nearest-k clearance distances) with unbiased gradients — but only *informative* features help (select by dependence / value-prediction informativeness). Asymmetric AC gave +35.5% zero-shot OOD generalization on DMControl-GB.
- **Second lever = clearance-aware reward shaping that "bites" only at tight gaps** — a graded clearance/collision penalty active near obstacles (CBF/duality narrow-space work, arXiv:2212.14199; reward-shaping arXiv:2002.04109) targets the high-density failure mode while leaving near-saturated easy densities undistorted.
- **Action-history k is a cheap third knob but unlikely to close the ~25-pt δ=0.16 cliff alone** (POMDP benchmarks arXiv:2508.00046: frame-stacking has diminishing returns vs recurrence; anchor already uses k=3). Treat k as secondary, not the headline. **Privileged-obs distillation = explicit FALLBACK** (heavier paradigm switch, risks eroding strong mid-densities).

## 2. Project conventions for this stream
Verbatim from program.md §12.2:
- "**Asymmetric actor-critic**: critic sees `privileged_state` (combined state + normalized waypoints); actor sees LIDAR + state only. There is no dedicated network file — the asymmetry is implemented env-side: the `strategy="privileged_rl"` switch in `src/navigation/envs/go1_navigation_forest_env_v5.py` (search `privileged_state`) exposes the extra state in `info`, and the standard PPO trainer wires the critic to read it."
- "**Privileged-obs distillation**: privileged-obs teacher policy → LIDAR-only student via behavior cloning / DAgger. Pipeline lives in `src/navigation/imitation/bc_trainer/`."
- "Reward weighting inherited from `pure_rl` defaults unless the card overrides."
- "Action-history length: `action_history_len` (k ∈ {0,1,2,3}) tunable per §5 — RL, obs/network auto-adapt, no data regen. Default **k=1**; may revert to k=3 per §13.6."
- Code ground-truth (`go1_navigation_forest_env_v5.py:213-218`): `privileged_state = concat([combined_state, info["normalized_waypoints"]])`; the env `info` already carries full obstacle geometry (`obstacle_positions`, `obstacle_shape_info`, `obstacle_orientations`, `obstacle_shape_types`) privileged-side, so adding nearest-k clearance to `privileged_state` is feasible without new perception.

## 3. Within-stream prior cards (R5)
Anchor: `state/anchors/privileged_rl.json` — composite_weighted **85.83** (single_seed, seed 2024, obs_dim 75 / k=3, provisional=false). Per-density: 0.01:99 | 0.02:100 | 0.04:99 | 0.08:91 | 0.12:89 | **0.16:64**. This is the strongest paradigm anchor in R5.
B0 card (`experiment_cards/privileged_rl/batch_0/B0.json`, status complete): asymmetric PPO V5 baseline. The card's structured `recipe` block is the thing batch-1 must mutate:
- `rl_config`: `entropy_cost=0.0112`, `learning_rate=0.0005`, `discounting=0.9951`, `gae_lambda=0.9542`, `batch_size=6400`, `unroll_length=25`, `num_timesteps=5e8`
- `restore_checkpoint_path`: `data/navigation/privileged_rl/75D/Go1NavigationForestEnvV5_20260409_014955/training/checkpoints/000125798400`
- `hparam_path`: `data/navigation/privileged_rl/75D/hparam_tuning/Go1NavigationForestEnvV5_optuna_20260409_052504/best_params.json`
- `output_checkpoint`: `data/navigation/privileged_rl/75D/Go1NavigationForestEnvV5_20260409_072959/training/checkpoints/000506880000`
The anchor came from optuna best_params + restore-continuation, **not** the literal `training_config.py` defaults — so a batch-1 single-axis A/B must mutate this REAL recipe (one mechanism) to stay attributable (per the anchor-provenance memory; cr FAILed pure_rl-B1 for not doing this).

## 4. Cross-stream R5 cards relevant to this stream
None. Only batch_0 anchor cards exist across all 5 paradigm streams (all `7_gap_and_future` are null at batch_0). No part-7 references to privileged_rl exist yet.

## 5. Reopen candidates in this stream
None (no prior batch_1+ cards; B0 is `reopen_candidate: false`).

## 6. What is UNKNOWN
- **Does the LIDAR-only actor's δ=0.16 failure stem from a critic value-estimation gap, or from an irreducible actor perception/control gap?** The asymmetric-AC literature says enriching the critic helps only if the actor's blind spot is partially observable from richer privileged signals. The open design question: which *single* privileged feature added to `privileged_state` is most informative at tight gaps (nearest-k obstacle clearance distances? local obstacle-density count within a radius? signed gap-to-nearest-obstacle?), and does enriching the critic alone move δ=0.16 without touching the actor?
- **Alternatively**, does a graded clearance-aware reward penalty (biting only at tight gaps) move δ=0.16 more reliably than critic enrichment — and can it avoid distorting the near-saturated δ≤0.12 cells?
- **Single-axis attribution**: which ONE mechanism (critic privileged-feature set OR clearance-penalty term OR k) does kkanbu choose as the batch-1 headline change, mutated against the REAL B0 recipe?
- **Falsification bar**: by how much must δ=0.16 (or the weighted composite vs 85.83) move for the hypothesis to be considered confirmed vs falsified?
