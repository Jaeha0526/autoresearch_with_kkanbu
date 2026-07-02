# Brainstormer Report — Stream `privileged_rl`, Batch 1

**Stream**: privileged_rl
**Batch**: 1
**Total iterations**: 1
**Slot filled**: yes
**Reopen candidates resolved**: n/a

## Slot
- **Category**: enriched-privileged-critic (asymmetric actor-critic, critic-input enrichment)
- **Motivation**: B0's composite (anchor 85.83) is dominated by the δ=0.16 cliff (64%, weight 2.5). The B0 critic's only privilege over the actor is the A* `normalized_waypoints` (verified `go1_navigation_forest_env_v5.py:214`); it never sees the true obstacle field, so its value/advantage estimates inherit the actor's severe high-density LIDAR aliasing. The "Informed Asymmetric Actor-Critic" theorem (arxiv 2509.26000) lets us condition the critic on unaliased ground-truth local-clearance geometry with zero gradient bias and zero change to the deployed LIDAR-only actor — a targeted attack on the bin that dominates the metric.
- **Concrete config**: Modify `src/navigation/envs/go1_navigation_forest_env_v5.py` `_get_obs` (privileged_rl branch) to append a +16D critic-only descriptor to `privileged_state`: nearest-K (K=5) obstacles as body-frame `(dx, dy)` + signed surface clearance `(dist - circle_radius - robot_radius)`, sorted by distance (15D), plus a scalar global min-clearance (1D), computed from the already-available `info['obstacle_positions']`. The actor `state` key is unchanged (75D = 2 base + 64 LIDAR + 9 action-hist, LIDAR-only). Train via `Go1NavigationForestEnvV5/privileged_rl/training_config.py` with rl_config **identical to B0** {entropy_cost=0.0112, learning_rate=5e-4, discounting=0.9951, gae_lambda=0.9542, batch_size=6400, unroll_length=25, num_timesteps=5e8}, action_history_len=3 (matches B0), δ=0.04 fixed (no curriculum). `restore_checkpoint_path=None` (forced: the enriched critic input width is incompatible with B0's warm-start checkpoint; 500M from-scratch ≈ B0's ~506M-step final run). 1+2 seed protocol; eval via `privileged_rl/evaluation_config.py` six-density sweep with determinism flags. Two mutations vs B0: (1) intended critic enrichment; (2) restore=None, forced by (1). All else held identical for attributability.
- **Expected outcome**: composite > anchor 85.83, target +3 to +6pp, driven almost entirely by δ=0.12 (89→≥93) and δ=0.16 (64→≥75); δ≤0.08 near-saturated, expected flat. Movement attributable to sharper high-density advantage estimates from the unaliased critic signal.
- **Expected falsification**: Hypothesis H (enriching the privileged critic with ground-truth nearest-obstacle clearance geometry improves high-density value estimation and thus policy success) is FALSIFIED if the 6-density composite does not exceed the privileged_rl anchor (85.83) by ≥2pp — i.e. if δ=0.12/0.16 success do not rise beyond eval noise (±1.4pp).
- **Immutables self-check**: pass — all 8 §5 immutables respected. Crux (item 1, perception): the +16D descriptor lives ONLY on `privileged_state` (critic input, used in training, discarded at eval); the deployed/evaluated actor reads its unchanged 75D LIDAR-only `state`. Item 6 (core MLP): critic hidden sizes stay (512,256,128); only its input width grows by 16, which §5 explicitly permits for modules around the core. Item 8 (no curriculum): training stays at fixed δ=0.04 with no schedule added beyond B0. Full per-item positive evidence in iteration_1.md.
- **Anchor reference**: null (paradigm stream — judged against its own anchor `state/anchors/privileged_rl.json`, composite 85.83)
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
| 1 | enriched-privileged-critic | Append +16D ground-truth nearest-K obstacle clearance to the critic-only `privileged_state` (actor stays LIDAR-only); rl_config = B0, restore=None; attack the δ=0.12/0.16 cliff | filled |
