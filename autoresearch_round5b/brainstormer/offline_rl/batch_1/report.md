# Brainstormer Report — Stream `offline_rl`, Batch 1

**Stream**: offline_rl
**Batch**: 1
**Total iterations**: 1
**Slot filled**: yes
**Reopen candidates resolved**: n/a

## Slot
- **Category**: offline_rl / IQL core-MLP port + value-optimism (expectile)
- **Motivation**: Discharge the non-negotiable §5/§12.3 core-MLP port (B0 anchor's actor was `[256,256]+attention`, NOT the immutable `(512,256,128)` core) and pair it with the single best-supported OOD lever from the websearch (IQL expectile 0.7→0.8) to lift the high-density tail (0.08:67 / 0.12:45 / 0.16:35) that caps the 62.98 anchor. IQL is kept over CQL because pessimism suppresses the OOD value generalization the tail needs (GOAT/DR3).
- **Concrete config**: Mutate the B0 `recipe` (`experiment_cards/offline_rl/batch_0/B0.json`) with exactly two changes, all else held identical:
  1. `actor_hidden_sizes: [256,256] → [512,256,128]` (mandated core port; `use_attention=True` retained so `LIDARAttentionGaussianActor`'s attention is the aux LIDAR feature extractor feeding the wide fusion core).
  2. `expectile: 0.7 → 0.8` (value-optimism lever).
  Held fixed: algorithm IQL; dataset `data/imitation/astar_traj_frac_f21.hdf5` (mixed-quality, 21% failures, existing — slice-only); reward `path_following` (proximity_scale 5.0, waypoint_index 0, velocity_dt 0.5); obs 66D / action_history_dim=0; temperature 3.0; lr 3e-4 cosine + 1000 warmup + min_lr_ratio 0.01; batch 256; discount 0.99; num_steps 600000 (early-stop ~150k); steps_per_update 100; target_update_rate 0.005; awr_clip 0–5 / max_weight 20; use_layer_norm=True; lidar_hidden_size 64; num_attention_heads 4; critic_weight_decay 1e-4; critic_hidden_sizes [256,256,256]; value_hidden_sizes [256,256,256]. Trainer wired (IQL — no plumbing needed). 1+2 seed staging; eval via `main.py evaluate` with `Go1NavigationForestEnvV5/offline_rl/evaluation_config.py` (iql_mode), six-density sweep.
- **Expected outcome**: composite rises above the anchor CI upper (65.94), target ≈ 66–70 (Δ ≈ +3 to +7 vs the 62.98 anchor), gain concentrated in the up-weighted OOD densities 0.08/0.12/0.16; in-distribution 0.01–0.04 hold at/above anchor. Mechanism: wider actor core fits the AWR-weighted action distribution more precisely; τ=0.8 yields a more optimistic improvement signal on under-covered OOD states.
- **Expected falsification**: Hypothesis "porting IQL onto the `(512,256,128)` core + expectile 0.8 improves OOD generalization for `offline_rl`" is FALSIFIED if the 3-seed composite does not exceed the anchor CI upper (65.94) — i.e. composite stays ≤ ~65.9, no movement beyond seed/GPU noise above 62.98.
- **Immutables self-check**: pass — all 8 §5 immutables respected (positive evidence in `iteration_1.md`): (1) LIDAR-only 66D obs; (2) loco frozen, no gradients in; (3) δ=0.04 V5 env unchanged; (4) six-density eval + fixed weights; (5) reuse existing ~10k f21 dataset, slice-only; (6) actor fusion core set to exactly `[512,256,128]`, attention/critic/value as aux — this is the fix; (7) env V5; (8) static-dataset offline RL, no curriculum (lr cosine is optimization-side, permitted).
- **Anchor reference**: null (paradigm stream — scored against `state/anchors/offline_rl.json`, composite 62.98 [60.44, 65.94]).
- **Source iteration**: [iteration_1.md](iteration_1.md)

## Reopen candidates (this stream, prior batches)
| Candidate | Verdict (retry / drop) | Eased conditions if retry | Source iteration |
|---|---|---|---|
| none | n/a | n/a | n/a |

## Skipped slot (if applicable)
n/a — slot filled.

## Summary table
| Slot | Category | Proposal one-liner | Status (filled/skipped) |
|---|---|---|---|
| 1 | offline_rl / IQL core-MLP port + expectile | Port B0 IQL actor onto immutable (512,256,128) core (attention aux) + raise expectile 0.7→0.8 on the f21 mixed-quality dataset to lift the OOD-density tail vs the 62.98 anchor | filled |
