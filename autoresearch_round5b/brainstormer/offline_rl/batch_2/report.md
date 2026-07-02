# Brainstormer Report — Stream `offline_rl`, Batch 2

**Stream**: offline_rl
**Batch**: 2
**Total iterations**: 1
**Slot filled**: yes
**Reopen candidates resolved**: n/a (none in stream)

## Slot
- **Category**: offline_rl / IQL anti-freeze via action history (k=1) on a stabilized `(512,256,128)` core
- **Motivation**: B1 was FALSIFIED and isolated two stacked mechanisms: (1) the wide-core IQL actor's val-loss DIVERGED on all 3 seeds, and (2) an intrinsic expert-data OOD **freeze** that persists even on the best-converged seed (27% frozen @0.12, 44% @0.16, mostly open space, yaw sign-flip 13-15% vs success ~2%). That freeze is the textbook §13.6 *memoryless yaw-flip* — and B1 ran **k=0 (memoryless)**, never giving the policy the temporal signal §13.6 names as the principled fix. Value-optimism (expectile) is ruled out. The single highest-value untested lever for this stream is **action history k=1**, run on a now-stabilized wide core so the result is readable and replicable.
- **Concrete config** (mutate the B0 `recipe`, `experiment_cards/offline_rl/batch_0/B0.json`):
  - Algorithm **IQL** (trainer wired). Core `actor_hidden_sizes=[512,256,128]` (mandated port held from B1; `use_attention=True` aux; critic/value `[256,256,256]`).
  - **HEADLINE — action history k=1**: `action_history_len=1` (`action_history_dim` 0->3). Dataset = **`astar_traj_frac_f21.hdf5` sliced to 69D** via the documented non-contiguous slice `concat(obs[:, :66], obs[:, 72:75])` (reuse `tools/slice_obs_to_hist1.py` logic on the f21 file — do NOT use its default `v5_clean`->`h1_clean` pair, which would swap dataset quality and add a second confound). Net input auto-adapts; core unchanged.
  - **Stabilization package (necessary enabler, NOT a competing hypothesis — Beeson 2024)**: `actor_dropout=0.1`, keep `use_layer_norm=True`, `actor_weight_decay=1e-4`, lower actor LR 3e-4->1e-4 (cosine, 1000 warmup, min_lr_ratio 0.01).
  - **tau reverted to anchor value `expectile=0.7`** (closes B1's width×tau confound; net unchanged vs B0).
  - Held fixed (= B0): temperature 3.0, batch 256, discount 0.99, num_steps 600000 (early-stop), steps_per_update 100, target_update_rate 0.005, awr_clip 0-5 / max_weight 20, reward `path_following` (proximity_scale 5.0, waypoint_index 0, velocity_dt 0.5), lidar_hidden_size 64, num_attention_heads 4, critic_weight_decay 1e-4, train delta=0.04.
  - Eval: `main.py evaluate`, `Go1NavigationForestEnvV5/offline_rl/evaluation_config.py` (iql_mode), six-density sweep + fixed weights, **eval `action_history_k=1` to match training**. 1+2 seed staging. Diagnostics (CPU, promoted tools): `actor_val_divergence_checkpoint_probe.py` (confirm convergence = validates the enabler) + `freeze_oscillation_failure_probe.py` (confirm yaw-flip / frozen-open DROP at the OOD tail = mechanism signal independent of composite).
- **Expected outcome**: 3-seed composite **> anchor CI upper 65.94**, target ~67-70 (Delta ~ +4..+7 vs 62.98), gain concentrated in the up-weighted OOD tail (0.08/0.12/0.16) via reduced freeze/oscillation; in-distribution 0.01-0.04 hold at/above anchor. The stabilized actor converges across seeds (no all-seed divergence), so the lift replicates (unlike B1's seed_1-only spike).
- **Expected falsification**: Hypothesis "action history k=1 on a stabilized `(512,256,128)` IQL actor breaks the offline_rl OOD-freeze ceiling" is FALSIFIED if the 3-seed mean composite does not exceed the anchor CI upper (65.94) — i.e. composite <= ~65.9, no movement beyond seed/GPU noise above 62.98. **Disentangling null**: because B1 already established a CONVERGED k=0 actor still freezes ~=anchor, a null here *with actor convergence confirmed by the val-divergence probe* attributes the ceiling to the expert-data COVERAGE gap (not memorylessness) and routes the next batch to slice-only data augmentation (GuDA/S4RL off-expert/recovery states); if instead the actor still diverges, the null is uninformative on k=1 and stabilization must be strengthened first.
- **Immutables self-check**: pass — all 8 §5 immutables respected with positive evidence (see `iteration_1.md` §4.5). Headline points: (1) action history = agent's own past action, not a new perception modality (LIDAR-only intact); (4) only obs `action_history_k` changes to match the policy — six-density sweep + composite weights unchanged, no test-time correction/OPEX/TTT; (5) reuse existing f21 dataset, slice-only, no re-collection/scale-up; (6) core stays exactly [512,256,128] — dropout/weight-decay are training regularizers, the 66->69D input adapter is an auxiliary module; (8) static dataset, fixed delta=0.04, no curriculum (regularizers/LR/k are optimization-/formulation-side).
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
| 1 | offline_rl / IQL anti-freeze (action history k=1) on stabilized (512,256,128) core | Turn on action history k=1 (sliced from the SAME f21 dataset) as the headline anti-freeze lever vs the §13.6 memoryless yaw-flip freeze; stabilize the wide IQL actor (dropout 0.1 + wd 1e-4 + lower LR) as a necessary enabler and revert tau=0.7 to close B1's confound; target composite >65.94 via the up-weighted OOD tail | filled |
