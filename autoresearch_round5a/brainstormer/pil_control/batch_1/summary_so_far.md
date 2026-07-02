# Summary So Far — Brainstormer, Stream `pil_control`, Batch 1

## 1. This stream-batch's websearch findings
Source: `autoresearch_round5a/websearches/pil_control/batch_1/report.md` (kkanbu session `327ac9dc…`, 2 iters, learn=False).
- **PRIMARY steer (kkanbu's preferred slot):** a *no-new-data, training-time covariate-shift regularizer* on the standard V5 BC recipe — **DART-style observation/input-noise augmentation** on fixed `v5_clean.hdf5` ([Laskey 2017], http://proceedings.mlr.press/v78/laskey17a/laskey17a.pdf) and/or a **Stable-BC stability regularizer** ([2024], https://arxiv.org/html/2408.06246v1). Targets the compounding-error mechanism behind the δ=0.12/0.16 OOD drop.
- **PAIRED obs-side ablation (2nd strongest):** action-history **k=0 vs k=1**, motivated by copycat/causal-confusion literature ([de Haan 2019] https://arxiv.org/abs/1905.11979; [Wen 2020] https://arxiv.org/abs/2010.14876) + the R5 action-history copycat note. Cheap, mechanism-revealing; keep k constant elsewhere so obs-dim change isn't a silent confound.
- **HOLD the LIDAR encoder FIXED this batch:** kkanbu de-prioritizes a density-aware set encoder (PointNet++/attention) — it would let "the encoder handled density" explain any OOD lift, contaminating the single-density control.
- **Mechanistic-explainability bar:** kkanbu wants any winning intervention paired with a covariate-shift/copycat mechanism story ("a score I can't explain mechanistically isn't a real result to me").

## 2. Project conventions for this stream (program.md §12.4 — verbatim)
- "Action space: 3D velocity directly (Behavior Cloning on `(75D_obs, 3D_vel)` pairs)"
- "Network: `StudentPolicyNetwork` (75D → core MLP → 3D output) in `src/navigation/networks/student_policy_network.py`."
- "Default config: `src/navigation/configs/pil_forest_config.py`"; "Demo dataset: `data/imitation/forest/v5_clean.hdf5`"
- "Default training hyperparameters: 600k steps, batch 1024, learning rate 1e-3, cosine schedule, 1000 warmup steps"
- "Action-history length: `action_history_len` (k ∈ {0,1,2,3}) tunable per §5 — default **k=1**… Datasets for any k ≤ 3 are **sliced from the canonical k=3 / 75D bundle (no re-collection)**; `StudentPolicyNetwork`'s input layer auto-adapts. … the batch-0 anchor may differ in obs dim from later experiments."

## 3. Within-stream prior cards (R5)
- **pil_control-B0** (`experiment_cards/pil_control/batch_0/B0.json`): category `pil_control / BC velocity (V3 obs)`, status `complete`. Recipe: BC velocity, `pil_mode=True`, core MLP [512,256,128] + LIDAR attention, `Go1NavigationForestEnvV5`, **action_history_len=0 → 66D obs** (== V5 obs[:, :66]; "V3" is a slice, NOT a different env), lr 1e-3 cosine, batch 1024, seed 42, early-stopped ~143k (best 133k), dataset `v3_clean.hdf5` (== `v5_clean.hdf5[:, :66]`). Structured `recipe` block present (rl_config, network, dataset_path, output_checkpoint) — mutable per §4.5.
- **Anchor** (`state/anchors/pil_control.json`): composite_weighted **78.72**, WEIGHTED-only ([1,1,1,1.5,2,2.5]/9.0), **single_seed (seed 2024), non-provisional**, obs_dim 66 (k=0). Per-density: δ0.01:99 | 0.02:98 | 0.04:92 | 0.08:83 | **0.12:70** | **0.16:62**. (NB: the B0 card body's `5_actual_result` shows an older 87.0 from a 2026-06-25 reconciliation; the **anchor file is the more recent 2026-06-27 re-anchor consolidation at 78.72** and is the bar per the orchestrator directive.) ID cells near-saturated; failure concentrates in the OOD high-density tail (heaviest weights 2.0/2.5).

## 4. Cross-stream R5 cards relevant to this stream
None. Only batch-0 cards exist across all streams (pure_rl, privileged_rl, offline_rl, pil_trajectory each have a B0); none has a populated part 7 (`7_gap_and_future`) that references pil_control. No cross-stream signal to surface this batch.

## 5. Reopen candidates in this stream
None. Batch 1 is the first non-seed batch; pil_control has only a human-seeded batch 0, which carries no `reopen_candidate: true` skipped cards.

## 6. What is UNKNOWN (the open questions kkanbu's proposal should address)
- **Can a no-new-data, training-time covariate-shift regularizer lift the OOD tail (δ=0.12 from 70, δ=0.16 from 62) without sacrificing the near-saturated ID cells**, and beat composite 78.72 on a 3-seed basis? Which specific objective — DART-style input-noise augmentation, a Stable-BC stability penalty, or both — and at what magnitude/coefficient?
- **What is the single mutation axis off the B0 recipe?** B0 is k=0 (66D). The §4.5 rule says batch-1 modifies B0 single-axis. The websearch's PAIRED k=0-vs-k=1 ablation and the PRIMARY regularizer are two different axes — kkanbu must pick exactly ONE proposal for this slot, and state what is held fixed (the websearch advises holding k constant so obs-dim isn't a confound; B0 is k=0).
- **What is the precise mechanism story** that ties the intervention to the compounding-error / covariate-shift failure at high density, so the result is "real" by kkanbu's explainability bar?
- **Magnitude of expected OOD lift** vs the 78.72 anchor and the falsification threshold (which δ-cell, by how much).
