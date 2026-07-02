# Summary So Far — Brainstormer, Stream `pure_rl`, Batch 1

## 1. This stream-batch's websearch findings
Source: `autoresearch_round5b/websearches/pure_rl/batch_1/report.md`.
- **All headroom is OOD.** Anchor per-density: 0.01:100 | 0.02:100 | 0.04:96 | 0.08:87 | 0.12:69 | 0.16:73. In-distribution (δ≤0.04) is near-saturated; the deepest hole is δ=0.12 (69%), and the composite up-weights OOD densities (weights 1.5/2.0/2.5 at 0.08/0.12/0.16). Any genuine win must lift δ≥0.08 without losing the saturated low densities.
- **Highest-confidence, immutables-safe lever (websearch lever #2): observation/LIDAR-noise injection during PPO training** (Gaussian and/or beam-dropout on the 64-beam scan). Fixed-distribution, *not* curriculum; literature reports large OOD-retention gains (e.g. +14.4 pp for an RND-PPO+noise variant). Low implementation risk. Cited: Progressive Generalization Augmentation (https://arxiv.org/abs/2605.17428), Noise-Aware Generalization (https://arxiv.org/abs/2504.02996).
- **Secondary levers:** risk-aware reward shaping (Safety-Potential / obstacle-proximity term); LIDAR encoder swap (attention 90.7 vs conv 78.1, but "powerful-encoder pitfall" makes it double-edged and higher-risk — would also stress the core-MLP immutability); a modestly higher *constant* entropy (anchor entropy is very low at 1.7e-4; avoid pure decay schedules). Action-history k is a minor knob, not the main lever.
- **Ranking for budget:** websearch explicitly ranks LIDAR-noise injection as the highest-confidence + lowest-risk lever, above reward shaping and well above encoder swaps.

## 2. Project conventions for this stream (program.md §12.1, verbatim anchors)
- "Default training config: `src/navigation/configs/Go1NavigationForestEnvV5/pure_rl/training_config.py`"
- Reward weighting (from `pure_rl/training_config.py`): "`collision = -10`"; "`fall = -50`, `goal_reached = 250`, `goal_progress = 50`, `goal_distance = -0.01`, `boundary = -0.5`"; "`velocity_smoothness = -1`: tunable knob (streams 1-2 and 10-11)"
- "Critic: symmetric (sees same obs as actor — no privileged info)"
- "Action-history length: available knob `action_history_len ∈ {0,1,2,3}` ... R5 default **k=1** (§5); may revert to k=3 if PPO jerkiness returns (§13.6). ... the batch-0 anchor may differ in obs dim from later experiments."
- §5 (observation space CAN change): "Observation space — add/remove features; change encodings; ... Also: change normalization." §5 (curriculum immutable): "Optimization-side schedules (LR, warmup, batch size, exploration noise / entropy coefficient) are permitted — these are not curriculum."

## 3. Within-stream prior cards (R5)
- **pure_rl-B0** (`experiment_cards/pure_rl/batch_0/B0.json`) — category: pure_rl / PPO V5 baseline; status: complete. Verdict: human-seeded single-seed anchor. Composite **83.0 weighted** (the card's "87.5" is the unweighted 6-density mean; weighted with [1,1,1,1.5,2,2.5]/9 = 83.0, matching `state/anchors/pure_rl.json`). `recipe` block present and non-empty: `rl_config` = {entropy_cost 1.72e-4, lr 8.46e-4, discounting 0.9908, gae_lambda 0.9359, batch_size 10240, unroll_length 20, num_timesteps 5e8}; `restore_checkpoint_path` = `.../Go1NavigationForestEnvV5_20260409_014959/training/checkpoints/000402739200`; `hparam_path` = `.../optuna_20260409_052516/best_params.json`; `output_checkpoint` = `.../20260409_075218/.../000298188800`. Core MLP (512,256,128), symmetric critic, V5 75D (action_history_len=3, k=3). Anchor `state/anchors/pure_rl.json`: composite 83.0, single_seed=true, provisional=**false** (numerically usable), obs_dim=75.
- This is the recipe my batch-1 proposal must mutate (§4.5).

## 4. Cross-stream R5 cards relevant to this stream
None. Only batch-0 anchor cards exist for the other paradigm streams; their part-7 is null except `offline_rl-B0`, whose part-7 concerns offline_rl's own core-MLP port (not pure_rl). No part-7 references pure_rl.

## 5. Reopen candidates in this stream
None — batch 1 is the first experimental batch; only the human-seeded B0 exists.

## 6. What is UNKNOWN (the questions the proposal should address)
- **Is pure_rl's OOD collapse (96%@0.04 → 69%@0.12) a perceptual-robustness failure or a policy-capacity failure?** Training is locked to δ=0.04 and curriculum is forbidden, so the only way to manufacture "denser-looking" inputs at train time is to perturb the *observation*, not the env. Denser forests produce LIDAR scans that are noisier, more cluttered, and have more short-range returns. If training-time LIDAR perturbation (fixed level) recovers OOD success, the bottleneck was perceptual brittleness; if it does not, the bottleneck is decision/capacity and the next batch should pivot to reward shaping / encoder structure.
- **How much OOD lift is available without sacrificing the saturated low densities?** The composite is dominated by δ≥0.08 (weights 1.5+2.0+2.5 = 6.0 of 9.0). The unknown is whether a single fixed noise level can move δ=0.12 (the 69% hole) by ≥5-10 pp while holding δ≤0.04 at ~96-100%.
- **Does the anchor's very low entropy (1.7e-4) leave the policy under-explored / over-committed at OOD densities?** (Secondary; deferred — websearch ranks noise injection above the entropy knob.)
