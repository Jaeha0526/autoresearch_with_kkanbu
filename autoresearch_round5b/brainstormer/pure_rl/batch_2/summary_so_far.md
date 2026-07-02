# Summary So Far — Brainstormer, Stream `pure_rl`, Batch 2

## 1. This stream-batch's websearch findings
Source: `autoresearch_round5b/websearches/pure_rl/batch_2/report.md` (+ `summary_so_far.md`).
- **Primary lever = reward shaping that ties caution to LOCAL LIDAR proximity** (a *fixed*, §5-legal reshaping, NOT curriculum). B1's pathology — accelerates into visible obstacles, 0% timeout, clearance-blind — is the textbook symptom of a velocity-INDEPENDENT flat collision penalty (B0/B1 used `collision=-10`, binary). Documented fix: a **velocity-dependent collision penalty** (cost proportional to impact speed) and/or a **clearance-margin / proximity-gated** reward active only when nearest beam < r_safe [1702.02302; mdpi 14/22/4446; nature s41598-025-27702-6].
- **Guard against the B1 trade in reverse (over-caution).** Shape the term so it is ~0 in open space (squared-distance / gated form) to protect the saturated delta<=0.04 cells (96-100%); win criterion = move delta>=0.08 WITHOUT >2 pp in-distribution loss [1702.02302 "prevents braking too early"].
- **Exploration: keep entropy CONSTANT, do not decay** — a decay schedule underperforms a constant coefficient on both in-dist and OOD [2509.22576; 2605.13131].
- **Closed routes** (do not propose): input-distribution / curriculum / domain-randomization over density (forbidden, literature-ineffective without curriculum); inference-time CBF / safety filters (eval immutable). Obs-feature route is lower-confidence (powerful-encoder pitfall). The lever must change the OBJECTIVE / behavior conditioning, not the training distribution or eval pipeline.

## 2. Project conventions for this stream (program.md 12.1 — verbatim)
- "Reward weighting (from `pure_rl/training_config.py`): `collision = -10` ... `fall = -50`, `goal_reached = 250`, `goal_progress = 50`, `goal_distance = -0.01`, `boundary = -0.5`"
- "`velocity_smoothness = -1`: tunable knob (streams 1-2 and 10-11)"
- "Training steps: ~15M"
- "Critic: symmetric (sees same obs as actor — no privileged info)"
- "Action-history length: available knob `action_history_len in {0,1,2,3}` ... R5 default k=1; may revert to k=3 if PPO jerkiness returns"
- 5 (What CAN be changed): "**Reward structure (RL only)** — shaping terms, collision weighting, curricula. `velocity_smoothness_scale` is an available knob."
- 5 (immutable): "**Training distribution is fixed throughout training (no curriculum learning).** ... reward weights ... must not vary across training steps within a single run. Optimization-side schedules (LR, warmup, batch size, exploration noise / entropy coefficient) are permitted — these are not curriculum."

## 3. Within-stream prior cards (R5)
- **pure_rl-B0** (`experiment_cards/pure_rl/batch_0/B0.json`) — the human-seeded anchor. brax PPO V5, 75D (k=3), MLP [512,256,128], symmetric critic, restore-continuation. `recipe.rl_config`: entropy_cost=1.72e-4, lr=8.46e-4, discounting=0.9908, gae_lambda=0.9359, batch_size=10240, unroll_length=20, num_timesteps=5e8; `restore_checkpoint_path=.../Go1NavigationForestEnvV5_20260409_014959/training/checkpoints/000402739200`. Anchor (`state/anchors/pure_rl.json`, non-provisional, single-seed): **composite_weighted = 83.0**; per-density 0.01:100 | 0.02:100 | 0.04:96 | 0.08:87 | 0.12:69 | 0.16:73. 6.0/9.0 of the composite weight sits at delta>=0.08 -> all real headroom is OOD.
- **pure_rl-B1** (`experiment_cards/pure_rl/batch_1/B1.json`) — **FALSIFIED**. Added fixed sigma=0.05 training-only LIDAR Gaussian obs-noise (one knob off B0). 3-seed composite **81.91 +/- 0.97**, CI [80.78, 82.72] < 83.0. Per-density vs anchor: delta=0.12 **+7.7**, delta=0.16 **-9.7**, delta=0.08 flat, delta<=0.04 held. Mechanism (parts 6-7): sigma=0.05 normalized ~= 0.500 m range jitter ~= the inter-density mean-range step (delta0.12->0.16 ~= 0.543 m), so the policy was trained to discount exactly the signal separating adjacent OOD bands -> one **density-blind, clearance-blind commit law** (constant ~0.88 m success margin, forward speed INCREASES into visible obstacles, never brakes, 0% timeout). A sign-stable TRADE, not a coverage gain. Band-limited augmentation REFUTED. `reopen_candidate: false`.

## 4. Cross-stream R5 cards relevant to this stream
Not read in detail this batch. The orchestrator directive notes the strong-OOD streams (d06 / d10 / privileged_rl) show the density-adaptive trait — speed/clearance scaling with local clutter — that pure_rl lacks; the target trait is taken from the B1 mechanism + that directive. None binding / none quoted.

## 5. Reopen candidates in this stream
None. B1 has `reopen_candidate: false`. B1's part-7 nominated a "sigma DOWN {0.01,0.02,0.03}" follow-up, but that stays inside the FALSIFIED perceptual-brittleness / range-precision axis (best case it only relocates the single commit threshold; it cannot ADD speed-clearance coupling) and the batch-2 directive explicitly redirects to the reward-objective axis. Considered and dropped (see iteration_1.md).

## 6. What is UNKNOWN
1. **Can DENSITY-ADAPTIVE behavior (speed/clearance scaling with local clutter) emerge from training at a SINGLE fixed density (delta=0.04) without curriculum?** B1 proved a fixed scalar obs-noise cannot — it only relocates a single commit threshold. Open question: can a fixed *reward-objective* change do it?
2. **Does the velocity-INDEPENDENCE of the collision/boundary penalties cause the commit-into-obstacle law?** B0/B1 penalties (`collision=-10` binary, `boundary=-0.5` speed-independent) cost the same whether the robot hits an obstacle fast or drifts in slowly. Does coupling caution to *speed x proximity* induce the braking B1 never learned?
3. **Can such a term lift delta=0.16 (not just delta=0.12), i.e. avoid the B1 reverse-trade**, while protecting the saturated delta<=0.04 cells (the >2 pp guard)?
4. **What magnitude / shape** of a speed-gated proximity penalty produces braking *late* (only when genuinely close) rather than global slowdown that erodes path efficiency and goal-reach time?
