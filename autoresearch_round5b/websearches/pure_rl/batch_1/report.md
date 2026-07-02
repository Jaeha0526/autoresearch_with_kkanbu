# Websearch Report — Stream `pure_rl`, Batch 1
(Persisted by orchestrator from websearcher inline return; native Write blocked by bg-isolation guard.)

**Iterations**: 3 | **WebSearch calls**: 9 | **Cap hit**: no

## Anchor framing
Anchor `state/anchors/pure_rl.json`: composite_weighted **83.0**, single_seed (2024), obs_dim=75 (k=3).
Per-density success: 0.01:100 | 0.02:100 | 0.04:96 | 0.08:87 | 0.12:69 | 0.16:73.
Dominant failure: near-saturated in-distribution (96-100% at δ≤0.04), ~27pp OOD collapse (96%@0.04 → 69%@0.12). Composite up-weights OOD (2.0/2.5 at 0.12/0.16) → all headroom is OOD density-generalization. Training δ=0.04 fixed, curriculum disallowed → OOD survival must come from policy/optimization.
B0 recipe to modify: brax PPO, V5 75D (k=3), core MLP (512,256,128); entropy_cost=1.72e-4, lr=8.46e-4, discounting=0.9908, gae_lambda=0.9359, batch=10240, unroll=20, symmetric critic. Rewards: collision=-10, fall=-50, goal_reached=250, goal_progress=50, goal_distance=-0.01, boundary=-0.5, velocity_smoothness=-1.

## For the brainstormer (actionable signal)
1. All headroom is OOD (δ≥0.08), deepest hole at δ=0.12 (69%). A win must move up-weighted dense densities without losing the saturated 0.01-0.04.
2. Highest-confidence, immutables-safe lever: **observation/LIDAR-noise injection during PPO training** (Gaussian/dropout on the 64-beam scan). Fixed-distribution, not curriculum; literature shows large OOD-retention gains (+14.4pp for PPO). Low implementation risk.
3. **Reward shaping (RL-only)** toward risk-aware collision avoidance — dense short-horizon obstacle-proximity/Safety-Potential term, or up-weight collision relative to strong goal-pull. Pairs with velocity_smoothness.
4. LIDAR encoder around the fixed core is **double-edged**: attention beats 1D-conv in dynamic scenes (90.7 vs 78.1), polar/exponential "rings" help close-range — but the "powerful-autoencoder pitfall" warns richer encoders don't reliably help RL nav. Keep thin aux module; higher risk than 2-3.
5. Entropy: anchor entropy very low (1.7e-4); a modestly higher **constant** entropy (or warmup-then-hold) is safer; avoid pure decay schedules (reported to underperform constant).
6. Action-history k is a minor knob, not the main lever — k=1 likely fine; spend budget on levers 2-4.

## Citations
- Reward design generalizable DRL racing — https://www.nature.com/articles/s41598-025-27702-6
- Enhanced PPO safe navigation — https://arxiv.org/html/2405.16266v1
- OOD mapless exploration DRL — https://arxiv.org/pdf/2402.05066
- Pitfall of more powerful autoencoders in LIDAR nav — https://arxiv.org/abs/2102.02127
- Benchmarking DRL denied-sensor (TD3 87.2 vs PPO 83.0) — https://arxiv.org/pdf/2410.14616
- Subgoal-driven attention DRL (attn 90.7 vs conv 78.1) — https://arxiv.org/pdf/2303.01443
- Predictive risk-aware RL via Safety Potential — https://www.mdpi.com/2079-9292/14/22/4446
- Noise-Aware Generalization — https://arxiv.org/abs/2504.02996
- Progressive Generalization Augmentation (RND-PPO+noise, +14.4pp) — https://arxiv.org/abs/2605.17428
- Finding the FrameStack — https://openreview.net/forum?id=W7O95Q1qzT
- PPO Dash generalization — https://arxiv.org/pdf/1907.06704
