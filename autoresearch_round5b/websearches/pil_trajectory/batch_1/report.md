# Websearch Report — Stream `pil_trajectory`, Batch 1
(Persisted by orchestrator from websearcher inline return; native Write blocked.)

**Iterations**: 2 | **WebSearch calls**: 6 | **Cap hit**: no

## Anchor framing
Anchor `state/anchors/pil_trajectory.json`: composite_weighted **63.39**, single_seed (2024), obs_dim=66.
Per-density: 0.01:98 | 0.02:94 | 0.04:77 | 0.08:62 | 0.12:48 | 0.16:45. Monotone drop but NOT catastrophic (45% at hardest) — tempers §12.5's "trajectory ~0% at high density" (that was V3-era). Trajectory BC is viable here; real lever is OOD-density generalization.
Anchor recipe (B0): BC trajectory, policy_type="trajectory", horizon 10, trajectory_scale=5.0 (pinned), core MLP [512,256,128]+LIDAR attention, action_history_len=0 (66D), lr 1e-3 CONSTANT, batch 1024, early-stopped ~118.5k. B0 recommends k=0 to avoid obs-dim confound.
Tunable within §5: horizon (needs trajectory-dataset re-derivation; scale must cover reach), pure-pursuit lookahead_index, k, lr/schedule/warmup/batch, MAF; aux modules around core. Immutable: core sizes, V5 env, eval pipeline, LIDAR-only, trajectory_scale=5.0.

## For the brainstormer
1. Reframe premise: model is NOT ~0% at high density (45%@0.16); composite 63.39 single-seed. Goal is OOD-density generalization. Plan ≥3 seeds; keep k=0 (per B0).
2. Mechanism hypothesis: residual high-density collisions consistent with MSE **mode-averaging** under left/right perceptual symmetry — averaged waypoints feed pure pursuit a near-straight path into obstacles. Highest-leverage move: replace/augment unimodal-MSE waypoint head with a **distributional head** (CVAE à la ACT, BeT tokens, or diffusion) around the immutable core. Biggest commitment (new loss/arch) but legitimate for a paradigm stream.
3. Cheap first-pass tuning: sweep pure-pursuit **lookahead_index** (smaller in clutter — possibly cheapest composite mover); sweep **horizon** (re-derive trajectory dataset; shorter may improve OOD reactivity). trajectory_scale stays 5.0.
4. Covariate-shift attack (in-paradigm): DAgger with privileged full-map expert relabeling student-visited states, or DART noise-injected demos — target the 98→45 falloff. DAgger more aligned (costlier); DART one-shot.
5. Tradeoff: longer horizon reduces compounding error but degrades OOD on up-weighted dense densities — don't assume "longer=better."

## Citations
- Waypoint-Based IL / AWE — https://arxiv.org/abs/2307.14326
- Dynamic Lookahead PP via RL — https://arxiv.org/abs/2603.28625
- Learning to Tune Pure Pursuit — https://arxiv.org/abs/2602.18386
- IL as f-Divergence Minimization — https://arxiv.org/pdf/1905.12888
- Limitations of BC for Autonomous Driving — https://www.researchgate.net/publication/332553923
- ACT / action chunking — https://arxiv.org/pdf/2304.13705
- Adaptive Prediction Ensemble (OOD forecasting) — https://arxiv.org/pdf/2407.09475
- DART — http://proceedings.mlr.press/v78/laskey17a/laskey17a.pdf
- DAgger Diffusion Navigation — https://arxiv.org/html/2508.09444v1
