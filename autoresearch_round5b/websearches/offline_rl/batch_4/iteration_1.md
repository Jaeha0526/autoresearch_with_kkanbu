# Iteration 1 — Stream `offline_rl`, Batch 4

## Search rationale
B3 localized the failure to the UNBOUNDED q_out/v_out linear head (head weight-norm
grows 1:1 with q_mean, no fixed point) producing constant-Q collapse → advantage≈0 →
BC. B4 ladder: (1) bound the output-head scale, (2) reward normalization co-lever,
(4-gate) preserve action-discrimination. I opened with one term per ladder rung:
spectral/weight norm on the critic head, reward scaling/normalization in IQL, and the
Q-collapse / advantage-degeneration failure mode itself.

## Search terms used
1. "spectral normalization Q-network critic prevent value divergence offline reinforcement learning"
2. "reward normalization scaling IQL implicit Q-learning value scale offline RL"
3. "Q-value collapse constant critic advantage degeneration offline RL action discrimination"

## Findings

### Term 1: "spectral normalization Q-network critic prevent value divergence offline RL"
- [Gogianu et al. 2021] "Spectral Normalisation for Deep RL: an Optimisation Perspective" (ICML) — SN bounds the network Lipschitz constant / range of learned functions; regularizing the CRITIC (not actor) is what stabilizes learning. Mechanism = smoother optimization. URL: https://www.semanticscholar.org/paper/Spectral-Normalisation-for-Deep-Reinforcement-an-Gogianu-Berariu/cf04c05f69022f71b60c7b7252af94f11cad5ef1 (page body failed to load; re-fetch arxiv in iter 2)
- [Yue et al. 2023] "Understanding, Predicting and Better Resolving Q-Value Divergence in Offline-RL" (NeurIPS, SEEM) — already cited in B3; confirms self-excitation root. URL: https://proceedings.neurips.cc/paper_files/paper/2023/file/bd6bb13e78da078d8adcabbe6d9ca737-Paper-Conference.pdf
- [POP-QL 2023] "Projected Off-Policy Q-Learning" — projection to stabilize offline RL. URL: https://arxiv.org/pdf/2311.14885
- Note: "adding LayerNorm to the critic makes value iteration non-expansive → stable convergence" (recurs across results) — consistent with B3's OFN adoption but LN alone does not bound param-norm growth (Lyle 2024, from B3).

### Term 2: "reward normalization scaling IQL value scale offline RL"
- [PARS, 2025] "Penalizing Infeasible Actions and Reward Scaling in RL with Offline Data" — HEADLINE CO-LEVER. Multiplicative reward scale c_reward multiplies the WHOLE TD target r + γE[Q]. Key results (fetched): reward scaling ALONE is poor; must be COMBINED with LayerNorm (RS-LN). c_reward up to 100 improves AntMaze. NTK analysis: higher c_reward decreases gradient similarity between in-data and OOD actions, weakening leakage of positive updates to OOD Q. §6.5: RS-LN extends to IQL and is "noticeably effective," though less than the TD3+BC variant because IQL is already in-sample. URL: https://arxiv.org/html/2507.08761v1
- [IQL, Kostrikov 2021] official — supports reward_shift / reward_scale params; D4RL normalizes returns by (max-min) trajectory return. URL: https://arxiv.org/pdf/2110.06169

### Term 3: "Q-value collapse constant critic advantage degeneration offline RL"
- [Ball/?, 2024] "Efficient Offline RL: The Critic is Critical" — critic quality gates downstream policy; relevant to the advantage-discrimination gate. URL: https://arxiv.org/html/2406.13376v1
- [APTQ / Adaptive pessimism via target Q] — guarantees Q expectation converges to a target, "away from collapsing." URL: https://www.sciencedirect.com/science/article/pii/S0893608024005124
- IQL recap: AWR favors actions whose Q exceeds V; if Q≡V (our collapse) all weights uniform → BC (matches B3 mechanism exactly).

## Interpretation (1-3 sentences)
Reward scaling (PARS) is now the strongest evidence-backed CO-LEVER — but the field result
is that scaling only helps when PAIRED with a normalization layer, and matters LESS for
IQL than for TD3+BC because IQL is in-sample (tempers how much B4 should expect from it
alone). Spectral/Lipschitz control of the critic is endorsed but I still need the "which
layer" placement evidence (Gogianu) to know whether bounding the OUTPUT head specifically
is the right surgical target. Constant-Q collapse → uniform-AWR → BC is a recognized
degeneration, supporting the required advantage-discrimination gate.
