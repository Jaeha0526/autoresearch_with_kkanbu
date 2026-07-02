# Websearch Report — Stream `offline_rl`, Batch 4

**Stream**: offline_rl
**Batch**: 4
**Total iterations**: 3
**Total WebSearch calls**: 7
**Total WebFetch calls**: 4 (2 usable; PopArt PDF + semanticscholar SN page failed to parse, recovered via search)
**Cap hit**: no (stopped at ENOUGH, iteration 3 of 5)

> Persisted by the orchestrator from the websearcher's inline return (background-agent
> Write to report.md was permission-blocked; summary_so_far.md + iteration_1-3.md are on disk).

## Search trace

### Turn 1
Terms: spectral normalization Q-network critic prevent value divergence offline RL; reward normalization scaling IQL value scale; Q-value collapse constant critic advantage degeneration.
- Regularizing the CRITIC (not actor) with spectral/Lipschitz control is field-endorsed; SEEM (NeurIPS'23) self-excitation root re-confirmed. [https://arxiv.org/pdf/2105.05246]
- PARS (2025): multiplicative reward scale on the whole TD target works ONLY when paired with a normalization layer (RS-LN); helps IQL less than TD3+BC (IQL is in-sample). [https://arxiv.org/html/2507.08761v1]
- Constant Q≡V → uniform AWR → BC is a recognized degeneration; critic quality gates the policy. [https://arxiv.org/html/2406.13376v1]

### Turn 2
Terms: Gogianu spectral-norm which layer penultimate; weight normalization output value head fixed scale; DR3 feature-rank collapse.
- SN on a SINGLE layer suffices and the PENULTIMATE carries the largest spectral norm — but that is exactly the body OFN already renormalizes, so OUR constraint must hit the LAST (output) head. [https://arxiv.org/pdf/2105.05246]
- Under OFN the value scale concentrates in the LAST layer; weight-normalizing it (project to unit sphere / norm √d) is the documented fix. SimbaV2 hyperspherical norm bounds ALL weights incl. head, but adds a SHIFT coordinate to preserve magnitude and avoid collapse. [https://arxiv.org/html/2502.15280v1]
- DR3 explicit penultimate-feature regularizer counters TD co-adaptation / effective-rank collapse (alt rung). [https://arxiv.org/pdf/2112.04716]

### Turn 3
Terms: PopArt adaptively rescaling targets preserving outputs last-layer; offline RL critic underestimation collapse to BC expert-only coverage advantage zero.
- PopArt normalizes TD targets to unit scale (ART) AND re-parameterizes the output affine head so raw predictions are unchanged (POP) → bounds value scale at the head WHILE preserving cross-state/action discrimination; cannot by itself cause constant collapse. [https://deepmind.google/blog/preserving-outputs-precisely-while-adaptively-rescaling-targets/]
- CRR (advantage-weighted BC) degenerates to BC exactly when the critic gives no discriminating advantage; OOD-tail failure tied to expert-only coverage (§12.3). [https://arxiv.org/pdf/2006.15134]

## Citations summary
- [Gogianu et al. 2021] Spectral Normalisation for Deep RL — https://arxiv.org/pdf/2105.05246 — iter 1,2
- [Yue et al. 2023] SEEM, Q-Value Divergence in Offline-RL (NeurIPS) — https://proceedings.neurips.cc/paper_files/paper/2023/file/bd6bb13e78da078d8adcabbe6d9ca737-Paper-Conference.pdf — iter 1
- [POP-QL 2023] Projected Off-Policy Q-Learning — https://arxiv.org/pdf/2311.14885 — iter 1
- [PARS 2025] Penalizing Infeasible Actions and Reward Scaling — https://arxiv.org/html/2507.08761v1 — iter 1
- [Kostrikov et al. 2021] IQL — https://arxiv.org/pdf/2110.06169 — iter 1
- [The Critic is Critical 2024] — https://arxiv.org/html/2406.13376v1 — iter 1
- [Bjorck et al. 2021] Deeper Deep RL with Spectral Normalization (NeurIPS) — https://proceedings.neurips.cc/paper/2021/file/4588e674d3f0faf985047d4c3f13ed0d-Paper.pdf — iter 2
- [SimbaV2 2025] Hyperspherical Normalization for Scalable Deep RL — https://arxiv.org/html/2502.15280v1 — iter 2
- [van Hasselt et al.] PopArt — https://arxiv.org/pdf/1809.04474 ; https://deepmind.google/blog/preserving-outputs-precisely-while-adaptively-rescaling-targets/ — iter 2,3
- [van Hasselt 2021] Return-based Scaling — https://arxiv.org/pdf/2105.05347 — iter 2
- [Scaling CrossQ with Weight Normalization] — https://www.themoonlight.io/en/review/scaling-crossq-with-weight-normalization — iter 2
- [Kumar et al. 2021] DR3 — https://arxiv.org/pdf/2112.04716 — iter 2
- [Gulcehre et al. 2022] Implicit Regularization in Deep Offline RL — https://arxiv.org/pdf/2207.02099 — iter 2
- [Wang et al. 2020] CRR — https://arxiv.org/pdf/2006.15134 — iter 3
- [2025] Adaptive Scaling of Policy Constraints for Offline RL — https://arxiv.org/pdf/2508.19900 — iter 3

## Dead ends
- PopArt PDF (arxiv 1809.04474) and the semanticscholar SN page did not parse via WebFetch; recovered the mechanism from the DeepMind blog + search snippets.
- "Q-value collapse" mostly returned OVERestimation/exploding-Q literature (SAC-N/EDAC, CQL pessimism), opposite of our constant/under-collapse case; only the AWR→BC degeneration thread was on-point.

## For the brainstormer
- **HEADLINE (rung 1), field-confirmed + surgically precise**: under output-feature normalization the value scale concentrates in the LAST layer (Gogianu: spectral norm matters most at the penultimate, which OFN already covers → constrain the OUTPUT q_out/v_out head, not the body). Options: weight-normalize the head (project kernel to unit norm / √d each step), or SimbaV2-style hyperspherical projection of the head.
- **CRITICAL CAUTION**: a NAIVE head ℓ2/weight-norm or spectral clip can ITSELF produce the constant-Q collapse B3 feared (removes the magnitude the critic uses to discriminate). Use a magnitude-PRESERVING variant: SimbaV2 shift-coordinate (concat a positive constant before ℓ2-norm to encode original norm), or PopArt affine re-parameterization.
- **BEST DUAL-PURPOSE LEVER = PopArt-style adaptive target normalization** (rungs 1+2+gate at once): normalizes the TD-target SCALE (killing the ~r̄/(1-γ)≈200 inflation pressure traced to normalize_rewards=false) AND preserves raw outputs/ordering by construction → bounds scale WITHOUT degenerating advantage. Pairs naturally with simple reward normalization as cheapest co-lever.
- **Reward-scaling caveat (rung 2)**: PARS shows reward scaling alone is weak and must pair with a normalization layer, and helps IQL less (in-sample) — treat reward normalization as a co-lever, not standalone.
- **Gate (rung 4) non-negotiable**: constant Q→uniform AWR→BC is recognized (CRR, "the critic is critical"); keep B3's required action-discrimination gate (Q std across actions > 0 via tools/iql_critic_head_scale_and_discrimination_probe.py) BEFORE testing k=1.
- **Realistic-upside framing (§12.3)**: even a fixed, discriminating critic may not clear the anchor CI (65.94 upper) on the up-weighted OOD tail, because that ceiling is driven by expert-only data coverage, not only value scale — if a discriminating critic still stalls, route to slice-only / hybrid offline→online augmentation rather than more critic surgery.
