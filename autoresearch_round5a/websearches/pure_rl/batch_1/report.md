# Websearch Report — Stream `pure_rl`, Batch 1

**Stream**: pure_rl
**Batch**: 1
**Total iterations**: 2 (iter 1 = search; iter 2 = kkanbu ENOUGH, no searches)
**Total WebSearch calls**: 3
**Total WebFetch calls**: 0 successful via WebFetch (the WebFetch tool was redirected to unavailable context-mode tools); deepening done via 3 direct curl abstract fetches (arXiv 2310.15020, 1904.08129, 2503.11467). 2 page fetches (Nature, MDPI) were JS-rendered/unparseable — those are search-summary-level only, noted inline.
**Cap hit**: no (loop closed by kkanbu ENOUGH at iteration 2, well under the 5-iteration cap)

## Conversation trace with kkanbu

### Turn 1
**kkanbu asked for** (3 terms):
- "domain randomization observation noise generalization reinforcement learning robot navigation out-of-distribution"
- "entropy regularization PPO exploration generalization gap on-policy"
- "reward shaping robustness obstacle avoidance generalization unseen density reinforcement learning"

**Search resolution**:
- Term 1 → [see iteration_1.md](iteration_1.md)
  - Key finding: OOD generalization in navigation comes from a representation INVARIANT to the train-test shift (provably reduces train-test A-distance), not from buying data coverage — which fits the disallowed-curriculum control. [cite: https://arxiv.org/abs/2310.15020]
- Term 2 → [see iteration_1.md](iteration_1.md)
  - Key finding: PPO overfits its training environment; the train-test generalization gap is larger WITHOUT entropy regularization, so raising the anchor's very-low entropy_cost=0.000172 is a clean single-axis anti-overfitting lever. [cite: https://arxiv.org/abs/1904.08129 ; https://www.emergentmind.com/topics/entropy-regularization]
- Term 3 → [see iteration_1.md](iteration_1.md)
  - Key finding: in the SAME hierarchical-quadruped setting, Hi-QARL hardens the high-level navigator by treating obstacles as bounded-rational adversaries (curriculum over adversary rationality, NOT over density) — a method-side robustness lever with the obstacle distribution held fixed; separately, stochastic reward shaping generalized to unseen obstacle densities better than deterministic. [cite: https://arxiv.org/html/2503.11467 ; https://www.nature.com/articles/s41598-025-27702-6]

### Turn 2 — kkanbu ENOUGH
**kkanbu decided**: enough field context. Steer the brainstormer to the **invariance family** (LIDAR/observation normalization + obstacle-PLACEMENT randomization at fixed δ=0.04) as the primary slot, because it provably tightens the generalization bound by reducing train-test A-distance rather than re-importing density variety through the side door. **Raise entropy_cost** is the strong secondary single-axis lever (anchor's 0.000172 is suspiciously low) but is a coarser, not-specifically-density-invariant instrument. **Park** the Hi-QARL adversarial-rationality mechanism — same setting and intriguing, but not single-axis enough to isolate and explain mechanistically. Verbatim in [iteration_2.md](iteration_2.md).

## Citations summary
- [Wang/Rana et al. 2023] "Invariance is Key to Generalization: Examining the Role of Representation in Sim-to-Real Transfer for Visual Navigation" — https://arxiv.org/abs/2310.15020 — used in: iteration_1 Term 1 (deep fetch)
- [Kanagawa & Kaneko 2019] "Rogue-Gym: A New Challenge for Generalization in Reinforcement Learning" — https://arxiv.org/abs/1904.08129 — used in: iteration_1 Term 2 (deep fetch)
- [Bertola et al. 2025] "Dynamic Obstacle Avoidance with Bounded Rationality Adversarial Reinforcement Learning (Hi-QARL)" — https://arxiv.org/html/2503.11467 — used in: iteration_1 Term 3 (deep fetch)
- [Entropy Regularization overview] — https://www.emergentmind.com/topics/entropy-regularization — used in: iteration_1 Term 2 (search summary)
- ["Policy Optimization RL with Entropy Regularization"] — https://arxiv.org/pdf/1912.01557 — used in: iteration_1 Term 2 (search summary)
- [Nature Sci Reports 2025] "Reward design and hyperparameter tuning for generalizable deep RL agents in autonomous racing" — https://www.nature.com/articles/s41598-025-27702-6 — used in: iteration_1 Term 3 (search summary; page not deep-fetched)
- [MDPI 2023] "Evaluating Domain Randomization in Deep RL Locomotion Tasks" — https://www.mdpi.com/2227-7390/11/23/4744 — used in: iteration_1 Term 1 (search summary; page not deep-fetched)
- [Springer 2025] "Deep RL for robust robot navigation in complex and crowded environments" — https://link.springer.com/article/10.1007/s44443-025-00357-z — used in: iteration_1 Term 3 (search summary)
- [Müller et al. 2020] "Sim-to-Real Transfer with Incremental Environment Complexity ... Depth-Based Robot Navigation" — https://arxiv.org/pdf/2004.14684 — used in: iteration_1 Term 1 (search summary)

## Dead ends
- WebFetch tool (and the context-mode ctx_* tools it redirected to) were unavailable in this invocation; deep reads were recovered via direct curl of arXiv abstract pages. The Nature (s41598-025-27702-6) and MDPI (2227-7390/11/23/4744) HTML pages are JS-rendered and did not yield a parseable abstract via curl, so those two remain at WebSearch-summary fidelity only (flagged inline, not fabricated).
- Domain-randomization-for-coverage framing (Term 1's survey thread) is a partial dead end for THIS study: the literature itself notes DR "has limited success in navigation because of the difficulty of achieving sufficient data coverage" — reinforcing kkanbu's steer that the win must come from invariance, not coverage.

## For the brainstormer
- **Primary slot (kkanbu's explicit steer): the invariance family.** Propose a single-axis modification of the B0 PPO recipe that targets density-INVARIANCE without changing the δ=0.04 training distribution — i.e. obstacle-PLACEMENT randomization at fixed density and/or LIDAR observation normalization (and optionally observation-noise/dropout as an invariance regularizer). Rationale: invariant representations provably reduce the train-test A-distance and tighten the OOD generalization bound (arXiv 2310.15020); the disallowed-curriculum constraint is the scientific control, not a handicap.
- **Strong secondary single-axis lever: raise `entropy_cost`.** The anchor's `entropy_cost=0.000172` is unusually low; field evidence (arXiv 1904.08129 + entropy-regularization consensus) is that the train-test gap widens without entropy regularization and PPO overfits its training env. This is the cleanest one-knob A/B if a recipe-mutation-with-real-attribution is wanted (note the §-anchor-provenance rule: the mutation must change the actual training recipe, not just a config file).
- **Park (do not lead with): Hi-QARL adversarial-obstacle robustness** (arXiv 2503.11467). It is the exact same hierarchical-quadruped setting and keeps obstacle density fixed (curriculum is over adversary rationality), making it a legitimate later candidate — but kkanbu judges it too rich/multi-axis to isolate and explain mechanistically in this batch.
- **The entire scoring gap is OOD** (δ ≥ 0.08; the anchor is 100/100/96/87/69/73 across densities, and weights 1.5/2.0/2.5 there). Any proposed mutation should be argued for in terms of why it would lift the δ ∈ {0.08, 0.12, 0.16} survivors specifically.
- **Reward-shaping note (lower priority):** stochastic > deterministic reward shaping for unseen-density transfer, and local-frame perceptual encoding + adaptive directional reward generalize across densities — available if the brainstormer prefers a reward-side single-axis move over an obs-side one.
- **Attribution discipline:** whatever single axis is chosen, the mutation must alter the real B0 recipe (rl_config / training scheme), and kkanbu was explicit it "won't accept any score gain ... as a real result until I can explain mechanistically why the denser-field survival improved" — so favor a lever whose mechanism is isolable.
