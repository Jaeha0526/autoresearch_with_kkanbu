# Websearch Report — Stream `d10`, Batch 2

**Stream**: d10 (tuning within constraint)
**Batch**: 2
**Total iterations**: 3 (2 search iterations + 1 ENOUGH-close)
**Total WebSearch calls**: 6
**Total WebFetch calls**: 0 (WebFetch unavailable in context-mode — see note)
**Cap hit**: no (kkanbu returned ENOUGH on turn 3)

> **Tooling note (honesty):** WebFetch is intercepted in this environment
> ("No such tool available"); deep-fetch of individual papers was impossible.
> All findings come from WebSearch result summaries + titles/URLs. No page-body
> content was fabricated; every citation resolves to a URL surfaced by WebSearch
> in iteration_1.md / iteration_2.md. kkanbu was reachable for all 3 turns
> (profile `scientist`, learn=False, single session 4b925957-...).

## Committed direction (kkanbu, this batch)
d10-B2 = a **single-knob A/B that attacks closing-speed COMMITMENT directly**, on
the pure_rl (PPO) restore recipe (anchor `state/anchors/pure_rl.json`, composite_w
83.0). Concretely: **a single-coefficient soft inverse-TTC penalty — penalize
closing-speed GATED on short LiDAR range — swept as ONE scalar**, holding
everything else fixed. Judged per-density against the falsifier **delta0.16 success
rises >= ~+4pp WITHOUT giving back delta0.12** (genuine density-invariant lift, NOT
another coverage-window-slide like the falsified entropy knob in B1). A
reward-shaping term is an allowed training-objective change (§5); restore-
continuation from pure_rl-B0 as in B1.

## Conversation trace with kkanbu

### Turn 1
**kkanbu asked for**:
- "time-to-collision reward shaping reinforcement learning navigation"
- "potential-based reward shaping policy invariance Ng 1999 safety distance"
- "LIDAR range-conditioned collision avoidance reward scalar weight quadruped"

**Search resolution**:
- term 1 → [see iteration_1.md](iteration_1.md)
  - Key finding: Tfresh (AAMAS 2023) shapes PPO reward with a time-to-collision force and reports **expected collision time > distance-to-obstacle** as a risk representation — the direct closing-speed-penalty match. [cite: https://dl.acm.org/doi/abs/10.5555/3545946.3598797]
- term 2 → [see iteration_1.md](iteration_1.md)
  - Key finding: Ng-1999 PBRS theorem F=γΦ(s')−Φ(s) leaves the optimal-policy set unchanged (policy invariance) — the guarantee kkanbu's falsifier turns on. [cite: https://www.semanticscholar.org/paper/Policy-Invariance-Under-Reward-Transformations:-and-Ng-Harada/94066dc12fe31e96af7557838159bde598cb4f10]
- term 3 → [see iteration_1.md](iteration_1.md)
  - Key finding: Frontiers Neurorobotics 2023 **velocity-range-based reward shaping with a LiDAR sensor** is the closest structural match; MDPI Robotics 2021 gives a concrete **range-gated conditional penalty** form r_t = r̄ − c̄·[min(LiDAR)<d] − 2^(d̄−m_d). [cite: https://www.frontiersin.org/journals/neurorobotics/articles/10.3389/fnbot.2023.1210442/full ; https://www.mdpi.com/2218-6581/10/2/73]

### Turn 2
**kkanbu asked for** (to close gaps (a) form, (b) scalar weight, invariance):
- "inverse time-to-collision penalty PPO closing velocity reward"
- "collision avoidance reward weight ablation sweep navigation locomotion"
- "action-dependent reward shaping policy invariance proof velocity penalty"

**Search resolution**:
- term 1 → [see iteration_2.md](iteration_2.md)
  - Key finding (gap a): the canonical risk signal is **TTC = range / closing-speed** (folds distance AND closing velocity into one scalar) — not a pure range-derivative nor a pure reciprocal. [cite: https://www.preprints.org/manuscript/202510.2185/v1/download]
- term 2 → [see iteration_2.md](iteration_2.md)
  - Key finding (gap b/method): Omni-Perception 2025 is the legged/LiDAR match; UAV-swarm DRL 2026 ablates reward components **across three obstacle densities** (the lift-without-giveback template); JMSE-2025 sweeps reward weights on the collision-vs-time Pareto front. [cite: https://arxiv.org/html/2505.19214 ; https://arxiv.org/pdf/2601.13657 ; https://www.preprints.org/manuscript/202510.2185]
- term 3 → [see iteration_2.md](iteration_2.md)
  - Key finding (invariance): ADOPS 2025 — a **naive action-dependent penalty ψ(s,a) VIOLATES Ng-1999** (no telescoping cancellation); a closing-speed=action penalty is a deliberate objective change, NOT auto-invariant. The genuine-lift test must come from the per-density falsifier. [cite: https://arxiv.org/pdf/2505.12611]

### Turn 3
**kkanbu replied `ENOUGH`** ([iteration_3.md](iteration_3.md)). Reason: the three
gaps (TTC form, scalar-weight/method, invariance) are closed; the load-bearing
finding is ADOPS — it removes any reliance on a borrowed invariance proof and
puts the genuine-lift judgment squarely on the per-density falsifier. The knob is
well-specified (single-coefficient soft inverse-TTC, one scalar, per-density
metric); more terms would be premature.

## Citations summary
- [Zhu et al. AAMAS 2023] "Mitigating Imminent Collision for Multi-robot Navigation: A TTC-force Reward Shaping Approach (Tfresh)" — https://dl.acm.org/doi/abs/10.5555/3545946.3598797 — iter 1 term 1
- [2024] "RUMOR: RL for Understanding a Model of the Real World for Navigation in Dynamic Environments" — https://arxiv.org/pdf/2404.16672 — iter 1 term 1
- [MDPI JMSE 2025 / Preprints 202510.2185] "Navigating the Trade-Offs: Quantitative Analysis of RL Reward Functions for Maritime Collision Avoidance" — https://www.mdpi.com/2077-1312/13/12/2233 ; https://www.preprints.org/manuscript/202510.2185 ; full text https://www.preprints.org/manuscript/202510.2185/v1/download — iter 1 term 1, iter 2 terms 1+2
- [2022] "RL Distributed Multi-Robot Navigation" — https://arxiv.org/pdf/2203.10229 — iter 1 term 1
- [2024] "Robot Navigation with Entity-Based Collision Avoidance using Deep RL" — https://arxiv.org/html/2408.14183v1 — iter 1 term 1, iter 2 term 2
- [Ng, Harada, Russell 1999, ICML] "Policy Invariance Under Reward Transformations" — https://www.semanticscholar.org/paper/Policy-Invariance-Under-Reward-Transformations:-and-Ng-Harada/94066dc12fe31e96af7557838159bde598cb4f10 — iter 1 term 2, iter 2 term 3
- [2025] "Improving the Effectiveness of Potential-Based Reward Shaping in RL" — https://arxiv.org/html/2502.01307v1 — iter 1 term 2
- [2024] "Potential-Based Intrinsic Motivation: Preserving Optimality with Complex, Non-Markovian Shaping Rewards" — https://arxiv.org/pdf/2410.12197 — iter 1 term 2
- [Wiewiora 2003] "Potential-Based Shaping and Q-Value Initialization are Equivalent" — https://arxiv.org/pdf/1106.5267 — iter 1 term 2
- [Kim et al., Frontiers Neurorobotics 2023] "Velocity range-based reward shaping for map-less navigation with LiDAR and deep RL" — https://www.frontiersin.org/journals/neurorobotics/articles/10.3389/fnbot.2023.1210442/full — iter 1 term 3
- [MDPI Robotics 2021] "A Collision Avoidance Method Based on Deep RL" (range-gated conditional penalty form) — https://www.mdpi.com/2218-6581/10/2/73 — iter 1 term 3
- [2023] "Impact of LiDAR Configuration on Goal-Based Navigation within a Deep RL Framework" — https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10747335/ — iter 1 term 3
- [2020] "Realtime Collision Avoidance for Mobile Robots in Dense Crowds (Implicit Multi-sensor Fusion + Deep RL)" — https://arxiv.org/pdf/2004.03089 — iter 1 term 3
- [ScienceDirect 2023] "PPO with reciprocal velocity obstacle based collision avoidance for multi-USV" — https://www.sciencedirect.com/science/article/abs/pii/S002980182300389X — iter 2 term 1
- [2024] "Monocular Obstacle Avoidance Based on Inverse PPO for Fixed-wing UAVs" — https://arxiv.org/html/2411.18009 — iter 2 term 1
- [2020] "DenseCAvoid: Real-time Navigation in Dense Crowds using Anticipatory Behaviors" — https://arxiv.org/pdf/2002.03038 — iter 2 term 1
- [2019] "IVO: Inverse Velocity Obstacles for Real Time Navigation" — https://arxiv.org/pdf/1905.01438 — iter 2 term 1
- [Su et al., arXiv 2025] "Omni-Perception: Omnidirectional Collision Avoidance for Legged Locomotion in Dynamic Environments (PD-RiskNet)" — https://arxiv.org/html/2505.19214 — iter 2 term 2
- [arXiv 2026] "Communication-Free Collective Navigation for a Swarm of UAVs via LiDAR-Based Deep RL" (density-stratified reward-component ablation) — https://arxiv.org/pdf/2601.13657 — iter 2 term 2
- [arXiv 2025] "Hybrid DQN-TD3 RL for Autonomous Navigation in Dynamic Environments" — https://arxiv.org/pdf/2510.26646 — iter 2 term 2
- [arXiv 2025] "Action-Dependent Optimality-Preserving Reward Shaping (ADOPS)" — https://arxiv.org/pdf/2505.12611 — iter 2 term 3
- [RLDM 2022] "Distributional Reward Shaping: Point Estimates Are All You Need" — https://ssanner.github.io/papers/rldm22_distrs.pdf — iter 2 term 3
- [2017] "Policy Invariance under Reward Transformations for Multi-Objective RL" — https://www.researchgate.net/publication/316839917_Policy_Invariance_under_Reward_Transformations_for_Multi-Objective_Reinforcement_Learning — iter 2 term 3

## Dead ends
- No deep-fetch possible (WebFetch blocked) → exact numeric scalar-weight values
  could NOT be extracted beyond WebSearch summaries. The brainstormer should treat
  the coefficient magnitude as a quantity to PILOT (small range-sweep), not a
  literature constant. Not a search dead-end, a tooling limitation.
- No quadruped-SPECIFIC TTC-reward coefficient was found; Omni-Perception is the
  closest legged-LiDAR reference but its reward design is risk-field (PD-RiskNet),
  not a single closing-speed scalar — structurally adjacent, not a drop-in number.

## For the brainstormer
- **Lever (kkanbu-committed, single knob)**: add ONE reward term = a soft
  **inverse-TTC penalty** — penalty proportional to **closing-speed gated on short
  LiDAR range** (TTC = closest-beam range / closing-speed; the canonical form folds
  both, per JMSE-2025). Sweep the **single scalar coefficient** as the A/B axis;
  hold the entire rest of the pure_rl-B0 restore recipe fixed (so it stays
  attributable, per the anchor-provenance rule). Do NOT re-tune entropy (B1's
  falsified window-slide lever).
- **Form choices to specify before launch**: (i) gate on closest-beam DISTANCE
  threshold with a smooth penalty (MDPI-2021 conditional form) vs gate on
  relative/closing VELOCITY (RVO / Tfresh) — kkanbu's resolved answer is the
  COMBINED TTC scalar, so prefer penalty ∝ closing_speed · 1[range<d_gate] (or
  ∝ closing_speed/range near contact). (ii) Tfresh evidence: TTC/expected-collision-
  time beats raw distance as the risk signal — favors a velocity-aware gate over a
  pure proximity penalty.
- **Invariance caveat (load-bearing)**: a closing-speed penalty is ACTION-dependent
  (velocity is the action), so it is **NOT Ng-1999 policy-invariant** by default
  (ADOPS 2025). That's allowed (§5 permits objective changes) but it means you
  CANNOT claim "genuine fix" from any borrowed invariance proof — the genuine-lift
  verdict must come ENTIRELY from the per-density falsifier (delta0.16 ≥+4pp without
  delta0.12 giveback). If a provably-optimality-preserving variant is wanted, ADOPS
  is the construction to cite, but it adds complexity beyond a single scalar.
- **Eval/judging method**: use a density-stratified component-ablation read
  (UAV-swarm 2026 template) — report per-density delta vs B0/B1, not just composite,
  so the lift-vs-window-slide distinction is visible. Expect a speed-vs-safety
  tradeoff (JMSE-2025 Pareto): pick a coefficient strong enough to bend the
  0.5-1.0m saturation band WITHOUT globally over-braking and killing nominal speed —
  pilot the magnitude (no literature constant available).
- **Risk to watch**: the same trap as B1 — a too-strong braking penalty could
  globally slow the policy and BUY delta0.16 by spending nominal-speed success at
  low density (the mirror-image window-slide). The falsifier already guards delta0.12;
  the brainstormer should also eyeball delta0.01-0.08 don't regress.
