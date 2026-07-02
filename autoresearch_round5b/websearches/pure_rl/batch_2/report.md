# Websearch Report — Stream `pure_rl`, Batch 2

**Stream**: pure_rl
**Batch**: 2
**Total iterations**: 3
**Total WebSearch calls**: 8
**Total WebFetch calls**: 5 (2 usable: PMC12431337, ar5iv 2104.03111; 3 unusable: binary PDFs 2104.03111 & 1702.02302, PMC redirect)
**Cap hit**: no

## Search trace

### Turn 1
**Terms chosen** (and why): B1 falsified the input-perturbation route; its clearance-blind, 0%-timeout
commit law makes STATE-DEPENDENT caution the next target. Probe (1) reward shaping tied to local
proximity/TTC, (2) risk-sensitive/distributional objectives, (3) whether single-density training can
generalize OOD without curriculum (forbidden by §5).
- risk-aware reward shaping TTC/clearance speed adaptation → [see iteration_1.md]
  - Key finding: risk/TTC/Safety-Potential reward shaping makes policies "initiate braking earlier and
    with greater magnitude before hazards materialize." [https://www.mdpi.com/2079-9292/14/22/4446]
- distributional/CVaR risk-sensitive caution → [see iteration_1.md]
  - Key finding: RC-DSAC conditions actor+critic on a runtime risk param β; CVaR-low yields fewest
    collisions but caution is IMPLICIT, not local-density-responsive. [https://arxiv.org/pdf/2104.03111]
- generalize to higher density without curriculum → [see iteration_1.md]
  - Key finding: literature consensus — without curriculum/domain-randomization, single-density RL does
    NOT generalize to higher density. [https://arxiv.org/pdf/2312.10557]

### Turn 2
**Terms chosen** (and why): B1 accelerates into obstacles (0% timeout) — find the documented reward
structure that induces braking, whether CVaR fits PPO without a distributional critic, and whether
local-proximity-conditioned behavior transfers low→high density.
- proximity penalty → braking → [see iteration_2.md]
  - Key finding: a velocity-DEPENDENT collision penalty is what makes RL agents slow down; without it
    they do not reduce speed. Squared-distance shaping prevents braking too early. [https://arxiv.org/pdf/1702.02302]
- CVaR-PPO without distributional critic → [see iteration_2.md]
  - Key finding: CVaR can augment the PPO objective directly (CVaR-PPO family), at added
    iteration-complexity/stability cost. [https://www.emergentmind.com/topics/conditional-value-at-risk-ppo-cvar-ppo, https://arxiv.org/html/2403.08955v3]
- adaptive speed / low→high density transfer → [see iteration_2.md]
  - Key finding: reactive controllers conditioned on the LOCAL neighborhood (not global map) are the
    reported route to cross-density transfer. [https://arxiv.org/pdf/2407.13530]

### Turn 3
**Terms chosen** (and why): close the two remaining task-listed directions (derived clutter-density obs
feature; entropy/exploration schedule) and try to confirm the velocity-dependent penalty mechanism.
- autonomous-braking fetch (1702.02302) → binary PDF, unusable; mechanism already established via iter-2 snippet. NOT counted as a citation.
- derived clutter-density obs feature → [see iteration_3.md]
  - Key finding: congestion/density estimation as a feature exists (hierarchical), and obstacle-
    distribution attention features improve generalization — but the rich versions are encoder changes
    (powerful-encoder pitfall). [https://arxiv.org/pdf/2503.12036, https://www.frontiersin.org/journals/neurorobotics/articles/10.3389/fnbot.2025.1646336/full]
- entropy schedule for OOD → [see iteration_3.md]
  - Key finding: decay entropy schedule consistently UNDERPERFORMS constant on in-dist AND OOD success;
    keep exploration pressure constant. [https://arxiv.org/html/2509.22576v1]

## Dead ends
- WebFetch of arXiv PDFs (2104.03111, 1702.02302) returned binary/garbled content — use the HTML/ar5iv mirror or the WebSearch snippet instead; PDF fetch is unreliable here.
- "generalize without curriculum" search: every hit prescribes curriculum/domain randomization — both forbidden by §5. Useful only as a NEGATIVE bound (input-distribution route is closed), not a positive lever.
- CBF / safety-filter approaches (RADAR-BPO) add an inference-time QP action filter → out-of-scope (eval pipeline immutable; the policy is the deliverable). Only the reward-side proximity term from that literature is in-scope.

## For the brainstormer
- **Primary lever — reward shaping that ties caution to LOCAL LIDAR proximity (a fixed reshaping,
  §5-legal, NOT curriculum).** B1's pathology (accelerates into visible obstacles, 0% timeout,
  clearance-blind) is the textbook symptom of a velocity-INDEPENDENT flat collision penalty (B0/B1 used
  collision=−10). The documented fix is a **velocity-dependent collision penalty** (cost ∝ impact
  speed) and/or a **clearance-margin reward** (e.g. min-distance − threshold, or a proximity-gated
  penalty active only when nearest-beam < r_safe). This couples behavior to local clutter, which varies
  within δ=0.04 and overlaps denser regimes at the tail — the plausible OOD-transfer route B1 lacked.
  [1702.02302; mdpi 14/22/4446; nature s41598-025-27702-6]
- **Guard against over-caution (the B1 trade in reverse).** Shape the proximity term so it is ~0 in
  open space (squared-distance / gated form) to protect the saturated δ≤0.04 cells (96–100%) and path
  efficiency; the win criterion is moving up-weighted δ≥0.08 WITHOUT >2 pp in-distribution loss.
  [1702.02302 "prevents braking too early when obstacle far"]
- **Secondary lever — risk-sensitive objective (CVaR).** Produces conservative, greater-clearance
  policies and CAN be injected at the PPO objective level (CVaR-PPO) rather than only via a
  distributional critic — but caution is implicit (RC-DSAC's wasn't local-density-responsive) and it
  adds training-stability/iteration cost. Position as higher-risk than reward shaping.
  [2104.03111; emergentmind CVaR-PPO; 2403.08955v3]
- **Exploration knob — keep entropy CONSTANT, do not decay.** Two sources confirm a decay schedule
  underperforms a constant coefficient on BOTH in-distribution and OOD success; the anchor's entropy is
  very low (1.7e-4), so a modest constant bump is the safe optimization-side lever. [2509.22576; 2605.13131]
- **Obs-feature route is lower-confidence.** Exposing a derived local-clutter/congestion feature has
  support, but the rich versions are encoder changes carrying the "powerful-encoder pitfall" flagged in
  batch-1; if used, keep it a thin scalar feature feeding the fixed core, not a new encoder. [2503.12036]
- **Closed routes (do not propose).** Input-distribution / curriculum / domain-randomization over
  density is forbidden (§5) and literature-ineffective without curriculum; inference-time CBF/safety
  filters violate eval immutability. The lever must change the OBJECTIVE or behavior conditioning, not
  the training distribution or the eval pipeline.

## Citations summary
- [Tang et al., AAMAS 2023] TTC-force Reward Shaping (Tfresh) — https://dl.acm.org/doi/abs/10.5555/3545946.3598797
- [MDPI Electronics 2025] Predictive Risk-Aware RL Using Safety Potential — https://www.mdpi.com/2079-9292/14/22/4446
- [MDPI Sensors 2025] Risk-Aware RL with Dynamic Safety Filter (RADAR-BPO) — https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12431337/
- [Nature Sci Rep 2025] Reward design for generalizable DRL racing — https://www.nature.com/articles/s41598-025-27702-6
- [Choi et al., 2021] Risk-Conditioned Distributional SAC (RC-DSAC) — https://arxiv.org/pdf/2104.03111
- [2023] BO-Curriculum for racing robustness — https://arxiv.org/pdf/2312.10557
- [arXiv 2017] Autonomous Braking via Deep RL — https://arxiv.org/pdf/1702.02302
- [EmergentMind] CVaR-PPO: Tail Risk Optimization — https://www.emergentmind.com/topics/conditional-value-at-risk-ppo-cvar-ppo
- [arXiv 2024] Efficient Risk-Sensitive Policy Gradient — https://arxiv.org/html/2403.08955v3
- [arXiv 2407] Reactive Planning: Escaping Local Minima — https://arxiv.org/pdf/2407.13530
- [arXiv 2404] Adaptive Speed Planning via DRL — https://arxiv.org/pdf/2404.17379
- [arXiv 2503] Hierarchical RL with Congestion Estimation — https://arxiv.org/pdf/2503.12036
- [Frontiers 2025] Spatiotemporal transformer obstacle avoidance — https://www.frontiersin.org/journals/neurorobotics/articles/10.3389/fnbot.2025.1646336/full
- [arXiv 2509] EPO: Entropy-regularized Policy Optimization — https://arxiv.org/html/2509.22576v1
- [arXiv 2605] ERPPO: Entropy Regularization-based PPO — https://arxiv.org/html/2605.13131v1
