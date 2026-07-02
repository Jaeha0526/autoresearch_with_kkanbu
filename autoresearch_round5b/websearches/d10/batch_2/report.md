# Websearch Report — Stream d10 (tuning), Batch 2

<!-- Persisted by orchestrator from websearcher inline return; native Write blocked for this websearcher (matches batch-1 orchestrator-persist convention). -->

**Stream**: d10
**Batch**: 2
**Total iterations**: 3
**Total WebSearch calls**: 7
**Total WebFetch calls**: 4 (1 returned HTTP 403 — disclosed)
**Cap hit**: no (stopped at ENOUGH after iteration 3)

Target (per state/blocked.md 2026-07-01 unblock note + d10-B1 part-7): d10-B2 tunes the
CONFIRMED CHAMPION = privileged_rl-B2 goal_progress×2 recipe (3-seed composite 88.80, CI
[87.22,89.72]; δ0.16 success 77.33%, 0% timeouts; residual OOD failure collision-dominated).
d10's distinct lever = install a NEW velocity-coupled clearance/braking reward TERM PAIRED
with a modest PPO entropy, to convert the brakeless commit law into decelerate-near-contact
and attack δ0.16 commit-law VARIANCE. Redundancy guards: not d11's coefficient/speed-cap
tuning; not privileged_rl-B2's goal_progress lever; distinct from the env's existing
POSITION-ONLY `boundary` barrier.

## Search trace

### Turn 1 — braking-term forms
Terms (why): open the unsearched braking/clearance shaping space along three axes — TTC
reward forms, velocity-coupled proximity penalties, potential-based shaping that avoids
freezing.
- TTC reward shaping → iteration_1.md
  - Key finding: expected-collision-TIME beats distance-to-obstacle as a risk signal (folds
    in relative velocity); brake/steer as a function of speed and TTC.
    [Tfresh AAMAS 2023] https://dl.acm.org/doi/abs/10.5555/3545946.3598797 ;
    [1901.00898] https://arxiv.org/pdf/1901.00898
  - Deceleration near obstacles is a NATURAL learned behavior when proximity penalty +
    velocity reward combine. [PMC8493784] https://pmc.ncbi.nlm.nih.gov/articles/PMC8493784/
- velocity-coupled proximity penalty → iteration_1.md
  - Key finding (FETCH 2403.01410): barrier reward r^BF = ḣ(s,ṡ) + γh(s) is VELOCITY-COUPLED
    — ∂r^BF/∂ṡ = h'(s); "near bounds the policy promotes ṡ to move away" = the literal braking
    primitive. Not potential-based, no optimality guarantee, δ by grid search.
    https://arxiv.org/html/2403.01410
- potential-based shaping + freezing → iteration_1.md
  - Key finding (FETCH 2603.06729, PSS-Social): potential-based clearance-zone shaping
    r = γΦ(s')−Φ(s), intimate-zone exponential + personal-zone linear penalty, with
    DENSITY-ADAPTIVE scaling η_t → holds 86–94% success 31% denser than training, freezing
    <1%; optimality-preserving. https://arxiv.org/html/2603.06729 ; PBRS policy-invariance
    [2502.01307] https://arxiv.org/html/2502.01307v1

### Turn 2 — entropy interplay, timeout tradeoff, CBF speed-clearance
Terms (why): fill the entropy × dense-safety-shaping gap; get collision-vs-timeout evidence
(champion 0% timeouts must not regress); confirm a "penalize speed within safe distance" term
is standard.
- entropy × reward-shaping → iteration_2.md
  - Key finding: entropy is an exploration-BREADTH knob; excessive entropy DEGRADES the
    primary objective → keep entropy modest. [2506.05615] https://arxiv.org/pdf/2506.05615 ;
    [PPO ranges] https://medium.com/aureliantactics/ppo-hyperparameters-and-ranges-6fc2d29bccbe
- survival penalty / timeout tradeoff → iteration_2.md
  - Key finding: per-step survival penalty + collision penalty explicitly balance fast-arrival
    vs safety; a collision-predictor + reward improves collision-free WITHOUT over-conservatism.
    [Sensors 2023] https://doi.org/10.3390/s23208651 ; [2502.13498]
    https://arxiv.org/pdf/2502.13498 ; [JMSE 2233] https://www.mdpi.com/2077-1312/13/12/2233
- CBF speed-clearance → iteration_2.md
  - Key finding: barrier reward shaping is SOFT; barrier weights introduce a BRITTLE
    safety–optimality trade-off. [Survey 2404.16879] https://arxiv.org/html/2404.16879v1 ;
    [CBF-RL 2510.14959] https://arxiv.org/html/2510.14959

### Turn 3 — TTC-for-static-obstacles + sizing / over-conservatism evidence
Terms (why): confirm TTC≈clearance/closing-speed transfers to our static forest; get concrete
sizing evidence.
- TTC static obstacle → iteration_3.md
  - Key finding: static obstacles → VO vectors / expected-collision-time reward; for static
    obstacles TTC reduces to clearance / closing-speed. [2203.10229]
    https://arxiv.org/pdf/2203.10229 ; [S0925231223012201]
    https://www.sciencedirect.com/science/article/pii/S0925231223012201
  - Key finding (FETCH 2505.18858): CBF Reward penalizes velocity deviation ONLY inside the
    unsafe region (h(x)<0) = braking term gated to a near-contact band; BUT unweighted/too-
    heavy → agent went OVERLY CONSERVATIVE, "rewards ~0, learned neither goal nor avoidance."
    https://arxiv.org/html/2505.18858v1

## Citations summary
- [Tfresh, AAMAS 2023] "Mitigating Imminent Collision … TTC-force Reward Shaping" —
  https://dl.acm.org/doi/abs/10.5555/3545946.3598797 — iter 1
- [Long/Fan-style] "RL Distributed Multi-Robot Nav w/ Reciprocal-VO Shaped Rewards" —
  https://arxiv.org/pdf/2203.10229 — iter 1, iter 3
- [Imminent Collision Mitigation w/ RL and Vision] — https://arxiv.org/pdf/1901.00898 — iter 1
- [On Reward Shaping for Mobile Robot Navigation (SLAM-based)] —
  https://arxiv.org/pdf/2002.04109 — iter 1
- [RL dynamic obstacle avoidance + path planning] —
  https://pmc.ncbi.nlm.nih.gov/articles/PMC8493784/ — iter 1
- [End-to-End Nav w/ Survival Penalty, Sensors 2023] — https://doi.org/10.3390/s23208651 ;
  https://pmc.ncbi.nlm.nih.gov/articles/PMC10610759/ — iter 1, iter 2
- [PSS-Social "Don't Freeze, Don't Crash"] — https://arxiv.org/html/2603.06729 — iter 1
- [Barrier Functions Inspired Reward Shaping] — https://arxiv.org/html/2403.01410 — iter 1
- [Improving Effectiveness of PBRS] — https://arxiv.org/html/2502.01307v1 — iter 1
- [When Maximum Entropy Misleads Policy Optimization] — https://arxiv.org/pdf/2506.05615 — iter 2
- [Entropy adjustment by interpolation for PPO] —
  https://www.sciencedirect.com/science/article/abs/pii/S0952197624005591 — iter 2
- [PPO Hyperparameters and Ranges] —
  https://medium.com/aureliantactics/ppo-hyperparameters-and-ranges-6fc2d29bccbe — iter 2
- [Navigating the Trade-Offs (maritime), JMSE] — https://www.mdpi.com/2077-1312/13/12/2233 ;
  preprint https://www.preprints.org/manuscript/202510.2185 — iter 2, iter 3
- [Collision-Aware Object-Goal Visual Nav, Two-Stage DRL] — https://arxiv.org/pdf/2502.13498 — iter 2
- [Guided by Guardrails: CBFs as Safety Instructors] — https://arxiv.org/html/2505.18858v1 — iter 2, iter 3
- [CBF-RL] — https://arxiv.org/html/2510.14959 — iter 2
- [Learning CBFs and application in RL: A Survey] — https://arxiv.org/html/2404.16879v1 — iter 2
- [Enhanced RL obstacle avoidance by collision-risk assessment] —
  https://www.sciencedirect.com/science/article/pii/S0925231223012201 — iter 3

## Dead ends
- WebFetch of https://www.mdpi.com/2077-1312/13/12/2233 → HTTP 403 (MDPI blocks the fetcher);
  the weight-mapping methodology is still usable from the search abstract, and the open
  preprint (preprints.org 202510.2185) is available if numbers are needed.
- A dedicated "entropy coefficient PAIRED WITH a braking reward" study did not surface — the
  two levers are treated separately in the literature. Not a blocker: the guidance (modest
  entropy for breadth, potential-based term for caution, orthogonal roles) is well-supported.

## For the brainstormer
- Use a POTENTIAL-BASED clearance/braking term, not a raw penalty. Potential-based shaping
  (r = γΦ(s′) − Φ(s)) preserves the optimal-policy set (PBRS, 2502.01307), so a braking term
  will NOT distort the champion's goal_progress×2 objective — the safest §5-legal way to add a
  reward TERM without changing the paradigm. PSS-Social (2603.06729) is the template: a
  clearance-zone potential (exponential near-contact + linear personal-zone) whose gradient
  gives anticipatory braking BEFORE contact, and whose density-adaptive scaling delivers exactly
  the OOD (δ0.16-denser-than-train) robustness d10 targets, with <1% freezing.
- Make it VELOCITY-COUPLED, and distinct from the env's existing `boundary` term. The current
  `boundary` (−0.5) is POSITION-ONLY (clipped 1/min_dist, speed-independent). The new term must
  penalize SPEED-while-close / closing-velocity (equivalently reward deceleration when min-
  clearance is low), i.e. r ∝ f(min_clearance)·(closing speed). For static trees TTC reduces to
  clearance / closing-speed (2203.10229) — a clean signal; the env already computes signed
  min-clearance and has velocity, so this is cheap and needs NO data regen. The barrier-reward
  result (2403.01410) confirms a reward whose velocity-gradient depends on clearance is the
  literal braking primitive.
- SIZE IT MODESTLY and gate it to the near-contact band. The sharpest warning in the field
  (Guardrails 2505.18858) is a total-collapse failure: an unweighted/too-heavy velocity-safety
  penalty drove "rewards ~0, learned neither goal nor avoidance." The CBF survey (2404.16879)
  calls the barrier weight a "brittle safety–optimality trade-off." Prescription: modest weight
  (comparable to, not dominating, the existing boundary −0.5 / collision −10), and active only
  inside the existing d_safe = d_coll + 0.5 m band so it doesn't tax free-space speed.
- Watch the timeout regression. The champion has 0% timeouts; an over-heavy braking term trades
  δ0.16 collisions for timeouts/freezing (net-null or worse). Verify the intended mechanism with
  the existing tools/braking_primitive_approach_probe.py (pre-event decel ratio should exceed 1)
  AND check the timeout rate stays ~0. Survival-penalty / two-stage evidence (Sensors 2023;
  2502.13498) shows anticipatory shaping can cut collisions without over-conservatism.
- Keep entropy MODEST, and treat it as orthogonal to the braking term. Entropy is an
  exploration-BREADTH knob; excessive entropy degrades the primary objective (2506.05615; PPO-
  ranges). d10-B1's ~0.001–0.002 recommendation was framed vs the pure_rl base (0.000172); the
  CHAMPION already runs entropy_cost=0.0112, so "modest entropy" here likely means keep the
  champion's ~0.011 (or a small bump), NOT drop to 0.001 — flag this as a decision the
  brainstormer must make explicitly. The braking TERM, not the entropy, is the load-bearing
  novelty per the redundancy guards.
- Redundancy check for the proposal: the term must be a NEW velocity-coupled reward component —
  NOT a bump of the existing `collision`/`boundary` coefficient and NOT a forward-speed-cap
  reduction (those are d11's lever), and NOT a goal_progress change (privileged_rl-B2's lever).

Key reference paths (absolute):
- Champion config: `<repo-root>/autoresearch_round5b/worktrees/privileged_rl/B2-E1/src/navigation/configs/Go1NavigationForestEnvV5/privileged_rl/training_config.py`
- Env reward/clearance code: `<repo-root>/autoresearch_round5b/worktrees/privileged_rl/B2-E1/src/navigation/envs/go1_navigation_forest_env_v5.py` (`_cost_boundary` ≈ line 376, `_cost_collision` ≈ line 358, `_compute_critic_clearance_descriptor` ≈ line 233)
- Braking diagnostic tool: `<repo-root>/autoresearch_round5b/tools/braking_primitive_approach_probe.py`
