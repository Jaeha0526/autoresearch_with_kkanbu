# Iteration 1 — Stream d10, Batch 2

## Search rationale
Batch-1 covered entropy/generalization but never searched braking/clearance reward shaping —
the load-bearing part of d10's assigned lever. I open on the three core unknowns: (a) TTC-
based braking reward forms for RL navigation, (b) velocity-coupled proximity/deceleration
penalties (vs the env's existing position-only boundary term), and (c) potential-based
shaping that avoids over-conservative freezing (the champion's 0%-timeout property is a
regression risk).

## Search terms used
1. "time-to-collision reward shaping reinforcement learning navigation obstacle avoidance braking"
2. "velocity-dependent proximity penalty reward reinforcement learning mobile robot decelerate near obstacle"
3. "potential-based reward shaping safe navigation avoid over-conservative frozen agent reinforcement learning"

## Findings

### Term 1: TTC reward shaping
- [Tfresh / AAMAS 2023] "Mitigating Imminent Collision for Multi-robot Navigation: A TTC-force
  Reward Shaping Approach" — shapes reward with TTC-force to pick actions that mitigate
  imminent collision. URL: https://dl.acm.org/doi/abs/10.5555/3545946.3598797
- [RVO-shaped rewards] "RL Distributed Multi-Robot Navigation with Reciprocal Velocity
  Obstacle Shaped Rewards" — VO/RVO geometry used to shape the reward toward collision-free
  velocities. URL: https://arxiv.org/pdf/2203.10229
- Key field consensus surfaced: expected-collision-TIME represents collision risk better than
  distance-to-obstacle because it folds in relative velocity; braking/steering can be chosen
  as a function of instantaneous speed and TTC. URL (imminent-collision-mitigation):
  https://arxiv.org/pdf/1901.00898

### Term 2: velocity-coupled proximity penalty
- [arXiv 2002.04109] "On Reward Shaping for Mobile Robot Navigation" — proximity penalties
  (min-distance tolerance, step-function increase as robot nears obstacle). URL:
  https://arxiv.org/pdf/2002.04109
- [PMC8493784] "RL-based dynamic obstacle avoidance + path planning" — with proximity penalty
  + velocity reward, RL learns deceleration/stopping/direction-change avoidance behaviors;
  deceleration near obstacles is a NATURAL learned behavior when proximity penalties combine
  with velocity rewards. URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC8493784/
- [PMC10610759 / Sensors 2023] "End-to-End Autonomous Navigation … Survival Penalty
  Function" — per-step survival penalty balances fast-arrival vs collision-avoidance. URL:
  https://pmc.ncbi.nlm.nih.gov/articles/PMC10610759/

### Term 3: potential-based shaping + freezing avoidance
- [arXiv 2603.06729] "Don't Freeze, Don't Crash (PSS-Social)" — potential-based proxemic
  shaping with DENSITY-ADAPTIVE scaling; strong collision-free performance BEYOND training
  density with LOW freezing rate. URL: https://arxiv.org/html/2603.06729
- [arXiv 2403.01410] "Barrier Functions Inspired Reward Shaping for RL" — barrier-inspired
  shaping term. URL: https://arxiv.org/html/2403.01410
- [arXiv 2502.01307] "Improving the Effectiveness of Potential-Based Reward Shaping" —
  PBRS preserves the optimal-policy set (policy invariance). URL:
  https://arxiv.org/html/2502.01307v1

## WebFetch deepenings
- FETCH arXiv 2603.06729 (PSS-Social): potential Φ(s) = −wg·‖p−g‖ − η_t(w_i C_i + w_p C_p),
  shaping r = γΦ(s') − Φ(s). Two proxemic zones: intimate zone d<d_i → exponential repulsion
  ϕ_i = k_rep·exp(clip[(d_i−d)/σ_i]); personal zone → linear penalty ϕ_p = κ_p(d_p−d).
  DENSITY-ADAPTIVE factor η_t down-weights proxemic cost by local load so the reward doesn't
  inflate purely from more neighbors → avoids over-conservatism as density rises. OOD:
  trained N∈[11,16], holds 93.6% @N=19 and 86.4% @N=21 (31% denser than train max), freezing
  <1%, vs attention baselines collapsing to ~10%. Does NOT discuss entropy. (~150 words)
- FETCH arXiv 2403.01410 (Barrier-function reward): r^BF(s,ṡ) = ḣ(s,ṡ) + γh(s); exponential
  barrier h_exp = Σ δ_a[1 − (e^{δ_b(s−s_max)} + e^{δ_b(s_min−s)})]. CRITICAL: reward is
  VELOCITY-COUPLED — ∂r^BF/∂ṡ = h'(s), so the velocity-gradient depends on position/clearance;
  "near bounds the policy promotes ṡ to move away." NOT potential-based, no optimality
  guarantee, no safety guarantee during training; δ params found by grid search; "appropriate
  δ allows better exploration while staying within bounds." (~150 words)

## Interpretation
The field strongly supports a velocity-coupled clearance/braking term, and gives two concrete
templates: a POTENTIAL-BASED clearance-zone shaping (PSS-Social — optimality-preserving,
anticipatory, freezing-resistant, with density-adaptive scaling that is exactly the OOD
property d10 needs at δ0.16) and a VELOCITY-COUPLED barrier reward (2403.01410 — reward whose
velocity gradient depends on clearance = the literal braking primitive). TTC/closing-velocity
is a better risk signal than raw distance. Freezing is a real documented failure of naive
big penalties → the potential-based / density-adaptive form is the safe path.
