# Iteration 2 — Stream `d11`, Batch 2

## Search rationale

Iteration 1 established that both §5-legal collision-geometry knobs (collision-penalty
coefficient, forward-speed cap) have field support, and that the dominant RISK is
over-caution. Iteration 2 sharpens (a) the over-caution / timeout-freezing failure mode
so the brainstormer can SIZE a single modest knob step rather than an aggressive one,
(b) whether the discount factor gamma is a credible alternative single OOD-safety knob,
and (c) the speed-vs-avoidance tradeoff for legged/PPO navigation specifically (the
champion is a Go1 quadruple PPO).

## Search terms used
1. "reward penalty too high agent freezes timeout over-conservative reinforcement learning navigation robot stops moving"
2. "discount factor gamma tuning effect collision avoidance safety horizon reinforcement learning navigation"
3. "forward velocity reward weight legged robot navigation speed vs obstacle avoidance tradeoff PPO"

## Findings

### Term 1: over-caution / freezing failure mode (sizing the penalty step)
- [Zhong Hong, Medium DRL reward-function guide] "Real-World DRL: 5 Essential Reward
  Functions" — a collision penalty set TOO HIGH makes the agent avoid an ENLARGED region
  around obstacles; if goal-reaching reward is too low vs movement/penalty cost, the agent
  chooses NOT to move and gets stuck. Direct statement of the freezing failure.
  URL: https://medium.com/@zhonghong9998/real-world-drl-5-essential-reward-functions-for-modeling-objectives-and-constraints-e742325d4747
- [Pardo et al. 2018, "Time Limits in RL", arXiv 1712.00378] — a time-aware agent learns
  to STAY IN PLACE when there isn't enough time to reach the goal; in fail-terminating
  envs a time penalty can encourage the agent to FAIL QUICKLY to minimize cumulative
  penalty. Implies: when raising collision penalty, watch the TIMEOUT and early-collision
  rates as the over-caution signature. URL: https://arxiv.org/pdf/1712.00378
- Synthesis: penalty scaling helps INITIALLY (fewer violations) then REVERSES (decreased
  performance from over-conservatism) — an interior optimum, matching iter-1's 98%->22%
  collapse. => propose a SINGLE MODEST step, not an aggressive multiplier.

### Term 2: discount factor gamma as an alternative single safety knob
- [Hsu et al. 2021, "Safety and Liveness Guarantees through Reach-Avoid RL", arXiv 2112.12288]
  — the discounted reach-avoid set is always an UNDER-approximation of the true safe set
  and approaches it as gamma->1; any gamma yields a CONSERVATIVE-but-safe set. Higher gamma
  => longer safety horizon / earlier avoidance. URL: https://arxiv.org/pdf/2112.12288
- [Milvus AI reference] "How does the discount factor (gamma) affect RL training?" — higher
  gamma weights long-term reward (find a longer but safer path), lower gamma favors immediate
  reward; gamma affects both training stability and policy quality.
  URL: https://milvus.io/ai-quick-reference/how-does-the-discount-factor-gamma-affect-rl-training
- Note: pure_rl/d10 recipe already runs `discounting=0.9908`. Gamma is a legal single knob
  but its effect on collision geometry is more DIFFUSE than the direct collision-penalty /
  speed-cap levers; treat as a secondary fallback, not the primary proposal.

### Term 3: speed-vs-avoidance tradeoff for legged/PPO navigation
- [Springer/J. King Saud Univ. 2025] "DRL for robust robot navigation in complex and crowded
  environments" — explicit two-objective framing: move fast to minimize time AND safely avoid
  collisions; balanced via multi-objective reward weights. URL: https://link.springer.com/article/10.1007/s44443-025-00357-z
- [synthesis, legged-PPO] reward typically = avoidance (safe-distance + collision penalty) +
  regularization (stable gait) + adaptive (speed adaptation under threat). "If linear velocity
  is too small, navigation efficiency drops; if too large, safety drops" — the speed-cap knob
  has a documented DOWNSIDE at low density (efficiency / timeout), so the cap should be lowered
  only MODESTLY. URL: https://arxiv.org/pdf/2301.06512 (DRL-VO velocity-obstacle navigation)

## WebFetch note
No WebFetch attempted this turn (iteration-1 showed MDPI/Nature/preprints all gate WebFetch
with 403/auth-redirect). All findings rest on WebSearch result summaries.

## Interpretation (1-3 sentences)
The over-caution failure mode is real and quantified: too-high collision penalty enlarges the
effective obstacle region and can FREEZE the agent (stay-in-place / fail-fast), so the OOD gain
from raising the penalty (or lowering the speed cap) reverses past an interior optimum — the
single d11 knob must be a MODEST step with timeout/freeze rate watched as the over-caution
signature. Discount-factor gamma is a legal-but-diffuse fallback; the direct collision-geometry
levers (collision-penalty coefficient, forward-speed cap) remain the primary recommendation.

## ENOUGH
Reason: both conditional branches are covered to decision grade — the RL-champion branch now has
field-grounded direction AND failure-mode/sizing guidance for the two primary §5-legal knobs
(collision-penalty coefficient, forward-speed cap) plus a fallback (gamma), and the BC-champion
branch is already settled by the d11-B1 structural-immunity mechanism (no inert knob to propose).
Stopping at iteration 2; the brainstormer has what it needs once the champion resolves.
