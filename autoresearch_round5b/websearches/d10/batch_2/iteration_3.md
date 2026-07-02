# Iteration 3 — Stream d10, Batch 2

## Search rationale
Two things left to pin down before ENOUGH: (a) confirm the TTC-vs-clearance signal choice for
our STATIC-obstacle forest (our trees don't move, so TTC ≈ clearance / closing-speed) and
whether closing-velocity rewards are standard; (b) get concrete magnitude/weight methodology
and a worked example of the "penalize speed only within safe distance" braking term, plus any
hard evidence of the over-conservatism failure so the brainstormer can size the term.

## Search terms used
1. "time-to-collision static obstacle closing velocity reward reinforcement learning deceleration approach speed clearance ratio"
   (+ 2 WebFetch: MDPI 13/12/2233 [403 — see note]; arXiv 2505.18858)

Note: only 1 WebSearch term this turn (the two prior turns' results already surfaced the
target URLs); the turn's budget went to WebFetch deepening. Under the ≤3-terms cap.

## Findings

### Term 1: TTC / closing-velocity for static obstacles
- [arXiv 2203.10229] static line obstacles representable as velocity-obstacle (VO) vectors fed
  to the policy; expected-collision-time used as the risk-based reward signal. URL:
  https://arxiv.org/pdf/2203.10229
- [ScienceDirect S0925231223012201] "Enhanced RL dynamic obstacle avoidance by assessment of
  collision risk" — predictive collision-possibility as a reward signal. URL:
  https://www.sciencedirect.com/science/article/pii/S0925231223012201
- General finding: RL can output a velocity INCREMENT (change-rate) per step for smoother
  control and compute optimal per-step deceleration to stop appropriately — i.e., closing-
  velocity / TTC signals map cleanly onto a deceleration reward. For STATIC obstacles TTC
  reduces to clearance / closing-speed (velocity component toward the nearest obstacle).

## WebFetch deepenings
- FETCH MDPI 13/12/2233 (maritime trade-off): HTTP 403 Forbidden — content not retrieved.
  Fallback: the search abstract (iteration 2) confirms they systematically vary PPO reward
  weights to map the collision-safety vs mission-time frontier; the open-access preprint is at
  https://www.preprints.org/manuscript/202510.2185 if the orchestrator wants the numbers.
- FETCH arXiv 2505.18858 (Guardrails/CBF): CBF Reward (Eq. 11): r = |v_cbf − v_des| +
  |a_cbf − a_rl| if h(x) < 0, else 0 — a penalty ACTIVE ONLY inside the unsafe region,
  penalizing velocity deviation from the CBF-safe velocity (a braking term). CRITICAL
  CAUTION: with velocity-deviation weighted equally to action-deviation and summed WITHOUT
  coefficients, the agent became OVERLY CONSERVATIVE — "rewards around zero throughout
  training," "learned neither to reach the goal nor to avoid the obstacle." No task learning.
  No weighting scheme given. (~150 words)

## Interpretation
For our static forest, TTC collapses to a clean clearance/closing-speed signal, so the
braking term can be either (a) a potential-based clearance-zone shaping (PSS-Social form) or
(b) a speed-penalty gated by the existing d_safe = d_coll + 0.5 m band already in the env.
The Guardrails result is a sharp, concrete warning: a braking term that is too heavy or not
decoupled from the task reward zeros out task learning (total collapse). This nails the
sizing prescription — MODEST weight, potential-based (optimality-preserving), gated to the
near-contact band — and confirms ENOUGH: the brainstormer has the forms, the OOD property, the
freezing/timeout risk, the entropy interplay, and the sizing caution.

## iteration cap: NOT reached — stopped at ENOUGH after iteration 3.
