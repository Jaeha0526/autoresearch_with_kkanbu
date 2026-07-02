# Iteration 1 — Stream `d11`, Batch 2

## Search rationale

The B1 mechanism finding closes the BC input-side branch (structural immunity: a
non-evasive expert => no evasive targets => no input-noise knob can help). The
likely champion is an RL/PPO stream (privileged_rl-B0/B1, d10<-pure_rl, pure_rl —
all PPO). For an RL champion the §5-legal levers that touch the **collision-geometry
control law** are the **collision-penalty reward coefficient** and the **forward-
speed / max-velocity cap**. Iteration 1 probes all three orthogonal questions at
once: (1) collision-penalty weight magnitude vs over-caution; (2) speed-cap
lowering vs collision rate / reaction margin; (3) reward-coefficient tuning as an
OOD-generalization lever.

## Search terms used
1. "collision penalty reward weight magnitude effect collision avoidance vs over-caution reinforcement learning navigation"
2. "lowering maximum forward speed cap reduces collision rate cluttered robot navigation reaction margin"
3. "reward coefficient tuning out-of-distribution density generalization reinforcement learning obstacle avoidance"

## Findings

### Term 1: collision-penalty weight vs over-caution (PPO)
- [Hassani et al. 2025, MDPI J. Mar. Sci. Eng. 13(12):2233] "Navigating the Trade-Offs:
  A Quantitative Analysis of RL Reward Functions for Autonomous Maritime Collision
  Avoidance" — Systematically varying PPO reward weights maps the safety-vs-mission-time
  trade-off. BALANCED weights -> >98% target-reaching success in dynamic multi-obstacle
  scenes; DISPROPORTIONATE obstacle-proximity penalty -> overly cautious behavior, success
  collapses to **22%** (boundary violations / mission failure). Confirms an interior
  optimum: too-high penalty is as bad as too-low. URL: https://www.mdpi.com/2077-1312/13/12/2233
  (preprint: https://www.preprints.org/manuscript/202510.2185)
- [general synthesis across results] Adding a *small* collision penalty (e.g. +0.1)
  can cut collision rate ~50% while keeping a navigable policy — i.e. the marginal
  effect of penalty magnitude is large at the low end and reverses (over-caution) at
  the high end. Penalty shape matters too (exponential-with-negative-exponent, range
  param beta controls how close the agent gets before the penalty bites).
- [USV/COLREG 2020] "COLREG-Compliant Collision Avoidance ... DRL" — same family,
  penalty-weight tuning governs conservativeness. URL: https://arxiv.org/pdf/2006.09540

### Term 2: lowering the forward-speed cap vs collision rate / reaction margin
- [neuromorphic motion-vision, arXiv 2102.08417] "Finding the Gap: Neuromorphic Motion
  Vision in Cluttered Environments" — agents (and insects) DECREASE velocity in dense
  clutter; lower speed raises time-of-flight => more reaction time to turn away =>
  lower collision probability; simulated robot's minimum wall distance INCREASED at
  lower velocity. URL: https://arxiv.org/pdf/2102.08417
- [reactive agile nav, arXiv 2409.11962] "Reactive Collision Avoidance for Safe Agile
  Navigation" — higher speed demands stronger/larger control action and shorter
  reaction time; above a safety speed limit the turn angle/reaction time is insufficient
  to avoid obstacles. Directly supports lowering the max-velocity cap to enlarge the
  reaction margin in clutter. URL: https://arxiv.org/html/2409.11962v3
- Interpretation: this is the RL-side analog of exactly what the B1 expert LACKED
  (clutter-coupled braking). An RL champion already brakes/slows; lowering its cap (or
  raising the penalty that induces slowing) trades in-distribution speed for OOD margin.

### Term 3: reward-coefficient tuning as an OOD-generalization lever
- [Nature Sci. Reports 2025, s41598-025-27702-6] "Reward design and hyperparameter
  tuning for generalizable deep RL agents in autonomous racing" — couples reward-structure
  design WITH hyperparameter tuning (batch 128, lr 3e-4, discount 0.99, entropy 0.01) to
  get a PPO agent that GENERALIZES beyond benchmarks; argues reward shape + hypers jointly
  drive generalization, not optimization hypers alone. (gated; from search summary.)
  URL: https://www.nature.com/articles/s41598-025-27702-6
- [arXiv 2402.05066] "Mobile Robot Exploration Without Maps via OOD Deep RL" — the reward
  CHOICE (squared-throttle sparse reward) is what AVOIDS overfitting on collision-avoidance
  and yields OOD spatial generalization; i.e. reward-coefficient balance is itself the
  OOD-robustness knob. URL: https://arxiv.org/pdf/2402.05066
- [arXiv 2606.27348] "Bridging Performance and Generalization in RL for Agile Flight" —
  frames the train-performance vs OOD-generalization tension that density-sweep eval
  embodies. URL: https://arxiv.org/html/2606.27348

## WebFetch note
WebFetch on the MDPI page, its preprints.org PDF mirror, and the Nature article all
returned HTTP 403 / auth-redirect (same interception batch-1 hit). All findings above
rest on WebSearch result summaries; no fabricated detail beyond what the summaries state.

## Interpretation (1-3 sentences)
For the likely RL-champion case there is solid field support for BOTH §5-legal
collision-geometry knobs: the collision-penalty coefficient has a documented INTERIOR
optimum (balanced ~98% success; over-penalized collapses to ~22% from over-caution),
and lowering the forward-speed cap reliably enlarges the reaction margin / lowers
collision rate in clutter — the exact evasive lever the BC expert lacked. The clear
risk to flag is over-caution (timeout/freezing), so a SINGLE modest step (not an
aggressive penalty) is the right single-knob design.
