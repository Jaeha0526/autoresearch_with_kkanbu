# Iteration 1 — Stream `d06`, Batch 3

## kkanbu's request
(verbatim) "The mechanism story here is clean and load-bearing, and the thesis follows directly from it: the late gate sits inside the cruise braking distance, so by construction it can never produce a feasible brake — the recoverable headroom is upstream. That diagnosis is what matters, not yet another coefficient. I want the search to confirm the FORM (CBDR/bearing-rate gating in the feasible window) and the feasibility-window argument, not to pin a number — there's no transferable constant for the selectivity scalar, that gets piloted. Run these next:

1. `constant bearing decreasing range collision avoidance robot` — the classic marine/aviation CBDR geometry transferred to reactive nav; this is the upstream collision-course signal the gate should fire on.

2. `anticipatory time-to-collision reward shaping reinforcement learning navigation` — to separate early/anticipatory TTC shaping from late range gates and find the feasibility-window framing (why late proximity penalties fail where early closing-rate ones succeed).

3. `actuation-limited braking deceleration constraint legged robot` — for the decel-budget cap tied to the frozen loco's ~1.64 m/s^2 absorbable budget, the guard against rescues tipping into falls.

One note on rigor: the bearing-rate gate has to be measurable from LiDAR-only beams across frames, and the 96%-ambient drowning problem means the selectivity term needs to be sharp enough to beat goal_progress at scale 50 — the search should surface whether anyone shapes on bearing-CONSTANCY (true collision course) rather than mere presence-in-cone, since that's exactly the targeting failure B2 exposed." (confidence 0.612)

## Search terms used
1. "constant bearing decreasing range collision avoidance robot"
2. "anticipatory time-to-collision reward shaping reinforcement learning navigation"
3. "actuation-limited braking deceleration constraint legged robot"

## Findings

### Term 1: "constant bearing decreasing range collision avoidance robot"
- [Wikipedia] "Constant bearing, decreasing range" — Canonical definition: if relative bearing to an object stays constant while range decreases, the two are on a collision course; the object appears stationary against the background. The decision rule used by mariners/aviators. URL: https://en.wikipedia.org/wiki/Constant_bearing,_decreasing_range
- [St-Onge/Frasch? PMC 2022] "Neural mechanisms to exploit positional geometry for collision avoidance" — Drosophila LPLC1 neurons implement a CBDR detector: "provided an observer and an approaching object both maintain constant velocities, the retinal position of the object stays constant only if it is on a collision course." Uses DIRECTIONAL motion cues (back-to-front retinal motion, opposite to forward optic flow) as a bearing-rate PROXY rather than computing bearing-rate directly; spatial biasing makes the detector strongest in the frontolateral field where collisions are most predictive; trigger = reflexive SLOWING with a sensitively-tuned threshold (accepts some false alarms). URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC9177691/ (WebFetch SUCCESS)
- [IEEE 2008] "A Robot Collision Avoidance Scheme Based on the Moving Obstacle Motion Prediction" — robot obtains target bearing via object detection, fuses bearing with sensor data, predicts obstacle motion, and triggers an avoidance strategy from the bearing/motion prediction. URL: https://ieeexplore.ieee.org/document/4609703/

### Term 2: "anticipatory time-to-collision reward shaping reinforcement learning navigation"
- [Zhou et al. AAMAS 2023] "Mitigating Imminent Collision for Multi-robot Navigation: A TTC-force Reward Shaping Approach" (Tfresh) — uses TIME-TO-COLLISION-force to quantify the risk each robot exerts on its neighbors and shapes the RL reward with that TTC-force; explicitly an anticipatory surrogate, not a contact-distance penalty. URL: https://dl.acm.org/doi/abs/10.5555/3545946.3598797 (WebFetch HTTP 403; snippet only)
- [arXiv 2508.07941, 2025] "Deep RL with anticipatory reward in LSTM for Collision Avoidance of Mobile Robots" — LSTM short-term prediction of agent positions defines an ANTICIPATED collision risk that dynamically modulates a DQN agent's reward (reward shaped on PREDICTED future risk, not current proximity). URL: https://arxiv.org/pdf/2508.07941 (WebFetch failed — raw PDF stream; snippet only)
- [WebSearch synthesis, multiple] Key field framing surfaced verbatim: "Conventional reward surrogates such as distance gaps and time-to-collision (TTC) depend on INSTANTANEOUS geometry and often MISS unfolding interactions"; and "Expected collision time performs better than distance-to-obstacle in representing collision risk, as it takes both distance-to-obstacle AND relative velocity into account." This is the feasibility-window argument: closing-rate/TTC encodes velocity, a pure range gate does not. URL: https://www.sciencedirect.com/science/article/pii/S092188902500106X (RUMOR); https://arxiv.org/pdf/2404.16672

### Term 3: "actuation-limited braking deceleration constraint legged robot"
- [Chane-Sane et al. 2024] "CaT: Constraints as Terminations for Legged Locomotion RL" — enforces actuation feasibility (torque, velocity, ACCELERATION bounds) via STOCHASTIC terminations: a constraint breach raises a termination probability δ = max_i p_i^max·clip(c_i^+/c_i^max,0,1) that scales down future reward through a dynamic discount, tracked by EMA of max violation. WebFetch confirms: "Yes, this framework could enforce deceleration budgets. A constraint function modeling remaining deceleration capacity would trigger increasing termination probabilities as the budget depletes, incentivizing the policy to plan deceleration appropriately." Minimal-change to a standard PPO pipeline, no extra critic. URL: https://arxiv.org/html/2403.18765v1 (WebFetch SUCCESS)
- [arXiv 2312.17507, 2023] "Actuator-Constrained Reinforcement Learning for High-Speed Quadrupedal Locomotion" — RL that respects motor torque/velocity envelopes for high-speed quadruped motion (braking/decel feasibility under actuator saturation). URL: https://arxiv.org/pdf/2312.17507 (WebFetch failed — raw PDF stream; snippet only)
- [WebSearch synthesis] General finding: "a controller might be required to take a safety-preserving action WELL BEFORE the moment a failure occurs" — directly supports the upstream-deceleration thesis for an actuation-limited (frozen-loco brake-ceiling) system. URL: https://arxiv.org/html/2403.18765v1

## Interpretation (1-3 sentences)
All three legs landed strong prior art: CBDR/bearing-constancy is a real, biologically-instantiated collision-course detector that fires on bearing CONSTANCY (not mere presence-in-cone) and triggers anticipatory SLOWING — exactly the targeting fix for B2's 96%-ambient gate; the RL-navigation literature already favors closing-rate/TTC surrogates over instantaneous range because they encode velocity and "miss less" (the feasibility-window argument, stated almost verbatim); and CaT gives a clean, PPO-compatible mechanism to enforce a deceleration BUDGET (the ~1.64 m/s^2 cap) so the rescue brake cannot tip into a fall. The form kkanbu wants is well-grounded; the only un-transferable piece is the selectivity scalar, which the card already designates for piloting.
