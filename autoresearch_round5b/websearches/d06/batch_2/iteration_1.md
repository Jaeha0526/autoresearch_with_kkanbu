# Iteration 1 — Stream `d06`, Batch 2

## Search rationale
The decisive B1 mechanism is that d06 has the perception (density-invariant
PointNet, +8pp @ delta=0.16) but lacks BRAKING -- its "fast no-brake" control law
breaks the mid-band. The top batch-2 lever (b) is to add a §5-legal, constant-weight
reward reshaping that induces slowdown/braking in clutter. I searched the three
canonical formulations the task framing named: (1) velocity-dependent collision
penalty, (2) clearance-margin reward, (3) time-to-collision (TTC) reward shaping --
to find concrete reward-term forms and evidence each induces braking without a curriculum.

## Search terms used
1. "velocity-dependent collision penalty reward shaping reinforcement learning robot navigation braking in clutter"
2. "clearance margin reward shaping obstacle avoidance deep reinforcement learning speed reduction dense obstacles"
3. "time-to-collision reward shaping safe reinforcement learning navigation slow down near obstacles"

## Findings

### Term 1: velocity-dependent collision penalty
- [Han 2022] "RL Distributed Multi-Robot Nav with Reciprocal Velocity-Obstacle Shaped Rewards" — RVO-shaped reward encodes relative velocity into the avoidance term; velocity-aware penalties improve avoidance. URL: https://arxiv.org/abs/2203.10229
- [AAMAS 2023] "Mitigating Imminent Collision: a TTC-force Reward Shaping Approach (Tfresh)" — uses time-to-collision FORCE to quantify imminent-collision risk and shape reward so the policy adaptively chooses braking/avoidance actions. URL: https://dl.acm.org/doi/abs/10.5555/3545946.3598797
- General finding (multiple): "Expected collision TIME performs better than distance-to-obstacle for collision risk because it accounts for both distance AND relative velocity" — argues a velocity-coupled penalty beats a pure distance penalty. (d06-relevant: a velocity*proximity term penalizes speed-in-clutter directly.)

### Term 2: clearance-margin reward / speed-clearance trade-off
- [Preprints 2025] "Quantitative Analysis of RL Reward Functions" — directly maps the SPEED-vs-CLEARANCE trade-off via reward weights: high obstacle-avoidance weight -> larger min-clearance + MORE CAUTIOUS (slower) policy; low weight -> faster, tighter. Reports an inverse speed/clearance relation (e.g. ~1.4 m/s at tight clearance vs ~0.68 m/s at large clearance). URL: https://www.preprints.org/manuscript/202510.2185/v1/download
- [arXiv 2003.12863] "Obstacle Avoidance and Navigation Utilizing RL with Reward Shaping" — quadratic reward on minimum distance balances avoidance vs action exploration. URL: https://arxiv.org/abs/2003.12863
- Finding: "quadratic reward functions based on minimum distance better balance obstacle avoidance against action exploration" -- a clearance-margin term form.

### Term 3: time-to-collision / safety-potential braking
- [MDPI Electronics 2025] "Predictive Risk-Aware RL for AVs Using Safety Potential" — safety-potential-shaped policies "initiate braking EARLIER and with GREATER magnitude before hazards materialize," with smoother control; fewer collisions and reduced obstacle proximity at only MARGINAL travel-time increase. URL: https://www.mdpi.com/2079-9292/14/22/4446 (fetch 403'd; finding from search abstract)
- [Frontiers Neurorobotics 2023] "Velocity range-based reward shaping for map-less LiDAR DRL nav" — CONTRA-example: its velocity-range table REWARDS higher speed (+0.1 for 70-100%) and penalizes slowness; constant across all 5000 episodes (no curriculum). Confirms velocity-binned reward shaping is a real, curriculum-free lever -- but the SIGN must be INVERTED for d06 (d06 is already too fast; it needs speed PENALIZED near obstacles). URL: https://www.frontiersin.org/journals/neurorobotics/articles/10.3389/fnbot.2023.1210442/full

## Interpretation (1-3 sentences)
The braking lever is well-supported and §5-compatible: a TTC- or
clearance-coupled, VELOCITY-DEPENDENT collision penalty (penalize proximity*speed)
is the canonical curriculum-free reward form that "initiates braking earlier" and
trades a marginal travel-time (timeout) increase for fewer collisions -- exactly
the mid-band recovery d06 needs. Critically, the Frontiers paper shows the SIGN is
decisive: a velocity-binned term can push EITHER way, so d06 must reward
slowdown-in-clutter (the inverse of that paper). Next: best-checkpoint selection in
PPO (free lever a), and whether braking composes with a density-invariant head.
