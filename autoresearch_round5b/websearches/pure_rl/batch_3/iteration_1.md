# Iteration 1 — Stream `pure_rl`, Batch 3

## Search rationale
Batch-3 lever (a) is anticipatory/TTC braking that EXTENDS the fixed ~1.1m reactive horizon B2's mechanism analysis pinned as the binding constraint at d0.16. Batch_2 already established TTC reward shaping EXISTS (Tfresh) but did NOT pin the specific point that matters here: does a horizon that SCALES with speed (TTC = clearance/v_fwd) or a predicted-future-occupancy term actually brake EARLIER and convert the late-trigger collisions a fixed distance gate cannot? These three terms probe (1) speed-scaled TTC braking, (2) predicted future occupancy / anticipation horizon, (3) the head-to-head predictive-vs-reactive question at high obstacle density.

## Search terms used
1. "time-to-collision reward shaping reinforcement learning speed-scaled braking distance dense obstacle navigation"
2. "predicted future occupancy anticipatory collision avoidance reinforcement learning reaction horizon cluttered environment"
3. "predictive versus reactive collision avoidance high obstacle density robot navigation reinforcement learning"

## Findings

### Term 1: TTC reward shaping / speed-scaled braking
- [Tang et al., AAMAS 2023] "Mitigating Imminent Collision for Multi-robot Navigation: A TTC-force Reward Shaping (Tfresh)" — **decisive transferable point:** "Expected collision TIME performs better than distance-to-obstacle in representing collision risk, as it takes both distance-to-obstacle AND relative velocity into account." Directly supports replacing B2's fixed distance gate with a TTC criterion (which auto-scales braking onset with speed). URL: https://dl.acm.org/doi/abs/10.5555/3545946.3598797
- [arXiv 2203.10229] "RL Distributed Multi-Robot Nav with Reciprocal Velocity Obstacle Shaped Rewards" — velocity-obstacle (VO) shaped rewards encode the speed-direction cone of future collision, a velocity-aware (not distance-only) shaping family. URL: https://arxiv.org/pdf/2203.10229
- [Nature Sci Rep 2025] "Reward design ... generalizable DRL racing" (also seen batch_2) — collision severity scales with speed; varying reward weights maps the safety/mission-time trade. URL: https://www.nature.com/articles/s41598-025-27702-6

### Term 2: predicted future occupancy / anticipation horizon
- [ScienceDirect S2210970624000234] "Deep RL with PREDICTIVE AUXILIARY TASK for autonomous train collision avoidance" — an auxiliary FUTURE-PREDICTION head added to the RL agent for anticipatory avoidance. (Paywalled, 403 on fetch — title/abstract only.) Bridges lever (a) reward-horizon and lever (b) perception/prediction head. URL: https://www.sciencedirect.com/science/article/abs/pii/S2210970624000234
- [arXiv 2508.07941] "DRL with ANTICIPATORY REWARD in LSTM for Collision Avoidance of Mobile Robots" — LSTM predicts next positions; reward is dynamically modulated by ANTICIPATED collision risk, enabling avoidance "sooner than purely distance-based reactive methods"; reports "significant decrease of the collisions number" + stability improvement (DQN, 1 Hz). Confirms anticipation -> earlier braking -> fewer collisions (fetch verified). URL: https://arxiv.org/abs/2508.07941
- [MDPI Electronics 14/22/4446] "Predictive Risk-Aware RL Using Safety Potential" (seen batch_2) — Safety Potential = short-horizon, time-weighted path-overlap FORECAST as a dense reward-shaping term; "variable-horizon anticipation -> more cautious/adaptive behavior." URL: https://www.mdpi.com/2079-9292/14/22/4446
- [arXiv 2108.10585] "Learning Spatiotemporal Occupancy Grid Maps" — predicted-occupancy representation route. URL: https://arxiv.org/pdf/2108.10585

### Term 3: predictive vs reactive at high obstacle density
- [arXiv 2010.14838] "Dynamically Feasible DRL Policy for Robot Nav in Dense Mobile Crowds" — **directly on the round thesis:** a hybrid that SWITCHES policies by obstacle density "exhibits oscillatory and jerky motions in dense scenarios since the 2-D LIDAR only senses PROXIMITY data and FAILS TO SENSE more complex interactions" — i.e. proximity-only reactive sensing is the documented failure mode at high density; richer (anticipatory) sensing is the prescribed fix. URL: https://arxiv.org/pdf/2010.14838
- [ScienceDirect S2213846324002359] "DRL PROACTIVE dynamic obstacle avoidance for safe HRC" — advocates the shift from reactive to PROACTIVE planning for safety-critical density. URL: https://www.sciencedirect.com/science/article/pii/S2213846324002359
- [arXiv 2409.11962] "Reactive Collision Avoidance for Safe Agile Navigation" — reactive baseline reference. URL: https://arxiv.org/html/2409.11962v1

## Interpretation (1-3 sentences)
Two independent lines (Tfresh TTC-force; LSTM anticipatory reward) confirm the load-bearing claim for lever (a): a TTC / predicted-occupancy criterion brakes EARLIER than a distance gate precisely because it folds relative velocity into the trigger, auto-scaling onset clearance with speed — exactly the fixed-horizon defect B2 isolated. Independently, the dense-crowd literature (2010.14838) corroborates the round thesis that proximity-only reactive sensing fails at high density and richer anticipatory sensing is the fix, and a "predictive auxiliary task" head surfaces as a bridge to lever (b).
