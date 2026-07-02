# Iteration 1 — Stream `d10`, Batch 2

## kkanbu's request
(verbatim) "Run these three, in priority order. First: "time-to-collision reward shaping reinforcement learning navigation" — the B1 mechanism is explicitly a TTC/closing-speed failure (charges through single obstacles at +68% closing speed, braking-gain slope collapsing for d<2.5m), so TTC-penalty formulations are the most direct literature match for the knob I want to sweep. Second: "potential-based reward shaping policy invariance Ng 1999 safety distance" — this matters more to me than the avoidance term itself, because my whole worry is repeating the B1 window-slide. If the shaping term is potential-based it's provably policy-invariant in the optimum, which gives me a principled reason to expect a genuine braking-law fix rather than another coverage-window shift that just spends a different density. Third: "LIDAR range-conditioned collision avoidance reward scalar weight quadruped" — I need the typical weight magnitude and the exact range-gating (closest-beam distance vs. relative velocity) so the single swept knob is well-specified and the everything-else-fixed control holds.

What I'd ask you to surface specifically: (a) whether the standard form penalizes closing velocity gated on short range or penalizes inverse-TTC directly, and (b) reported scalar weights so I can pick a sweep that's strong enough to bend the 0.5-1.0m saturation band without globally over-braking and killing nominal speed. I'm not ready to say ENOUGH — I have the mechanism nailed but not the literature grounding for whether this term stays policy-invariant, and that invariance question is the thing my falsifier turns on."

## Search terms used
1. "time-to-collision reward shaping reinforcement learning navigation"
2. "potential-based reward shaping policy invariance Ng 1999 safety distance"
3. "LIDAR range-conditioned collision avoidance reward scalar weight quadruped reinforcement learning"

## Findings

### Term 1: "time-to-collision reward shaping reinforcement learning navigation"
- [Zhu et al. AAMAS 2023] "Mitigating Imminent Collision for Multi-robot Navigation: A TTC-force Reward Shaping Approach" (Tfresh) — quantifies per-neighbor collision risk via a time-to-collision force and shapes the PPO reward with it; reports that **expected collision time outperforms distance-to-obstacle as a risk representation**. Most direct literature match for a closing-speed / inverse-TTC penalty knob. URL: https://dl.acm.org/doi/abs/10.5555/3545946.3598797
- [2024] "RUMOR: RL for Understanding a Model of the Real World for Navigation in Dynamic Environments" — TTC-style risk in dynamic-obstacle navigation. URL: https://arxiv.org/pdf/2404.16672
- [MDPI JMSE 2025] "Navigating the Trade-Offs: A Quantitative Analysis of RL Reward Functions for Autonomous Maritime Collision Avoidance" — directly studies the fast-arrival vs collision-avoidance reward TENSION (the exact lift-vs-giveback tradeoff d10 cares about). URL: https://www.mdpi.com/2077-1312/13/12/2233
- [2024] "Robot Navigation with Entity-Based Collision Avoidance using Deep RL" — per-entity avoidance shaping. URL: https://arxiv.org/html/2408.14183v1
- [2022] "RL Distributed Multi-Robot Navigation" — collision-risk reward shaping baseline. URL: https://arxiv.org/pdf/2203.10229

### Term 2: "potential-based reward shaping policy invariance Ng 1999 safety distance"
- [Ng, Harada, Russell 1999, ICML] "Policy Invariance Under Reward Transformations: Theory and Application to Reward Shaping" — the foundational PBRS theorem: shaping of form **F = γ·Φ(s') − Φ(s)** leaves the optimal-policy set UNCHANGED in infinite-horizon / absorbing-state MDPs; gives distance-based and subgoal-based potential constructions. This is the policy-invariance guarantee kkanbu's falsifier turns on. URL: https://www.semanticscholar.org/paper/Policy-Invariance-Under-Reward-Transformations:-and-Ng-Harada/94066dc12fe31e96af7557838159bde598cb4f10
- [2025] "Improving the Effectiveness of Potential-Based Reward Shaping in RL" — practical PBRS guidance. URL: https://arxiv.org/html/2502.01307v1
- [2024] "Potential-Based Intrinsic Motivation: Preserving Optimality With Complex, Non-Markovian Shaping Rewards" — extends optimality-preservation beyond simple state potentials. URL: https://arxiv.org/pdf/2410.12197
- [2025] "Action-Dependent Optimality-Preserving Reward Shaping" — optimality-preserving shaping that can depend on actions (relevant since a closing-speed penalty is action/velocity-dependent, not pure state-potential). URL: https://arxiv.org/pdf/2505.12611
- [Wiewiora 2003] "Potential-Based Shaping and Q-Value Initialization are Equivalent" — interpretive note. URL: https://arxiv.org/pdf/1106.5267

### Term 3: "LIDAR range-conditioned collision avoidance reward scalar weight quadruped reinforcement learning"
- [Kim et al., Frontiers Neurorobotics 2023] "Velocity range-based reward shaping technique for effective map-less navigation with LiDAR sensor and deep RL" — **the closest structural match**: a reward-shaping term gated on velocity range with a LiDAR sensor for map-less navigation. Exactly the "penalize velocity conditioned on range" family d10 wants. URL: https://www.frontiersin.org/journals/neurorobotics/articles/10.3389/fnbot.2023.1210442/full
- [MDPI Robotics 2021] "A Collision Avoidance Method Based on Deep RL" — gives a concrete range-gated reward form r_t = r̄ − c̄·[min(s_{t+1}) < d] − 2^(d̄ − m_d): a **conditional penalty triggered when minimum LiDAR distance falls below a threshold**, plus a smooth distance term. Shows the short-range gating structure and scalar-weight placement. URL: https://www.mdpi.com/2218-6581/10/2/73
- [2023] "The Impact of LiDAR Configuration on Goal-Based Navigation within a Deep RL Framework" — LiDAR-beam config vs navigation reward. URL: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10747335/
- [2020] "Realtime Collision Avoidance for Mobile Robots in Dense Crowds using Implicit Multi-sensor Fusion and Deep RL" — dense-clutter avoidance reward, range+velocity weighting. URL: https://arxiv.org/pdf/2004.03089
- Note: no result was *quadruped-specific*; the range-conditioned reward forms are platform-agnostic (drones, vessels, wheeled), applicable to the Go1 LIDAR setup.

## Interpretation (1-3 sentences)
The literature cleanly splits into the three pieces kkanbu asked for: (1) TTC/closing-speed risk reward (Tfresh) is the direct closing-speed-commitment penalty and reports TTC > distance for risk; (2) Ng-1999 PBRS gives the policy-invariance guarantee that distinguishes a genuine braking-law fix from another window-slide, with action-dependent variants needed because a closing-speed penalty is velocity-dependent; (3) range-gated LiDAR reward forms (Frontiers velocity-range shaping; MDPI threshold-gated penalty) supply the concrete short-range-gating structure and scalar-weight placement for a single swept knob. Remaining gap kkanbu flagged: exact scalar-weight magnitudes and whether to gate on closest-beam-distance vs relative-velocity — next turn should pin these.
