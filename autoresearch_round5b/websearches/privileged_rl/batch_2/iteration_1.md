# Iteration 1 — Stream `privileged_rl`, Batch 2

## Search rationale
The batch-1 mechanism is decided (collision->timeout caution dial); the batch-2
champion path is to remove mid-band TIMEOUTS while keeping the delta=0.16
collision-aversion (`summary_so_far.md`). My first turn targets the core field
question directly: how RL navigation reduces timeout/hesitation/"freezing"
WITHOUT raising collisions, and what reward terms (per-step/time/survival penalty,
forward-progress reward) move the collision<->timeout operating point. Three angles:
(1) general freeze-vs-crash reduction, (2) the collision-vs-progress reward
tradeoff explicitly, (3) the "freezing robot" / overly-cautious framing.

## Search terms used
1. "reinforcement learning robot navigation reduce timeout hesitation freezing reward shaping without increasing collisions"
2. "collision avoidance vs progress tradeoff reward shaping deep RL navigation conservative policy timeout penalty"
3. "robot freezing problem navigation overly cautious policy time penalty forward progress reward"

## Findings

### Term 1: "...reduce timeout hesitation freezing reward shaping without increasing collisions"
- [2026] "Don't Freeze, Don't Crash: Extending the Safe Operating Range of Neural Navigation in Dense Crowds" — frames an explicit freeze<->crash safe-operating-range and uses potential-based density-adaptive reward shaping to keep collision-free performance while cutting freezing rate. URL: https://arxiv.org/html/2603.06729
- [2023] "Mitigating Imminent Collision for Multi-robot Navigation: A TTC-force Reward Shaping Approach" — time-to-collision-force shaping that targets only IMMINENT collisions, leaving free-space commitment unpenalized. URL: https://dl.acm.org/doi/abs/10.5555/3545946.3598797
- [2021] "Human-Aware Robot Navigation via RL with HER and Curriculum" — relabel timeout trajectories (HER) so the agent learns from non-collision failures. URL: https://arxiv.org/pdf/2110.04564
- [2020] "On Reward Shaping for Mobile Robot Navigation (RL + SLAM)" — potential-based shaping baseline. URL: https://arxiv.org/abs/2002.04109

### Term 2: "collision avoidance vs progress tradeoff ... conservative policy timeout penalty"
- [2025] "Navigating the Trade-Offs: A Quantitative Analysis of RL Reward Functions for Autonomous Maritime Collision Avoidance" (MDPI JMSE 13(12):2233) — systematically VARYING reward weights under PPO quantitatively maps the collision-safety vs mission-time frontier; a negative collision reward yields a MORE CONSERVATIVE policy / lower success — the exact collision<->timeout coupling we see. (Full-text 403'd; key finding from abstract/snippet.) URL: https://www.mdpi.com/2077-1312/13/12/2233
- [2025] "Improving Collision-Free Success Rate ... Two-Stage Training With Collision Prediction" — separate a collision-prediction signal so success rises without over-penalizing forward motion. URL: https://arxiv.org/html/2502.13498
- Snippet insight: "collisions slow progress -> lower reward via a STEP PENALTY; policy learns to avoid them to finish efficiently" — a per-step penalty can co-incentivize BOTH speed and collision-avoidance if collisions waste time.

### Term 3: "robot freezing problem ... time penalty forward progress reward"
- [2023] "End-to-End Autonomous Navigation Based on DRL with a Survival Penalty Function" (PMC10610759) — per-step SURVIVAL (time) penalty; discourages lingering, robot picks MAX forward speed; TD3 89-100% success across scenarios. Offsets collision risk via episode-concatenation rather than a bigger collision penalty. URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC10610759/
- [2010/2018] "Unfreezing the Robot / Getting Robots Unfrozen in Dense Crowds" — canonical freezing-robot framing; freezing arises from over-conservative uncertainty, not from goal pursuit. URL: https://arxiv.org/pdf/1810.00352
- "Freezing Rate" metric = fraction of timesteps below a low-speed threshold — directly mirrors B1's stop-fraction (0.005->0.047) diagnostic.

## Deepened (WebFetch)
- **Survival-penalty paper (PMC10610759)**: per-step negative reward "encourages reaching the goal as quickly as possible"; empirically the robot "consistently selected maximum forward speed initially rather than conservative approaches that would accumulate smaller penalties" — i.e., a per-step/time penalty DIRECTLY removes hesitation. Magnitudes: per-step base penalties ~ -0.5..-3.0 (distance/orientation-shaped), terminal +5 success / -10 collision. They prevented the time-penalty from inducing collision-prone shortcuts via episode-concatenation (linking a collision episode to the next success to raise cumulative cost) — a caution-preserving guard.
- **MDPI maritime**: full text 403 Forbidden (retry via preprints.org mirror noted for iter 2).

## Interpretation
A mild per-step / survival / timeout penalty is the field-standard, low-risk lever
to convert hesitation into commitment and is exactly aligned with B1's diagnosis
(shaped reward barely penalizes timeout -> equal-reward seeds differ in hesitancy).
The live RISK is the known coupling: a naive time/progress push can re-open
collisions (the maritime weight-sweep result), so the lever must be MILD and the
delta=0.16 collision-aversion explicitly re-verified. Two caution-preserving tricks
surfaced: target only IMMINENT collisions (TTC-force) and episode-concatenation.
