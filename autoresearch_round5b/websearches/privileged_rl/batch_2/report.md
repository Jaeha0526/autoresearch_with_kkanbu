# Websearch Report — Stream `privileged_rl`, Batch 2

**Stream**: privileged_rl
**Batch**: 2
**Total iterations**: 3
**Total WebSearch calls**: 9
**Total WebFetch calls**: 3 (1 success, 2 HTTP-403)
**Cap hit**: no (stopped early on ENOUGH at iteration 3)

## Search trace

### Turn 1 — removing timeout/hesitation without raising collisions
**Terms chosen** (and why): batch-1's mechanism is decided; B2 must remove mid-band
TIMEOUTS while keeping the delta=0.16 collision-aversion. Probed the core field
question from three angles (freeze-reduction, collision-vs-progress tradeoff,
freezing-robot/over-caution).
- "RL navigation reduce timeout hesitation freezing reward shaping without increasing collisions" -> [iteration_1.md](iteration_1.md)
  - Key finding: explicit freeze<->crash safe-operating-range exists; potential-based / TTC-force shaping cuts freezing while staying collision-free. [cite: https://arxiv.org/html/2603.06729 ; https://dl.acm.org/doi/abs/10.5555/3545946.3598797]
- "collision avoidance vs progress tradeoff ... conservative policy timeout penalty" -> [iteration_1.md](iteration_1.md)
  - Key finding: a negative collision reward yields a MORE CONSERVATIVE/lower-success policy; a STEP penalty makes collisions "waste time" so the policy avoids them while finishing faster. [cite: https://www.mdpi.com/2077-1312/13/12/2233]
- "robot freezing problem ... time penalty forward progress reward" -> [iteration_1.md](iteration_1.md)
  - Key finding: a per-step SURVIVAL penalty makes the robot pick MAX forward speed / stop lingering (TD3 89-100% success); "freezing rate" = fraction of low-speed timesteps (== B1 stop-fraction). [cite: https://pmc.ncbi.nlm.nih.gov/articles/PMC10610759/]

### Turn 2 — seed-variance (warm-start), entropy, operating-point tuning
**Terms chosen** (and why): cover the other two open questions — warm-start as a
seed-variance reducer (B1's mid-band tax is the seed-variable part) and the
reward-weight frontier — plus the entropy_cost lever for dithering.
- "warm start fine-tuning PPO from pretrained policy reduce seed variance reproducibility" -> [iteration_2.md](iteration_2.md)
  - Key finding: seed variance is large (curves "not in the same distribution"); warm-start anchors PPO near the source regime AND imports its behavior (-> guard against re-importing B0's collisions). [cite: https://arxiv.org/pdf/1708.04133 ; https://arxiv.org/pdf/2412.07762]
- "entropy coefficient PPO indecision dithering commitment stop-and-go navigation" -> [iteration_2.md](iteration_2.md)
  - Key finding: too-high entropy MISLEADS optimization / sustains dithering -> a MILD entropy_cost reduction (from 0.0112) targets stop-and-go, but over-reduction harms collision-aversion's exploration. [cite: https://arxiv.org/pdf/2506.05615 ; https://www.sciencedirect.com/science/article/abs/pii/S0952197624005591]
- "tuning reward weights Pareto frontier collision penalty step penalty navigation success rate" -> [iteration_2.md](iteration_2.md)
  - Key finding: collision and time penalties sit on a coupled Pareto frontier; the operating point is SELECTED by penalty weights; clearance-graded (LiDAR-decay) penalties bite only near obstacles. [cite: https://arxiv.org/pdf/1909.12967 ; https://arxiv.org/pdf/2403.01450]

### Turn 3 — theoretical de-risking + checkpoint selection + legged practice
**Terms chosen** (and why): find the guarantee that a stronger progress reward
need NOT re-open collisions (policy invariance), validate the cheapest lever
(best-vs-final checkpoint, motivated by reward _|_ composite), and ground legged
progress/anti-stuck reward practice.
- "potential-based reward shaping policy invariance theorem ... progress reward does not change optimal policy" -> [iteration_3.md](iteration_3.md)
  - Key finding: Ng-Harada-Russell 1999 — a potential-based progress reward F=γΦ(s')−Φ(s) provably leaves the optimal policy (and the collision-vs-success optimum) UNCHANGED. [cite: https://www.teach.cs.toronto.edu/~csc2542h/fall/material/csc2542f16_reward_shaping.pdf ; https://arxiv.org/pdf/2502.01307]
- "checkpoint selection RL training reward does not track evaluation success best checkpoint" -> [iteration_3.md](iteration_3.md)
  - Key finding: final-checkpoint "no guarantee"; reward is noisy and decouples from eval — pick checkpoints on hard-case success (UGCS), not peak reward. [cite: https://milvus.io/ai-quick-reference/how-do-you-evaluate-the-performance-of-a-reinforcement-learning-agent ; https://arxiv.org/html/2511.09864v1]
- "legged quadruped navigation reward forward progress weight prevent stuck timeout" -> [iteration_3.md](iteration_3.md)
  - Key finding: legged nav uses forward-progress + clearance-aware rewards and tracks base-displacement to detect no-progress/stuck. [cite: https://arxiv.org/pdf/2603.09460 ; https://www.nature.com/articles/s41598-025-34956-7]

## Citations summary
- [Ng, Harada, Russell 1999] "Policy Invariance Under Reward Transformations" — https://www.teach.cs.toronto.edu/~csc2542h/fall/material/csc2542f16_reward_shaping.pdf — iteration_3
- [2025] "Improving the Effectiveness of Potential-Based Reward Shaping in RL" — https://arxiv.org/pdf/2502.01307 — iteration_3
- [2025] "Action-Dependent Optimality-Preserving Reward Shaping" — https://arxiv.org/pdf/2505.12611 — iteration_3
- [2023] "End-to-End Autonomous Navigation with a Survival Penalty Function" (PMC10610759) — https://pmc.ncbi.nlm.nih.gov/articles/PMC10610759/ — iteration_1 (WebFetch success)
- [2026] "Don't Freeze, Don't Crash: Extending the Safe Operating Range of Neural Navigation in Dense Crowds" — https://arxiv.org/html/2603.06729 — iteration_1
- [2023] "Mitigating Imminent Collision for Multi-robot Navigation: TTC-force Reward Shaping" — https://dl.acm.org/doi/abs/10.5555/3545946.3598797 — iteration_1
- [2021] "Human-Aware Robot Navigation via RL with HER and Curriculum" — https://arxiv.org/pdf/2110.04564 — iteration_1
- [2020] "On Reward Shaping for Mobile Robot Navigation (RL+SLAM)" — https://arxiv.org/abs/2002.04109 — iteration_1
- [2025] "Navigating the Trade-Offs: RL Reward Functions for Maritime Collision Avoidance" (MDPI JMSE 13(12):2233) — https://www.mdpi.com/2077-1312/13/12/2233 — iteration_1/2 (full text 403)
- [2025] "Improving Collision-Free Success Rate ... Two-Stage Training With Collision Prediction" — https://arxiv.org/html/2502.13498 — iteration_1
- [2018] "Getting Robots Unfrozen and Unlost in Dense Pedestrian Crowds" — https://arxiv.org/pdf/1810.00352 — iteration_1
- [Henderson/Islam 2017] "Reproducibility of Benchmarked Deep RL Tasks for Continuous Control" — https://arxiv.org/pdf/1708.04133 — iteration_2
- [2024] "Efficient Online RL Fine-Tuning Need Not Retain Offline Data" — https://arxiv.org/pdf/2412.07762 — iteration_2
- [2025] "When Maximum Entropy Misleads Policy Optimization" — https://arxiv.org/pdf/2506.05615 — iteration_2
- [2024] "Entropy adjustment by interpolation for exploration in PPO" — https://www.sciencedirect.com/science/article/abs/pii/S0952197624005591 — iteration_2
- [2019] "Anti-Jerk On-Ramp Merging Using DRL" (Pareto penalty-weight front) — https://arxiv.org/pdf/1909.12967 — iteration_2
- [2024] "Collision-Free Robot Navigation in Crowded Environments using Learning-based Convex MPC" (clearance-decay penalty) — https://arxiv.org/pdf/2403.01450 — iteration_2
- [DQN 2013 / Milvus] RL eval noise & reward-vs-performance decoupling — https://milvus.io/ai-quick-reference/how-do-you-evaluate-the-performance-of-a-reinforcement-learning-agent — iteration_3
- [2025] "Uncertainty-Guided Checkpoint Selection (UGCS)" — https://arxiv.org/html/2511.09864v1 — iteration_3
- [2025] "SEA-Nav: Safe and Agile Quadruped Navigation in Cluttered Environments" — https://arxiv.org/pdf/2603.09460 — iteration_3
- [2025] "Adaptive motion planning for legged robots ... deep RL" (stuck-detection via base displacement) — https://www.nature.com/articles/s41598-025-34956-7 — iteration_3

## Dead ends
- MDPI maritime full text (https://www.mdpi.com/2077-1312/13/12/2233) and its preprints.org mirror (https://www.preprints.org/manuscript/202510.2185/v1/download) both returned HTTP 403 to WebFetch — could not extract concrete reward-weight magnitudes; relied on consistent search-snippet finding (collision penalty up => conservative/lower success; weight sweep maps the frontier).
- Crowd/social-navigation freezing papers (Unfreezing the Robot, Don't Freeze Don't Crash) frame the freeze<->crash tradeoff well but their mechanism (dynamic-agent uncertainty explosion / joint collision avoidance) does not transfer to our STATIC forest — borrowed only the framing + freezing-rate metric, not the solution.

## For the brainstormer
- **Strongest, safest lever — potential-based progress shaping.** A goal_progress
  reward written as a potential F=γΦ(s')−Φ(s) (Ng 1999) provably does NOT change
  the optimal policy / collision-vs-success optimum, so it can fight mid-band
  timeouts without re-opening the delta=0.16 collision-aversion. The existing
  `goal_progress=50` is already progress-like; a potential form (or a mild bump)
  is the lowest-risk reward edit.
- **A MILD per-step / timeout penalty IS the intended optimum-shift toward
  commitment** (survival-penalty paper: robot picks max forward speed, stops
  lingering). Unlike PBRS it is NOT policy-invariant — keep it small and
  clearance-gated (fire only in free space, decay near obstacles via LIDAR
  distance) so it does not buy back collisions. Verify against the delta=0.16
  collision metric (tools/failure_mode_rotation_analysis.py).
- **Mild entropy_cost reduction (from 0.0112)** directly targets dithering/stop-
  and-go (B1 stop-fraction 0.005->0.047); but over-reduction harms the exploration
  that produced the collision-aversion — treat as a small, optionally scheduled
  (permitted, non-curriculum) knob, not a large step.
- **Best-vs-final CHECKPOINT selection is a field-validated FREE lever.** Reward
  decouples from eval (final ckpt has "no guarantee"); select the checkpoint /
  seed on hard-density (0.12/0.16) success rather than peak training reward
  (UGCS). Cheapest path to recover part of B1's gap with no retrain.
- **Warm-start from B0 reduces seed variance but imports B0's behavior.** It
  anchors near B0's commit regime (tightening the 84.33–89.17 spread) — but the
  literature confirms it transfers the source policy, so it WILL tend to re-import
  B0's delta=0.16 collisions unless guarded/measured. Higher-risk than the reward/
  checkpoint levers; pair with an explicit collision-aversion re-verification.
- **Caution-preserving tricks worth borrowing:** target only IMMINENT collisions
  (TTC-force) and clearance-graded penalties, so the commitment push never
  penalizes the careful slow-downs that win delta=0.16.
