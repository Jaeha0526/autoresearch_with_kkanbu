# Websearch Report — Stream `d06` (HYBRID), Batch 2

**Stream**: d06
**Batch**: 2
**Total iterations**: 2
**Total WebSearch calls**: 6
**Total WebFetch calls**: 3 (1 ok, 1 HTTP 403, 1 PDF-unextractable)
**Cap hit**: no (stopped at ENOUGH after iter 2)

## Search trace

### Turn 1 — the BRAKING lever (B1 part-7 lever (b))
**Terms chosen** (and why): d06 has the density-invariant PointNet perception
(+8pp @ delta=0.16, confirmed 3/3 seeds) but a "fast no-brake" control law that
breaks the mid-band. Searched the three §5-legal, curriculum-free reward forms the
task framing named, to find concrete term shapes that induce slowdown in clutter:
- velocity-dependent collision penalty
- clearance-margin reward / speed-clearance trade-off
- time-to-collision (TTC) reward shaping

**Search resolution** (full detail: [iteration_1.md](iteration_1.md)):
- Velocity-dependent penalty -> Key finding: "expected collision TIME beats
  distance-to-obstacle for risk because it couples distance AND relative velocity";
  RVO-shaped and TTC-force (Tfresh) rewards induce adaptive braking. [cite:
  https://arxiv.org/abs/2203.10229 ; https://dl.acm.org/doi/abs/10.5555/3545946.3598797]
- Clearance margin -> Key finding: reward weight is a monotone SPEED-vs-CLEARANCE
  dial -- higher avoidance weight -> larger clearance + slower, more cautious policy;
  quadratic min-distance term is a standard clearance form. [cite:
  https://www.preprints.org/manuscript/202510.2185/v1/download ; https://arxiv.org/abs/2003.12863]
- TTC / safety potential -> Key finding: safety-potential-shaped policies "initiate
  braking EARLIER and with GREATER magnitude," fewer collisions at MARGINAL travel-
  time cost. CONTRA-example (Frontiers): velocity-binned reward shaping is a real
  curriculum-free lever but its SIGN is decisive -- that paper REWARDS speed; d06
  needs the INVERSE (penalize speed near obstacles). [cite:
  https://www.mdpi.com/2079-9292/14/22/4446 ;
  https://www.frontiersin.org/journals/neurorobotics/articles/10.3389/fnbot.2023.1210442/full]

### Turn 2 — the FREE lever (checkpoint, B1 part-7 lever (a)) + composition risk
**Terms chosen** (and why): (a) best-checkpoint selection in PPO, the zero-retrain
fix for the seed_1 outlier (eval'd 355M steps past its reward peak); (b) whether a
braking penalty composes with / erodes the density-invariant OOD win, and how
cautious-reward weight interacts with dense-clutter generalization.

**Search resolution** (full detail: [iteration_2.md](iteration_2.md)):
- Checkpoint selection -> Key finding: standard practice is EARLY-STOP-with-patience
  or POST-HOC best-by-eval-return; for already-trained d06, post-hoc best-by-return
  is the fix; WARNING that aggregated TRAIN reward is a misleading proxy in
  non-stationary RL -> prefer best-by-EVAL-return, use train-reward-peak only as a
  cheap proxy verified against eval. [cite: https://arxiv.org/pdf/2511.09864 ;
  https://machinelearningmastery.com/early-stopping-to-avoid-overtraining-neural-network-models/]
- PPO late-training decline -> Key finding: d06's seed_1 reward decline
  (259.7@146M -> 236.2@501M) is a textbook PPO late-training plateau/degradation
  (value mis-estimation), NOT a bug -> fix by checkpoint selection / early stop, not
  retrain. [cite: https://arxiv.org/html/2503.01491v1 ; https://arxiv.org/html/2511.20718v1]
- Speed-penalty x OOD -> Key CALIBRATION finding: in dense clutter, collision+reach
  rewards are hard to balance and "excessive collision penalties cause CONSERVATIVE
  (over-slow) movement"; racing work shows a HEAVY collision penalty can HURT OOD
  generalization. -> add a LIGHT velocity-coupled term, not a big flat collision-
  weight bump. [cite: https://arxiv.org/html/2604.16702 ; https://arxiv.org/html/2604.09499v1 ;
  https://www.preprints.org/manuscript/202510.2185 ; https://arxiv.org/pdf/2603.09460 (SEA-Nav)]

## Citations summary
- [Han 2022] "RL Distributed Multi-Robot Nav with Reciprocal Velocity-Obstacle Shaped Rewards" — https://arxiv.org/abs/2203.10229 — iter 1
- [AAMAS 2023] "Mitigating Imminent Collision: TTC-force Reward Shaping (Tfresh)" — https://dl.acm.org/doi/abs/10.5555/3545946.3598797 — iter 1
- [Preprints 2025] "Quantitative Analysis of RL Reward Functions (maritime collision avoidance)" — https://www.preprints.org/manuscript/202510.2185 — iter 1 & 2
- [arXiv 2003.12863] "Obstacle Avoidance and Navigation Utilizing RL with Reward Shaping" — https://arxiv.org/abs/2003.12863 — iter 1
- [MDPI Electronics 2025] "Predictive Risk-Aware RL for AVs Using Safety Potential" — https://www.mdpi.com/2079-9292/14/22/4446 — iter 1
- [Frontiers Neurorobotics 2023] "Velocity range-based reward shaping for map-less LiDAR DRL nav" — https://www.frontiersin.org/journals/neurorobotics/articles/10.3389/fnbot.2023.1210442/full — iter 1 (fetched)
- [arXiv 2511.09864] "Uncertainty-Guided Checkpoint Selection (UGCS) for RL Finetuning" — https://arxiv.org/pdf/2511.09864 — iter 2
- [MLMastery] "Early Stopping to Avoid Overtraining" — https://machinelearningmastery.com/early-stopping-to-avoid-overtraining-neural-network-models/ — iter 2
- [arXiv 2503.01491] "What's Behind PPO's Collapse... Value Optimization" — https://arxiv.org/html/2503.01491v1 — iter 2
- [arXiv 2511.20718] "ST-PPO: Stabilized Off-Policy PPO" — https://arxiv.org/html/2511.20718v1 — iter 2
- [apxml] "Troubleshooting PPO Training Instability" — https://apxml.com/courses/rlhf-reinforcement-learning-human-feedback/chapter-4-rl-ppo-fine-tuning/troubleshooting-ppo-instability — iter 2
- [arXiv 2603.09460] "SEA-Nav: Safe and Agile Quadruped Navigation in Cluttered Environments" — https://arxiv.org/pdf/2603.09460 — iter 2 (PDF text unextractable; project https://11chens.github.io/sea-nav/)
- [arXiv 2604.16702] "AV Collision Avoidance With Racing Parameterized DRL" — https://arxiv.org/html/2604.16702 — iter 2
- [arXiv 2604.09499] "Physics-Informed RL of Spatial Density-Velocity Potentials for Map-Free Racing" — https://arxiv.org/html/2604.09499v1 — iter 2

## Dead ends
- WebFetch on the MDPI safety-potential paper (https://www.mdpi.com/2079-9292/14/22/4446) returned HTTP 403; finding recovered from the search abstract instead.
- WebFetch on SEA-Nav PDF (3.5MB) was not text-extractable; title/scope only — project page https://11chens.github.io/sea-nav/ would have detail if needed.
- The Frontiers velocity-range paper turned out to be a SIGN counter-example (rewards speed), not a direct template — noted explicitly, still useful as a negative control.

## For the brainstormer
- **Lever (a), free, highest-confidence**: select the eval checkpoint by best-by-
  EVAL-RETURN (not the final numbered ckpt). d06's seed_1 decline (reward 259.7@146M
  -> 236.2@501M) is a textbook PPO late-training degradation, fixable with ZERO
  retrain. Prefer best-by-eval-return; train-reward-peak (s1 146M / s2 251M / s3 439M)
  is only a cheap proxy — verify it. FIRST verify privileged_rl's anchor checkpoint
  protocol so the delta is comparable (anchor is a single-run 85.83).
- **Lever (b), the braking knob**: the §5-legal, curriculum-free form with field
  support is a VELOCITY-DEPENDENT collision/proximity penalty (TTC- or clearance-
  coupled, e.g. penalize proximity x forward-speed), which the literature shows
  "initiates braking earlier" and trades a MARGINAL timeout increase for fewer
  collisions — exactly the mid-band (delta=0.08-0.12) recovery d06 needs.
- **CALIBRATION CAVEAT (critical risk)**: an over-large or flat collision-weight bump
  causes OVER-CONSERVATISM in dense clutter and can ERODE OOD generalization (racing
  work removed collision penalties to improve OOD). Use a LIGHT velocity-coupled term,
  not a big `collision=-10 -> much-more-negative` change. The goal is to convert d06's
  mid-band collisions into recoverable slowdowns WITHOUT killing the perception-driven
  delta=0.16 win (72%, the checkpoint-insensitive part of the result).
- **Sign matters**: velocity-binned reward shaping can push either way; d06 must
  REWARD slowdown-in-clutter (penalize speed near obstacles) — the inverse of the
  Frontiers map-less-nav template, which rewards speed.
- **Complementarity is real**: this lever effectively imports privileged_rl-B1's
  "collision->timeout caution dial" into d06's fast policy via reward (vs its
  enriched-critic route) — the two mechanisms reach the same delta=0.16 ceiling by
  opposite control, so composing perception-invariance (d06) + braking (privRL) is
  the bet to push past the shared ~72-75% densest-cell ceiling.
- **Scope sanity**: levers (a) and (b) are independent — (a) is free and could be
  reported alone; (b) needs a 3-seed retrain. A clean batch-2 tests (a)+(b) together,
  but (a)-only is the cheap fallback if budget is tight.
