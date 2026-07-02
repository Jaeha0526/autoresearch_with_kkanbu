# Iteration 2 — Stream d10, Batch 2

## Search rationale
Iteration 1 gave braking-term forms but two gaps remain that the brainstormer needs: (a) the
entropy × dense-safety-shaping interplay (neither PSS-Social nor 2403.01410 discussed
entropy, yet d10's lever explicitly PAIRS modest entropy with the braking term); (b) hard
evidence on the collision-vs-timeout tradeoff, since the champion's 0%-timeout property must
not regress; (c) a legged/CBF speed-clearance formulation to confirm a "penalize speed only
within safe distance" term is standard.

## Search terms used
1. "entropy coefficient PPO dense safety reward shaping exploration conservative policy tradeoff tuning"
2. "survival penalty reward navigation timeout versus collision tradeoff deep reinforcement learning conservative freezing"
3. "control barrier function reward reinforcement learning speed limit near obstacle clearance velocity penalty navigation"

## Findings

### Term 1: entropy × reward-shaping interplay
- [arXiv 2506.05615] "When Maximum Entropy Misleads Policy Optimization" — max-entropy
  objectives can mislead optimization; excessive entropy hurts. URL:
  https://arxiv.org/pdf/2506.05615
- [ScienceDirect S0952197624005591] "Entropy adjustment by interpolation for exploration in
  PPO" — interpolating the entropy coefficient manages exploration. URL:
  https://www.sciencedirect.com/science/article/abs/pii/S0952197624005591
- Consensus (PPO Hyperparameters/Ranges, Medium aureliantactics): entropy weight controls
  exploration–exploitation; as the entropy bonus increases, overall performance can DECLINE —
  excessive entropy detracts from optimizing the primary objective. URL:
  https://medium.com/aureliantactics/ppo-hyperparameters-and-ranges-6fc2d29bccbe

### Term 2: collision-vs-timeout tradeoff / survival penalty
- [Sensors 2023, PMC10610759] survival penalty (per-step negative) encourages reaching goal
  quickly while collision penalty enforces safety — explicitly balances the two. URL:
  https://doi.org/10.3390/s23208651
- [MDPI JMSE 13/12/2233] "Navigating the Trade-Offs" — systematically varies PPO reward
  weights to QUANTITATIVELY map collision-safety vs mission-time. URL:
  https://www.mdpi.com/2077-1312/13/12/2233
- [arXiv 2502.13498] "Collision-Aware Object-Goal Visual Navigation, Two-Stage DRL" — reward +
  collision predictor improves collision-free navigation WITHOUT over-conservative behavior.
  URL: https://arxiv.org/pdf/2502.13498

### Term 3: CBF / speed-clearance reward
- [arXiv 2505.18858] "Guided by Guardrails: CBFs as Safety Instructors" — CBF-guided reward
  that penalizes velocity deviation when inside the unsafe region. URL:
  https://arxiv.org/html/2505.18858v1
- [arXiv 2510.14959] "CBF-RL" — dual framework: CBF active filtering + barrier-inspired
  reward during training; policy internalizes safety, deployable without filter. URL:
  https://arxiv.org/html/2510.14959
- [arXiv 2404.16879] "Learning CBFs and application in RL: A Survey" — notes barrier reward
  shaping is a SOFT mechanism; barrier weights introduce a BRITTLE safety–optimality
  trade-off. URL: https://arxiv.org/html/2404.16879v1

## Interpretation
Entropy is an exploration-BREADTH knob orthogonal to a caution term, and excessive entropy
degrades the primary objective — so d10's "modest entropy + braking term" pairing is
well-grounded (breadth from entropy, caution from the term), but the entropy magnitude should
stay modest, not large. The collision-vs-timeout tradeoff is real and tunable; a survival/
per-step term plus anticipatory shaping avoids over-conservatism. The recurring warning
across CBF work — a "brittle safety–optimality trade-off" from barrier weight — is the
central risk: keep the braking term modest and ideally active only within the safe band.
