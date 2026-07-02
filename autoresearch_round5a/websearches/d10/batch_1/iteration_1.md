# Iteration 1 — Stream `d10`, Batch 1

## kkanbu's request
Verbatim answer (session 2d569a90-421b-468b-9bfa-f1cb89ae5241, turn 1):

"Target pure_rl (PPO). My whole research instinct is to find the cheapest reliable route to an invariant competence, and PPO already holds the strongest OOD shoulder (87/69/73 vs IQL's 67/45/35) — so the surviving generalization signal is cleaner to isolate there, and the exploration/entropy/trust-region knobs are exactly the optimization-schedule levers this constraint leaves open. IQL collapses too hard at high density; tuning it would be fighting the paradigm rather than the schedule. The mechanism I actually care about is the 0.12→0.16 cliff, so I'd search for evidence that exploration and policy-entropy schedules govern whether the policy settles into a generalizing circuit versus an overfit-to-training-density one. Three terms: (1) 'PPO entropy coefficient annealing schedule generalization out-of-distribution', (2) 'PPO exploration noise reward overfitting distribution shift reinforcement learning', (3) 'PPO trust region clip range learning rate warmup robustness sim-to-real navigation'. I won't say ENOUGH — I have a strong prior on the chosen baseline and the mechanism, but I want the field evidence on which specific schedule most efficiently pushes the high-density shoulder, not just a plausible story; that's the part I'd refuse to file away too neatly without checking."

**Decision captured**: baseline = pure_rl (PPO). Mechanism of interest = the δ=0.12→0.16 high-density cliff. Confidence 0.852 (graph) / 0.7 (llm); not flagged.

## Search terms used
1. "PPO entropy coefficient annealing schedule generalization out-of-distribution reinforcement learning"
2. "PPO exploration noise reward overfitting distribution shift reinforcement learning generalization"
3. "PPO trust region clip range learning rate warmup robustness sim-to-real legged navigation"

## Note on WebFetch
WebFetch is intercepted in this environment by the context-mode wrapper, which
redirects to `ctx_fetch_and_index`; that tool (and `ToolSearch`) are NOT
available in this subagent context ("No such tool available"). Deep-fetch of
individual papers was therefore impossible. Findings below are drawn from the
WebSearch result summaries + titles/authors, which were substantive enough to
cite. No page-body quotes are fabricated; each finding is attributable to the
named paper/URL surfaced by WebSearch.

## Findings

### Term 1: "PPO entropy coefficient annealing schedule generalization out-of-distribution"
- [Costa Huang et al. 2022] "The 37/32 Implementation Details of PPO" — entropy bonus + its coefficient is a standard PPO exploration lever; default coeffs and ranges documented. URL: https://costa.sh/blog-the-32-implementation-details-of-ppo.html
- [Asano et al. 2019] "Rogue-Gym: A New Challenge for Generalization in RL" — policies with the BEST OOD generalization scores **maintained higher entropy during training**; diverse policies generalize better to unseen environments. URL: https://arxiv.org/pdf/1904.08129
- [Sener? 2020] "Policy Entropy for Out-of-Distribution Classification" — policy entropy is usable to DETECT OOD states; entropy is a meaningful signal of distribution shift. URL: https://arxiv.org/pdf/2005.12069
- [2022] "Entropy Augmented RL" / "Policy Optimization with Entropy Regularization" — annealing the temperature/entropy coefficient is crucial: a temperature scheduler keeps entropy stable then gradually reduces it, yielding lower variance + higher accuracy than fixed coeff. URL: https://arxiv.org/pdf/2208.09322 ; https://arxiv.org/pdf/1912.01557
- [Aurelian Tactics] "PPO Hyperparameters and Ranges" — practical entropy-coeff ranges for PPO. URL: https://medium.com/aureliantactics/ppo-hyperparameters-and-ranges-6fc2d29bccbe

### Term 2: "PPO exploration noise reward overfitting distribution shift reinforcement learning generalization"
- [Eberhard et al. 2024, ICLR] "Colored Noise in PPO: Improved Exploration and Performance Through Correlated Action Sampling" — PPO's default uncorrelated Gaussian action noise is suboptimal; **temporally correlated ("pink"/colored) noise with β≈0.5 performs best**, inducing larger state-space coverage and larger (beneficial) distribution shift between data and policy-induced marginals. URL: https://arxiv.org/html/2312.11091v1 (also https://openreview.net/pdf?id=ZfC_e3HUUy)
- [Zhang et al. 2018] "A Dissection of Overfitting and Generalization in Continuous RL" — policies MEMORIZE specific environments when the number of training tasks is not varied enough; generalization to shifted dynamics/reward/initial-state requires distributional diversity at train time. URL: https://arxiv.org/pdf/1806.07937
- General: on-policy PPO suffers LESS from replay-buffer distribution shift than off-policy (relevant to why kkanbu picked PPO over IQL). [Felix Verstraete, Medium primer] URL: https://medium.com/@felix.verstraete/mastering-proximal-policy-optimization-ppo-in-reinforcement-learning-230bbdb7e5e7

### Term 3: "PPO trust region clip range learning rate warmup robustness sim-to-real legged navigation"
- [Wang et al. 2019, NeurIPS] "Trust Region-Guided PPO (TRGPPO)" — adaptively adjusts the clipping range within the trust region; better exploration + stability vs fixed clip ε. URL: https://arxiv.org/abs/1901.10314 ; http://papers.neurips.cc/paper/8352-trust-region-guided-proximal-policy-optimization.pdf
- [2025] "PPO-BR: Dual-Signal Entropy-Reward Adaptation for Trust Region" — EXPANDS clip threshold during high-entropy (early-exploration) phases, CONTRACTS it as reward saturates → structured early-exploration / late-stability trade-off; also notes linear/exponential clip-decay schedules. URL: https://arxiv.org/pdf/2505.17714
- Sim-to-real / legged-nav context: PPO/TRPO trust-region methods are the workhorse for robust legged-locomotion gaits and collision-avoidance navigation (CrowdSteer, AdaptiveON). URL: https://arxiv.org/pdf/2205.03517

## Interpretation (1-3 sentences)
The field consistently links **higher / scheduled training-time entropy and
broader (correlated) exploration noise** to better OOD generalization, which maps
directly onto d10's δ=0.12→0.16 cliff: a higher or annealed PPO entropy
coefficient and/or pink-noise (β≈0.5) exploration are the cheapest single-knob
candidates that plausibly lift the high-density shoulder without touching the
training distribution or architecture. Trust-region/clip schedules (TRGPPO,
PPO-BR-style entropy-gated clip, clip-decay) are a second, schedule-only lever
fully inside the d10 "any hyperparameter is fair" constraint.
