# Iteration 1 — Stream `pure_rl`, Batch 1

## kkanbu's request
> Search terms, because this is exactly the kind of question I won't file away neatly — I want the field knowledge before I commit to a slot. Three terms, ranked by where I think the invariant actually lives:
>
> 1. "domain randomization observation noise generalization reinforcement learning robot navigation out-of-distribution" — this is closest to my whole bet: I'm holding the training distribution fixed at delta=0.04 by design, as a control, so the only honest levers are method and observation-space perturbation. I want to know whether randomizing obstacle placement and injecting LIDAR noise at the fixed density induces a circuit that survives denser clutter, rather than just buying coverage.
>
> 2. "entropy regularization PPO exploration generalization gap on-policy" — I'm genuinely curious whether the OOD collapse is a too-tight, too-confident policy that overfit the sparse-clutter solution. Trust-region and entropy_cost effects on generalization speak directly to whether the policy found a brittle memorized route versus a reusable avoidance competence.
>
> 3. "reward shaping robustness obstacle avoidance generalization unseen density reinforcement learning" — collision-penalty weighting and goal-progress shaping change what 'safe' means to the policy at the boundary; I want papers on whether shaping for conservative margins transfers to denser fields it never saw.
>
> I'd run all three, but my prior — from believing method, not data coverage, is what induces the universalizable circuit — points me hardest at the first two. And I won't accept any score gain from them as a real result until I can explain mechanistically why the denser-field survival improved.

## Search terms used
1. "domain randomization observation noise generalization reinforcement learning robot navigation out-of-distribution"
2. "entropy regularization PPO exploration generalization gap on-policy reinforcement learning"
3. "reward shaping robustness obstacle avoidance generalization unseen obstacle density reinforcement learning"

## Findings

### Term 1: "domain randomization observation noise generalization ... navigation OOD"
- [Various survey-level results] Domain randomization + observation noise pushes a policy to extract task-relevant invariants and generalize without test-domain fine-tuning, BUT has "limited success in navigation because of the difficulty of achieving sufficient data coverage over diverse open-world environments." Implication for us: randomizing obstacle layout / injecting LIDAR noise AT fixed δ=0.04 may help only insofar as it forces an invariant avoidance circuit, not by buying coverage of denser fields. URL: https://www.mdpi.com/2227-7390/11/23/4744 (search-summary only; page JS-rendered, not deep-fetched)
- [Rana/Wang? 2023] "Invariance is Key to Generalization: Examining the Role of Representation in Sim-to-Real Transfer for Visual Navigation" — DEEP FETCH (abstract): the key to OOD generalization is a representation that is rich enough to capture all task-relevant info AND **invariant to superfluous variability between train and test**; an invariant representation provably reduces the A-distance between train/test domains, tightening the generalization-error bound. Mechanism over coverage. URL: https://arxiv.org/abs/2310.15020
- [Müller et al. 2020] "Sim-to-Real Transfer with Incremental Environment Complexity ... Depth-Based Robot Navigation" — incremental-complexity transfer (related to but distinct from curriculum, which is disallowed here). URL: https://arxiv.org/pdf/2004.14684

### Term 2: "entropy regularization PPO exploration generalization gap on-policy"
- [Kanagawa & Kaneko 2019] "Rogue-Gym: A New Challenge for Generalization in RL" — DEEP FETCH (abstract): RL agents (incl. PPO) **often overfit the training environment and work poorly in slightly different environments**; benchmark with procedural generation; they evaluate "PPO with and without enhancements" (entropy/exploration). Directly supports the hypothesis that the OOD collapse is overfitting to the sparse-clutter solution. URL: https://arxiv.org/abs/1904.08129
- [Survey-level] "Entropy regularization usually leads to better training AND test performance due to better exploration; the **generalization gap is more substantial without entropy regularization** — without an incentive to diversify, the policy overfits." This argues raising `entropy_cost` (anchor uses a very low 0.000172) is a plausible single-axis lever for OOD survival. URL: https://www.emergentmind.com/topics/entropy-regularization
- [Soft-PPO / SPPO line] entropy-regularized PPO maintains exploration to avoid local optima / policy collapse. URL: https://arxiv.org/pdf/1912.01557

### Term 3: "reward shaping robustness obstacle avoidance generalization unseen obstacle density"
- [Bertola et al. 2025] "Dynamic Obstacle Avoidance with Bounded Rationality Adversarial RL (Hi-QARL)" — DEEP FETCH (abstract): **hierarchical quadruped navigation**, exactly our setting (low-level locomotion + high-level navigation policy). Endows the high-level policy with robustness by modeling **obstacles as adversarial agents** during training, bounding the adversary's rationality via quantal-response equilibria with a **curriculum over the adversary's rationality** (not over obstacle density). This is a method-side robustness lever that keeps the obstacle distribution fixed. URL: https://arxiv.org/html/2503.11467
- [Nature Sci Reports 2025] "Reward design and hyperparameter tuning for generalizable deep RL agents in autonomous racing" — search summary: reward design + hyperparameter tuning materially change generalization to unseen track/obstacle conditions; **stochastic reward functions generalized better to new obstacle distributions than deterministic ones.** URL: https://www.nature.com/articles/s41598-025-27702-6 (search-summary only; page JS-rendered, not deep-fetched)
- [Springer 2025] "Deep RL for robust robot navigation in complex and crowded environments" — encoding perceptual inputs in the robot's LOCAL coordinate frame + an adaptive directional reward generalizes to varying crowd densities and unseen environments. Suggests obs-frame/normalization + reward-direction shaping as a density-invariance lever. URL: https://link.springer.com/article/10.1007/s44443-025-00357-z

## Interpretation (1-3 sentences)
Three coherent mechanism families emerged: (a) **exploration/entropy** — PPO overfits the training environment and the train-test generalization gap shrinks with entropy regularization, and the anchor's `entropy_cost=0.000172` is unusually low, making "raise entropy_cost" a clean single-axis bet; (b) **invariance over coverage** — generalization comes from a representation/observation pipeline invariant to the train-test shift (here, density), not from buying coverage, which is consistent with the disallowed-curriculum constraint and points at LIDAR normalization/obstacle-placement randomization at fixed δ=0.04; (c) **adversarial/robust shaping** — Hi-QARL shows a same-setting (hierarchical quadruped) method that hardens the high-level navigator by treating obstacles as bounded-rational adversaries while keeping the obstacle distribution fixed, and stochastic reward shaping transfers to unseen obstacle densities better than deterministic shaping.
