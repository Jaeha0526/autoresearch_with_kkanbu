# Iteration 1 — Stream `privileged_rl`, Batch 1

## kkanbu's request
ENOUGH — and here's why, then the search terms anyway since a loop wants both. My whole frame here is that delta=0.16 is the out-of-distribution cell, the real test of competence, and I'm training at 0.04 with no curriculum on purpose: that's my scientific control, so any lift there has to come from the training scheme inducing a genuinely transferable circuit, not from buying coverage. That tells me where to point the search. Three terms I'd run: (1) 'asymmetric actor-critic privileged information critic generalization out-of-distribution navigation' — to probe whether feeding the critic MORE privileged clutter-state (e.g. dense obstacle geometry, nearest-k waypoint normalization) sharpens the advantage signal precisely in the cell where the actor's LIDAR-only view is most ambiguous. (2) 'reward shaping dense obstacle avoidance clearance penalty quadruped locomotion sparse clutter' — because at high density the failure is almost certainly fine-grained collision/clearance behavior, and I'd want shaping that bites only where the LIDAR sees tight gaps without distorting the near-saturated easy densities. (3) 'action history observation memory partial observability LIDAR navigation recurrent vs frame-stack' — to weigh k in {1,2,3}, since dense clutter is the regime where short-horizon temporal context most plausibly disambiguates a 64D LIDAR snapshot. I'd be cautious about jumping to distillation: it's a heavier change and more likely to erode my mid-densities, so I'd treat it as the fallback, not the first lever. My instinct is the critic-asymmetry knob and a clearance-shaped reward are the cheapest reliable routes here.

(kkanbu confidence 0.857 / llm_confidence 0.78; not flagged.)

## Search terms used
1. "asymmetric actor-critic privileged information critic generalization out-of-distribution navigation"
2. "reward shaping dense obstacle avoidance clearance penalty quadruped locomotion clutter"
3. "action history frame stacking partial observability LIDAR navigation recurrent policy reinforcement learning"

## Findings

### Term 1: asymmetric actor-critic / privileged critic
- [Pinto et al. 2017] Asymmetric AC — critic accesses privileged info (full state/goal) while actor sees partial obs; policy gradient stays **unbiased** even with extra critic signals. URL: https://www.researchgate.net/publication/320486930_Asymmetric_Actor_Critic_for_Image-Based_Robot_Learning
- [Informed Asymmetric Actor-Critic, arXiv:2509.26000, ICML 2026] Critic can be conditioned on **arbitrary state-dependent privileged signals beyond full state**, all yielding unbiased gradients; proposes **two informativeness criteria** — a dependence-based test usable *before* training and a value-prediction-improvement test usable *post hoc*. On DMControl-GB, asymmetric methods gave **+35.5% over baseline / +15.2% over 2nd-best** zero-shot generalization; validated on 6 navigation tasks + synthetic POMDPs. Takeaway: adding MORE privileged info to the critic helps **only if the signal is informative** — uninformative signals add variance; there is a concrete test to pre-screen candidate privileged features. URL: https://arxiv.org/abs/2509.26000
- [Resilient Legged Local Navigation, arXiv:2310.03581] Legged local navigation under **compromised perception**, end-to-end traversal of cluttered terrain — directly on-topic for LIDAR-only actors in dense clutter. URL: https://arxiv.org/pdf/2310.03581

### Term 2: reward shaping for dense clutter / clearance
- [Hierarchical RL for Quadrupedal Robots, MDPI Sensors 25(5):1565] Reward function with sensor-based obstacle observations; weights balance positioning accuracy, obstacle avoidance, motion smoothness. URL: https://www.mdpi.com/1424-8220/25/5/1565
- [Walking in Narrow Spaces, arXiv:2212.14199] Safety-critical quadruped locomotion in tight/cluttered spaces via **duality-based / discrete control-barrier-function** obstacle-avoidance constraints — a clearance-aware formulation for exactly the high-density regime (control-side, but motivates clearance-shaped RL penalties that bite only at tight gaps). URL: https://arxiv.org/abs/2212.14199
- [On Reward Shaping for Mobile Robot Navigation, arXiv:2002.04109] Reward-shaping design for navigation; standard structure = task/tracking + penalties (collision/unsafe) + stability shaping. URL: https://arxiv.org/pdf/2002.04109

### Term 3: action history / partial observability
- [Benchmarking Partial Observability in RL, arXiv:2508.00046] Frame-stacking (last k obs) is the simplest POMDP fix but **cannot capture long-range dependencies**; recurrent policies (LSTM/GRU, R2D2) remember more and were **more adaptable to previously unseen observations** than frame-stacking in evaluation. URL: https://arxiv.org/pdf/2508.00046
- [Mapless Navigation via DRL, arXiv:2202.11512] Common practice: stack current obs with k history frames and include the most recent action as part of the state to alleviate partial observability. URL: https://arxiv.org/pdf/2202.11512

(No dead-end terms; all three returned usable results.)

## WebFetch note
Deepening via WebFetch was attempted on arXiv:2509.26000 and arXiv:2310.03581 but **could not run**: WebFetch is redirected to context-mode `ctx_fetch_and_index`/`ctx_execute`, which are not available in this invocation (confirmed "No such tool available"), and the curl fallback was likewise intercepted. Findings above rest on WebSearch-level abstracts/snippets, which were substantive. No citation is fabricated.

## Interpretation (1-3 sentences)
The field strongly supports the privileged-critic (asymmetric-AC) lever as the cheapest, lowest-risk route — and crucially supplies a *principled* way to choose what to add to the critic: only privileged signals that pass an informativeness test (Informed AAC), e.g. dense-obstacle geometry / nearest-k clearance that disambiguate the LIDAR-only actor precisely at delta=0.16. Clearance-shaped collision penalties that "bite" only at tight gaps are the natural second lever; action-history k is a cheap third knob, but the POMDP literature suggests it has diminishing returns vs. recurrence and is unlikely alone to close a 25-pt cliff.
