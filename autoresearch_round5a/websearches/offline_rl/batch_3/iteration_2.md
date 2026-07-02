# Iteration 2 — Stream `offline_rl`, Batch 3

## kkanbu's request
**kkanbu still UNREACHABLE** (same `locking protocol` write-lock as iteration 1; not
re-probed to avoid hammering a shared locked DB). Terms again SELF-DIRECTED to deepen
the two B2-derived axes that iteration 1 left at summary depth: (a) what happens
BEHAVIORALLY when the AWR temperature is pushed too high (the "falls rise / extreme
action sample" risk B2 flagged), and (b) the specific matched-step / Bellman-error
model-selection paper that grounds the part-7 protocol correction.

## Search terms used
1. "advantage weighted regression inverse temperature beta too high overcommit aggressive actions offline RL value-greedy"
2. "offline RL importance-weighted Bellman error model selection final training stage value magnitude confound"

## Findings

### Term 1: "AWR β too high — overcommit / aggressive actions"
- **KEY (mirrors B2's falls-rise / over-commitment signature):** AWR/IQL inverse-temperature β — small β ≈ BC, large β pursues the Q-max; when β is TOO HIGH the policy becomes overly aggressive in pursuing high-*estimated*-advantage actions, which offline can mean **overcommitting to OOD / inaccurately-valued actions** (a value-greedy collapse). Both too-small AND too-large temperatures give inferior convergence → genuine interior optimum. URL: https://www.emergentmind.com/topics/advantage-weighted-regression-awr
- [emergentmind] "Implicit Q-Learning in Offline RL" — IQL uses expectile regression specifically to push policy improvement WITHOUT OOD value amplification; the τ and β roles are separable. URL: https://www.emergentmind.com/topics/implicit-q-learning-iql
- [Mitchell et al. 2021] "Offline Meta-RL with Advantage Weighting" (MACAW) — advantage-weighting under distribution shift. URL: https://proceedings.mlr.press/v139/mitchell21a/mitchell21a.pdf

### Term 2: "Bellman-error model selection at the final training stage"
- **KEY:** [Zitovsky, Tang & Wiens 2023, ICML] "Revisiting Bellman Errors for Offline Model Selection" — explains WHY naive MSBE selection underperforms and gives more-accurate MSBE estimators; the value at FEW steps has small magnitude → small Bellman error → a selector that doesn't normalize for value magnitude is biased toward under-/over-trained checkpoints. This is the formal grounding for B2's observation that the scale-invariant Q-stat filter still systematically pinned later for higher reward-scale. URL: https://arxiv.org/abs/2302.00141 ; https://openreview.net/pdf?id=_E_jBSurND
- [Lee et al. 2022] "Oracle Inequalities for Model Selection in Offline RL" (ModBE) — nested model-class selection with minimax-optimal oracle inequalities; theoretical backing for principled step/model selection. URL: https://arxiv.org/pdf/2211.02016

## Interpretation (1-3 sentences)
The AWR-β literature predicts exactly B2's two-sided failure: too little commitment → BC-like hesitation/trapping; too much → value-greedy over-commitment that drives extreme actions (the rising-falls signature) and chases inaccurate OOD value — so a single-axis β/τ sweep should show an interior optimum, not a monotone "sharper is better." The Bellman-error model-selection papers confirm that step-vs-value-magnitude confounds are a recognized OMS hazard, so B3's fixed-step (200k) protocol is the standard-aligned correction rather than an ad hoc patch.
