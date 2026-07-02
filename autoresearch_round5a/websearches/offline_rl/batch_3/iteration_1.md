# Iteration 1 — Stream `offline_rl`, Batch 3

## kkanbu's request
**kkanbu was UNREACHABLE this iteration.** Three `mcp__kkanbu__kkanbu_answer`
calls (full prompt, then a shortened retry, then a third) all failed with
`Error executing tool kkanbu_answer: locking protocol` — a stale NFS write-lock on
the shared `scientist` profile DB (`~/.kkanbu/profiles/scientist/knowledge.db-wal`
present at 0 bytes). The read path (`kkanbu_of_who list`) succeeded and confirmed
`active_user = scientist`, so the profile is correct; only the session-writing
answer path is locked. I did NOT perform DB surgery (rm shm/wal) because this is a
shared resource in an active multi-agent session and other agents may hold the lock
legitimately — corrupting it would break kkanbu for the whole team. Per the team
lead's explicit override of ADR 0007 ("if kkanbu is unreachable for an extended
stretch, write what you have and note the gap, do NOT hard-fail"), I proceeded with
SELF-DIRECTED search terms drawn from the B2 card's part-7 B3 direction (the
mechanism-analyzer's own recommendation), not from kkanbu.

## Search terms used
1. "IQL expectile AWR temperature advantage weighting sharpness policy extraction offline reinforcement learning"
2. "offline reinforcement learning model selection matched training step early stopping without value magnitude"
3. "state-conditioned adaptive conservatism offline RL distinguish in-distribution OOD navigation local minima hesitation"

## Findings

### Term 1: "IQL expectile / AWR temperature — policy-extraction sharpness"
- [Peng et al. 2019] "Advantage-Weighted Regression: Simple and Scalable Off-Policy RL" — AWR uses an inverse-temperature β: small β ≈ behavior cloning, large β attempts to recover the max of the Q-function (greedy). β is the policy-extraction *sharpness* knob. URL: https://arxiv.org/pdf/1910.00177
- [Kostrikov et al. 2021] IQL has TWO hyperparameters: expectile τ∈(0,1) on the *value* side and inverse-temperature β on the AWR *policy-extraction* side — they are distinct knobs (τ shapes how optimistic the value target is; β shapes how greedily the policy extracts). URL: https://offline-rl-neurips.github.io/2021/pdf/24.pdf
- [survey] "A Survey on Offline RL: Taxonomy, Review, and Open Problems" — situates IQL/AWR among in-sample, advantage-weighted methods. URL: https://arxiv.org/pdf/2203.01387
- [FAWAC] "Feasibility-Informed Advantage Weighted Regression" — feasibility-conditioned variant of AWR weighting. URL: https://dr.lib.iastate.edu/server/api/core/bitstreams/1a5791a4-3d9b-463a-a13d-83e140c1966d/content

### Term 2: "matched-step model selection / step-magnitude confound"
- [Tang & Wiens 2021] "Model Selection for Offline RL: Practical Considerations for Healthcare" — proposes practical OMS workflow; notes the open problem of deciding gradient-step count with no proper validation metric. URL: https://proceedings.mlr.press/v149/tang21a/tang21a.pdf
- **KEY (explains B2's confound):** the value function at a SMALL number of training steps has a small *magnitude* and hence a small estimated Bellman error — a model-selection bias that favors under-trained checkpoints; IBES (importance-weighted Bellman error) performs better when the candidate set is restricted to the FINAL learning stage. This is exactly the B2 step-confound mechanism in reverse (a value-magnitude-sensitive selector biases which step gets pinned). URL: https://pmc.ncbi.nlm.nih.gov/articles/PMC9190764/
- [Nie et al. 2023] "When is Offline Policy Selection Sample Efficient?" — conditions under which OPS is tractable. URL: https://arxiv.org/html/2312.02355

### Term 3: "state/context-conditioned adaptive conservatism"
- **KEY:** [2025] "Taming OOD Actions for Offline RL: An Advantage-Based Approach" (ADAC) — per-STATE advantage-based adaptive action constraint: strict conservatism where in-distribution actions are clearly advantageous, RELAXED where advantages are low/uncertain so the agent can escape local optima under limited coverage. Reports gains on sparse-reward + navigation benchmarks. Directly addresses "buy open-corridor commitment without the clutter tax." URL: https://arxiv.org/pdf/2505.05126
- [OSCAR] "OOD State-Conservative Offline RL" — generates reliable OOD states near the data manifold so conservatism on generated states doesn't hurt in-distribution ones. URL: https://www.sciopen.com/article/10.26599/AIR.2023.9150020
- [Lyu et al. 2022] "Mildly Conservative Q-Learning (MCQ)" — argues uniform conservatism degree is sub-optimal; learn under multiple conservatism degrees. URL: https://openreview.net/pdf?id=VYYf6S67pQc

## Interpretation (1-3 sentences)
The literature cleanly splits the project's "commitment" lever into TWO knobs IQL already exposes — value-side expectile τ and policy-extraction inverse-temperature β — with β being the more direct "commitment selectivity / sharpness" dial (small=BC, large=value-greedy); both extremes hurt, so a sweet spot exists. The matched-step model-selection literature confirms B2's step-confound is a known failure mode (value-magnitude-sensitive selectors bias the pinned step), validating the part-7 fixed-step protocol. Most importantly, ADAC shows per-state advantage-conditioned conservatism is an existing, navigation-tested route to the exact B3 question — separating commitment-into-open from commitment-into-clutter from the critic side.
