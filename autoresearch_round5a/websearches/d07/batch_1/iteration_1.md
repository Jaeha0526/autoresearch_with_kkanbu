# Iteration 1 — Stream `d07`, Batch 1

## kkanbu's request
> Before I reach for search terms, let me say what I'm actually chasing here,
> because it shapes everything: the dense-OOD collapse isn't a number to close,
> it's a mechanism to understand. Privileged_rl's sharp cliff and offline_rl's
> collapse are the SAME shape — both lean on something at train time (a
> privileged critic, expert demos) that quietly buys ID competence without
> inducing the invariant that survives density shift. The gradual-erosion
> paradigms degrade more gracefully precisely because they never had that
> crutch. That asymmetry is the real result I'd want to explain, and it points
> me toward the privileged-distillation-with-on-policy-correction territory —
> the question being whether you can transfer the privileged critic's
> competence into a circuit that still generalizes, rather than one that
> memorized the train density. So three searches: (1) 'asymmetric actor-critic
> privileged information distribution shift generalization' — to understand
> whether the privileged signal is the source of the cliff; (2) 'DAgger
> on-policy correction out-of-distribution robustness imitation' — because
> on-policy correction is the mechanism that might convert a memorized teacher
> into a genuinely reactive student; (3) 'representation invariance obstacle
> density navigation OOD auxiliary perception heads' — since the immutables
> hand me auxiliary heads as my one free lever, and I want to know if a
> perception-side invariance objective is what actually induces density-stable
> competence.

(graph confidence 0.865; llm_confidence 0.78; not flagged)

## Search terms used
1. "asymmetric actor-critic privileged information distribution shift generalization"
2. "DAgger on-policy correction out-of-distribution robustness imitation learning"
3. "representation invariance obstacle density navigation out-of-distribution auxiliary perception"

## Findings

### Term 1: "asymmetric actor-critic privileged information distribution shift generalization"
- [Wang et al. 2025] "Informed Asymmetric Actor-Critic: Leveraging Privileged Signals Beyond Full-State Access" — generalizes asymmetric AC so the critic can condition on ANY state-dependent privileged signal (not just full state) while keeping the policy gradient unbiased; proposes two "informativeness" criteria for choosing such signals. URL: https://arxiv.org/abs/2509.26000
- [Emergent Mind topic] "Asymmetric Actor-Critic Framework" — MSE of the asymmetric critic decomposes into TD error + approximation + distribution-shift error + an ALIASING term; for asymmetric critics the aliasing contribution VANISHES, which justifies the empirical gains and is strongest when the actor's observability/memory is limited (directly the LIDAR-only-actor case). URL: https://www.emergentmind.com/topics/asymmetric-actor-critic-framework
- [Pinto et al. 2018] "Asymmetric Actor Critic for Image-Based Robot Learning" — original method: critic sees full sim state, actor sees images; improves sim-to-real transfer. URL: https://www.researchgate.net/publication/326740129
- [Salter et al. 2019] "Attention-Privileged Reinforcement Learning" (APRL) — uses privileged info to supervise an attention mask so the actor focuses on task-relevant regions, improving robustness to distractor/visual distribution shift. URL: https://arxiv.org/pdf/1911.08363

### Term 2: "DAgger on-policy correction out-of-distribution robustness imitation learning"
- [Ross et al. / DAgger] "Dataset Aggregation" — on-policy: rolls out the CURRENT learner, queries expert for corrective labels on states the learner actually visits, aggregating them; directly targets covariate shift / compounding error that drives policies into hard-to-recover OOD states. URL: https://www.emergentmind.com/topics/dataset-aggregation-dagger
- [Laskey et al. 2017] "DART: Noise Injection for Robust Imitation Learning" — instead of on-policy querying, inject noise into the expert at demo-collection time so the demo distribution covers the error states the learner will hit; a cheaper alternative to DAgger that improves robustness to the learner's own distribution. URL: https://bair.berkeley.edu/blog/2017/10/26/dart/
- [2024] "Efficient Active Imitation Learning with Random Network Distillation (RND-DAgger)" — uses an RND state-novelty signal to decide WHEN expert correction is needed, querying only on OOD/novel states; reduces expert burden while keeping OOD robustness. URL: https://arxiv.org/html/2411.01894v1
- [2025] "What Matters in DAgger? An Empirical Study ... with Human Corrections" — empirical guidance on which/how-much corrective data matters for real-robot DAgger. URL: https://arxiv.org/html/2506.16685v1

### Term 3: "representation invariance obstacle density navigation out-of-distribution auxiliary perception"
- [Hoeller et al. 2023] "Resilient Legged Local Navigation: Learning to Traverse with Compromised Perception End-to-End" — legged nav; privileged/full-perception teacher distilled into a student that stays robust when perception is degraded/compromised — the canonical privileged-teacher→degraded-perception-student template for this exact robot class. URL: https://arxiv.org/pdf/2310.03581
- [2023] "Implicit Obstacle Map-driven Indoor Navigation" — learns an implicit layout representation of the local obstacle distribution as an auxiliary signal to make obstacle avoidance robust to OOD map noise. URL: https://ar5iv.labs.arxiv.org/html/2308.12845
- [ICML 2025 poster session] — designs zero-shot benchmarks by adjusting obstacle-DENSITY distributions to evaluate generalization (confirms density-shift is a recognized OOD axis). URL: https://icml.cc/virtual/2025/session/50267
- [NavRL 2024] "Learning Safe Flight in Dynamic Environments" — RL nav with safety/robustness emphasis under dynamic obstacles. URL: https://arxiv.org/pdf/2409.15634

## Tooling note
WebFetch is blanket-redirected in this environment to a context-mode
`ctx_fetch_and_index` tool whose schema is not loadable in this invocation
(ToolSearch unavailable; direct call returns "No such tool available"), so
deep-fetch of full paper text was not possible. All findings above are drawn
from the WebSearch engine's distilled result summaries (which were
substantive). No fabricated content; every item carries a verified URL from
the search results.

## Interpretation (1-3 sentences)
kkanbu's framing — that privileged_rl's cliff and offline_rl's collapse share a
"train-time crutch buys ID, not density-invariance" mechanism — is well
supported: the asymmetric-AC literature shows the privileged critic removes
the critic's aliasing error but does NOT by itself give the LIDAR-only ACTOR a
density-invariant circuit, so the actor can still memorize train density. The
strongest cross-paradigm lever for d07 is privileged-teacher → LIDAR-student
distillation WITH on-policy correction (DAgger/RND-DAgger/DART), optionally an
attention/auxiliary perception head (APRL-style) to induce density-stable
features — a hybrid distinct from a plain offline→online angle d06 may take.
