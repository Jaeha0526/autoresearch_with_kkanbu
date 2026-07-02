# Websearch Report — Stream `d07`, Batch 1

**Stream**: d07 (hybrid — cross-paradigm combination / improvement)
**Batch**: 1
**Total iterations**: 2 (kkanbu turns; loop closed on ENOUGH at turn 2)
**Total WebSearch calls**: 4
**Total WebFetch calls**: 0 successful (WebFetch blanket-redirected to an unloadable context-mode tool — see Tooling caveat)
**Cap hit**: no (closed on ENOUGH, well under the 5-iteration cap)

## Conversation trace with kkanbu

### Turn 1
**kkanbu asked for** (after framing the dense-OOD collapse as a *mechanism*: privileged_rl's cliff and offline_rl's collapse share a "train-time crutch buys ID competence, not density-invariance" shape):
- asymmetric actor-critic privileged information distribution shift generalization
- DAgger on-policy correction out-of-distribution robustness imitation
- representation invariance obstacle density navigation OOD auxiliary perception heads

**Search resolution**:
- term 1 -> [see iteration_1.md](iteration_1.md)
  - Key finding: the asymmetric privileged critic removes the CRITIC's aliasing error (unbiased PG even with arbitrary privileged signals) but does NOT by itself give the LIDAR-only ACTOR a density-invariant circuit — so the actor can still memorize train density. [cite: https://arxiv.org/abs/2509.26000 ; https://www.emergentmind.com/topics/asymmetric-actor-critic-framework]
- term 2 -> [see iteration_1.md](iteration_1.md)
  - Key finding: on-policy correction (DAgger; RND-DAgger for targeted novel-state queries; DART for noise-injected demo coverage) attacks the compounding covariate shift that drives students into hard-to-recover OOD states. [cite: https://www.emergentmind.com/topics/dataset-aggregation-dagger ; https://arxiv.org/html/2411.01894v1 ; https://bair.berkeley.edu/blog/2017/10/26/dart/]
- term 3 -> [see iteration_1.md](iteration_1.md)
  - Key finding: privileged-perception TEACHER -> degraded/LIDAR-perception STUDENT distillation is the canonical robust-legged-nav template; aux implicit-obstacle representations harden against OOD map noise. [cite: https://arxiv.org/pdf/2310.03581 ; https://ar5iv.labs.arxiv.org/html/2308.12845]

### Turn 2
**kkanbu replied `ENOUGH`** — has enough field context to propose the slot. It sharpened the slot's central test (coverage != invariance; the "Chollet worry"): d07 must distinguish a genuinely density-invariant LIDAR circuit from a memorized union of densities the on-policy queries covered. It named ONE cheap, non-blocking 4th term to ground the only invariance-INDUCING component (the APRL-style aux head).

**Search resolution**:
- term 4 (kkanbu's requested grounding term) -> [see iteration_2.md](iteration_2.md)
  - Key finding: a concrete density-invariant LIDAR-slot encoding (distance-sorted KNN obstacle slots + bounded summary scalars) + density-adaptive reward achieves zero-shot density-OOD robustness without deadlock — an aux lever that decorrelates features from training density by construction, not by query coverage. [cite: https://arxiv.org/pdf/2603.06729]

## Citations summary
- [Pinto et al. 2018] "Asymmetric Actor Critic for Image-Based Robot Learning" — https://www.researchgate.net/publication/326740129 — used in: iteration_1 (term 1)
- [Salter et al. 2019] "Attention-Privileged Reinforcement Learning (APRL)" — https://arxiv.org/pdf/1911.08363 — used in: iteration_1 (term 1)
- [Wang et al. 2025] "Informed Asymmetric Actor-Critic: Leveraging Privileged Signals Beyond Full-State Access" — https://arxiv.org/abs/2509.26000 — used in: iteration_1 (term 1)
- [Emergent Mind] "Asymmetric Actor-Critic Framework" (aliasing-term decomposition) — https://www.emergentmind.com/topics/asymmetric-actor-critic-framework — used in: iteration_1 (term 1)
- [Ross et al.] "DAgger / Dataset Aggregation" — https://www.emergentmind.com/topics/dataset-aggregation-dagger — used in: iteration_1 (term 2)
- [Laskey et al. 2017] "DART: Noise Injection for Robust Imitation Learning" — https://bair.berkeley.edu/blog/2017/10/26/dart/ (paper: https://arxiv.org/pdf/1703.09327) — used in: iteration_1 (term 2)
- [2024] "Efficient Active Imitation Learning with Random Network Distillation (RND-DAgger)" — https://arxiv.org/html/2411.01894v1 — used in: iteration_1 (term 2)
- [2025] "What Matters in DAgger? An Empirical Study" — https://arxiv.org/html/2506.16685v1 — used in: iteration_1 (term 2)
- [Hoeller et al. 2023] "Resilient Legged Local Navigation ... Compromised Perception" — https://arxiv.org/pdf/2310.03581 — used in: iteration_1 (term 3)
- [2023] "Implicit Obstacle Map-driven Indoor Navigation" — https://ar5iv.labs.arxiv.org/html/2308.12845 — used in: iteration_1 (term 3)
- [ICML 2025 poster session] obstacle-density-shift zero-shot benchmarks — https://icml.cc/virtual/2025/session/50267 — used in: iteration_1 (term 3)
- [2026] "Don't Freeze, Don't Crash: Extending the Safe Operating Range of Neural Navigation in Dense Crowds" — https://arxiv.org/pdf/2603.06729 — used in: iteration_2 (term 4)
- [2025] "Dynamic Obstacle Avoidance with Bounded Rationality Adversarial RL" — https://arxiv.org/abs/2503.11467 — used in: iteration_2 (term 4)
- [2025] "Autonomous navigation ... semantic segmentation guided RL" — https://pmc.ncbi.nlm.nih.gov/articles/PMC12824152/ — used in: iteration_2 (term 4)

## Dead ends
- None outright. The two weaker term-3 hits (NavRL drone safety, dynamic-crowd RL) are adjacent-domain (aerial / dynamic crowds, not static forest density) and were not load-bearing — listed for completeness, not relied on.
- Deep-fetch dead end: WebFetch could not be used at all (blanket redirect to an unloadable `ctx_fetch_and_index`); all grounding rests on WebSearch distilled summaries. No claim depends on full-text the search summaries didn't state.

## For the brainstormer
- **Proposed d07 angle (distinct from a likely d06 offline->online warmstart):** privileged-obs **TEACHER -> LIDAR-only STUDENT distillation WITH on-policy correction** (DAgger / RND-DAgger-style targeted queries / DART noise) collected on the **student's own rollouts at the weighted OOD failure densities (0.08-0.16), not just train density 0.04**. Honors immutables (LIDAR-only student, frozen loco, (512,256,128) core; teacher/correction are training-side).
- **Anchor_reference candidates (§4.5):** `privileged_rl` (85.83, the teacher's paradigm and the sharp-cliff case the hybrid targets) +/- `pil_control` (78.72, the BC-distillation paradigm). Both are single-seed B0 but non-provisional -> numerically usable; `max(referenced means)` ~ 85.83. (offline_rl is the only 3-seed anchor but is a weaker/different mechanism.)
- **The central test kkanbu insists on (design the analysis for it):** coverage != invariance. Beating the OOD tail is NOT sufficient evidence — the slot must distinguish a genuinely **density-invariant LIDAR circuit** from a **memorized union of densities** the on-policy queries happened to cover. Build an ablation that holds query-density coverage fixed while toggling the invariance head.
- **The one invariance-INDUCING lever (kkanbu's flagged component):** an APRL-style **attention / auxiliary perception head** around the core MLP, ideally a density-invariant LIDAR encoding (cf. distance-sorted KNN obstacle slots + bounded summary scalars, arXiv 2603.06729) that decorrelates features from training density by construction — the part most likely to buy invariance over mere coverage. Aux heads around the immutable core are explicitly allowed (§5, §12.8).
- **Theory hook for the writeup:** asymmetric-AC MSE decomposition — the privileged critic kills the *critic's* aliasing term (arXiv 2509.26000) but leaves the LIDAR-only *actor* free to memorize density; that asymmetry is the mechanistic reason a privileged baseline can have a sharp OOD cliff, and the reason on-policy correction + an invariance head (acting on the actor's perception) are the complementary fixes.
- **Multi-seed caveat:** four of five paradigm anchors are single-seed; any d07 result must run the full 1+2 seed protocol and clear the +/-0.3 pp determinism floor before a sub-2 pp claim against `privileged_rl` counts.
