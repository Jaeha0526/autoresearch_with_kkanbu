# Websearch Report — Stream `privileged_rl`, Batch 1

**Stream**: privileged_rl
**Batch**: 1
**Total iterations**: 1
**Total WebSearch calls**: 3
**Total WebFetch calls**: 2 attempted / 0 successful (tooling unavailable — see note)
**Cap hit**: no

## Conversation trace with kkanbu

### Turn 1
**kkanbu asked for** (returned `ENOUGH` at top, then supplied terms; closing taste-signal: delta=0.16 is the deliberate OOD control cell, lift must come from a transferable circuit not bought coverage; prioritize critic-asymmetry + clearance-shaped reward as cheapest reliable routes; treat distillation as fallback because it risks eroding mid-densities):
- asymmetric actor-critic privileged information critic generalization OOD navigation
- reward shaping dense obstacle avoidance clearance penalty quadruped clutter
- action history vs recurrent / frame-stack partial observability LIDAR navigation

**Search resolution**:
- Term 1 -> [see iteration_1.md](iteration_1.md)
  - Key finding: privileged signals beyond full state can be added to the critic with unbiased gradients, but help **only if they pass an informativeness test** (dependence-based pre-training + value-prediction post-hoc); asymmetric AC gave +35.5% zero-shot OOD generalization on DMControl-GB. [cite: arXiv:2509.26000]
- Term 2 -> [see iteration_1.md](iteration_1.md)
  - Key finding: high-density failure is fine-grained clearance/collision behavior; clearance-aware constraints (CBF/duality) and collision-penalty shaping target the tight-gap regime specifically. [cite: arXiv:2212.14199, arXiv:2002.04109]
- Term 3 -> [see iteration_1.md](iteration_1.md)
  - Key finding: frame-stacking k history frames is the simplest POMDP fix but cannot capture long-range dependencies; recurrence generalizes better to unseen obs — so k is a cheap knob with diminishing returns. [cite: arXiv:2508.00046, arXiv:2202.11512]

(kkanbu signaled ENOUGH on turn 1; no turn 2 — loop closed after grounding the searches.)

## Citations summary
- [Pinto et al. 2017] "Asymmetric Actor Critic for Image-Based Robot Learning" — https://www.researchgate.net/publication/320486930_Asymmetric_Actor_Critic_for_Image-Based_Robot_Learning — iteration_1, Term 1
- [Informed Asymmetric Actor-Critic 2026] "Leveraging Privileged Signals Beyond Full-State Access" (arXiv:2509.26000, ICML 2026) — https://arxiv.org/abs/2509.26000 — iteration_1, Term 1
- [Resilient Legged Local Navigation 2023] "Learning to Traverse with Compromised Perception End-to-End" (arXiv:2310.03581) — https://arxiv.org/pdf/2310.03581 — iteration_1, Term 1
- [Hierarchical RL for Quadrupedal Robots 2025] MDPI Sensors 25(5):1565 — https://www.mdpi.com/1424-8220/25/5/1565 — iteration_1, Term 2
- [Walking in Narrow Spaces 2022] "Safety-critical Locomotion Control... Duality-based Optimization" (arXiv:2212.14199) — https://arxiv.org/abs/2212.14199 — iteration_1, Term 2
- [On Reward Shaping for Mobile Robot Navigation 2020] (arXiv:2002.04109) — https://arxiv.org/pdf/2002.04109 — iteration_1, Term 2
- [Benchmarking Partial Observability in RL 2025] (arXiv:2508.00046) — https://arxiv.org/pdf/2508.00046 — iteration_1, Term 3
- [Mapless Navigation via DRL 2022] (arXiv:2202.11512) — https://arxiv.org/pdf/2202.11512 — iteration_1, Term 3

## Dead ends
- None. All three terms returned usable results. (WebFetch deepening was blocked by unavailable tooling, not by empty searches.)

## For the brainstormer
- **Aim the whole modification at the delta=0.16 cell.** It is the only meaningful headroom (64%, weight 2.5); delta<=0.12 are near-ceiling. Success metric: "lift delta=0.16 without dropping delta<=0.12 below their current 89-100%."
- **Cheapest, lowest-risk lever = enrich the privileged critic (stay in asymmetric-AC).** Informed-AAC (arXiv:2509.26000) shows you may feed the critic privileged signals *beyond* current `privileged_state` (e.g. dense-obstacle geometry / nearest-k clearance distances) with unbiased gradients — but only informative ones help. Select the added privileged feature(s) by their dependence/value-prediction informativeness, i.e. features that disambiguate exactly where the LIDAR-only actor is blind at high density.
- **Second lever = clearance-aware reward shaping that "bites" only at tight gaps.** A graded clearance/collision penalty active near obstacles (motivated by CBF/duality narrow-space work, arXiv:2212.14199) targets the high-density failure mode while leaving near-saturated easy densities undistorted.
- **Action-history k is a cheap third knob but unlikely to close a 25-pt cliff alone.** POMDP benchmarks show frame-stacking has diminishing returns vs. recurrence; the anchor already uses k=3. Treat k as a secondary single-axis variable, not the headline change.
- **Treat privileged-obs distillation as the FALLBACK, not the first move** (kkanbu's explicit taste): heavier paradigm switch, more likely to erode the strong mid-densities.
- **Single-axis discipline (per §4.5 + anchor-provenance memory):** the anchor was produced via optuna best_params + restore, so the batch-1 A/B must mutate the *real* recipe (critic privileged-feature set OR clearance-penalty term OR k), changing one mechanism so the result is attributable. Avoid bundling several knobs.
