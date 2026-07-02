# Websearch Report — Stream `d09`, Batch 2

**Stream**: d09
**Batch**: 2
**Total iterations**: 2 (turn 1 = territory pick + 3 searches; turn 2 = ENOUGH)
**Total WebSearch calls**: 3
**Total WebFetch calls**: 0 (WebFetch unavailable this run — WebSearch summaries only)
**Cap hit**: no (stopped on ENOUGH at turn 2, not the 5-iteration cap)
**kkanbu unreachable events**: 0 (REACHABLE; profile `scientist`; learn=False; single reused session `65a06997-a456-434a-b930-834783ef601a`)

## Conversation trace with kkanbu

### Turn 1 — territory selection + hardening searches
**kkanbu picked Territory (b)**: directly target the **committed goal-following
control circuit** the d09-B1 forensics implicated, NOT another perceptual
auxiliary. Rationale (its taste): B1's real result was the *mechanism* —
avoidance competence lives in a high-gain committed control circuit, decoupled
from perceptual fidelity; the density-invariance we want lives in CONTROL, not
representation. It explicitly rejected (a) pathway-isolation-of-the-perceptual-aux
as "only buys a null" and (c) a fresh unrelated idea. **Hard constraint**:
whatever protects/amplifies committed goal-following must do so WITHOUT a
shared-trunk gradient that re-steals control gain (the B1 failure mode). kkanbu
gave no explicit terms, so I derived 3 along its two axes (commitment/
decision-stability; gain-protection-without-interference).

**Search resolution**:
- Term 1 "decision commitment hysteresis policy oscillation goal-directed navigation RL" → [see iteration_1.md](iteration_1.md)
  - Key finding: Policy Inertia (PIC) and Hysteresis-RL (HyRL) operationalize behavioral commitment / decision-stability as a plug-in lever. [cite: https://arxiv.org/abs/2103.02287 , https://arxiv.org/pdf/2204.00654]
- Term 2 "gradient interference auxiliary task control gain protection PCGrad gradient surgery" → [see iteration_1.md](iteration_1.md)
  - Key finding: PCGrad projects conflicting (negative-cosine) gradients onto the normal plane — the canonical tool to let an aux coexist WITHOUT re-stealing the control gradient. [cite: https://arxiv.org/pdf/2001.06782]
- Term 3 "goal-conditioned policy behavioral commitment temporal abstraction options navigation obstacle avoidance" → [see iteration_1.md](iteration_1.md)
  - Key finding: DAAC composes SEPARATELY-trained obstacle-avoidance + goal-reaching agents (architecture-level isolation, no shared trunk); options/temporal-abstraction give committed multi-step behavior. [cite: https://arxiv.org/abs/2505.12737 , https://arxiv.org/abs/1911.08453]

### Turn 2 — closure (ENOUGH)
**kkanbu replied ENOUGH** (verbatim in [iteration_2.md](iteration_2.md)). Final
committed design: **HyRL-style hysteresis on the velocity command** as the
PRIMARY commitment module (single-axis lever for the symmetric
left/right-around-obstacle topological flip-flop), with **PCGrad** as protection
*iff* an aux objective shares a gradient path; **DAAC separate-branch
composition** held in reserve (cleaner isolation but a confounding second axis).
**Sharp falsifier**: δ=0.16 OOD-tail collision must improve over OFF's 69% by
≥5 points AND composite must beat 77.6, with the gain concentrated at the OOD
tail (coverage-vs-commitment control).

## Citations summary
- [Chen et al. 2021] "Addressing Action Oscillations through Learning Policy Inertia (PIC)" — https://arxiv.org/abs/2103.02287 — used in: iteration_1 (Term 1)
- [Kontoudis & Vamvoudakis 2022] "Hysteresis-Based RL (HyRL): Robustifying RL Control Policies via Hybrid Control" — https://arxiv.org/pdf/2204.00654 — used in: iteration_1 (Term 1) [PRIMARY mechanism precedent]
- [2025] "RL Model for Mapping and Goal-Directed Navigation Using Multiscale Place Fields" — https://arxiv.org/pdf/2601.03520 — used in: iteration_1 (Term 1)
- [Yu et al. 2020] "Gradient Surgery for Multi-Task Learning (PCGrad)" — https://arxiv.org/pdf/2001.06782 — used in: iteration_1 (Term 2) [protection precedent]
- [2025] "Gradient surgery based on convolutional filter grouping for multi-task panoptic driving perception" — https://www.sciencedirect.com/science/article/abs/pii/S092523122501464X — used in: iteration_1 (Term 2)
- [Nasiriany et al. 2019] "Planning with Goal-Conditioned Policies" — https://arxiv.org/abs/1911.08453 — used in: iteration_1 (Term 3)
- [2025] "Option-aware Temporally Abstracted Value for Offline GCRL" — https://arxiv.org/abs/2505.12737 — used in: iteration_1 (Term 3)
- [DAAC] "Danger-Aware Adaptive Composition" (separate obstacle-avoidance + goal-reaching agent composition) — surfaced via Term-3 search summary (no direct arxiv URL returned) — used in: iteration_1 (Term 3)

## Dead ends
- Term 1's neuroscience hits (biorxiv "hidden goal-directed navigational states" decoding, 2025.11.13.688348) — descriptive decoding of brain states, not actionable for a policy-design lever; excluded.

## For the brainstormer
- **Committed territory: (b) — amplify/protect the COMMITTED GOAL-FOLLOWING CONTROL CIRCUIT**, not another perceptual aux. d09-B1's forensics showed avoidance competence lives in a high-gain committed control circuit (decoupled from perception), so density-invariance is hunted in CONTROL, not representation.
- **PRIMARY instantiation kkanbu leans to: HyRL-style hysteresis on the velocity command** — a commitment module layered AROUND the immutable core MLP (512,256,128). Preferred over generic policy-inertia (PIC) because hysteresis targets the *topological* symmetric-left/right-around-obstacle flip-flop specifically, not blanket smoothing — keeping any surviving gain attributable to genuine commitment (Chollet "coverage masks competence" guard). Precedent: HyRL (2204.00654); PIC (2103.02287) is the fallback/related lever.
- **HARD design constraint (load-bearing, the B1 lesson): no shared-trunk gradient that re-steals control gain.** If the slot adds any aux objective sharing a gradient path with the control trunk, use **PCGrad gradient surgery** (2001.06782) to project away conflicting components. If it adds a parallel circuit, **DAAC-style separate-branch composition** is the isolation precedent — but kkanbu holds DAAC in reserve (it adds a confounding second axis; a pure hysteresis/commitment lever is the cleaner single-axis test).
- **SHARP falsifier (anchorless bar): δ=0.16 OOD-tail collision rate must improve over OFF's 69% success by ≥5 points AND the weighted composite must beat 77.6**, with the gain CONCENTRATED at the OOD tail (coverage-vs-commitment control). If commitment helps in-distribution (δ=0.04) but collapses on the tail, the hypothesis is dead — that asymmetry is the whole test.
- **Baseline to beat / A-B partner**: the d09-B1 OFF arm (LIDAR-Attention + 3-step action-history velocity student, composite 77.6, 69% @ δ=0.16) is the strong reference. Single-axis A/B = add the hysteresis/commitment module to that exact baseline, everything else fixed.
- **Distinctness**: d08 owns density-invariance-via-encoder; d09 owns the control-circuit/committed-action invariant — keep the framing on commitment/decision-stability, not on a density-reweighted or geometry-predicting encoder (the latter is the falsified B1 territory).
