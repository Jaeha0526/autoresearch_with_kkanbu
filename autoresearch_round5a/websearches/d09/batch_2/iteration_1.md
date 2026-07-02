# Iteration 1 — Stream `d09`, Batch 2

## kkanbu's request
kkanbu committed d09-B2 to **Territory (b): directly target the committed
goal-following control circuit**. Verbatim:

> "Territory (b) — directly target the committed goal-following control circuit.
> And I want to be clear about why, because the reason matters more to me than
> the pick. B1 didn't just fail; it handed us a mechanism, and the mechanism is
> the real result. The forensics said something I find genuinely beautiful: the
> avoidance competence doesn't live in instantaneous LIDAR perception, it lives
> in a high-gain committed control circuit. Perception fidelity and avoidance
> behavior were *decoupled* — the aux learned occupancy completion cleanly and
> the policy still drove into trees. ... The density-invariance I actually care
> about appears to live in the control circuit, not the representation. (a) is
> tempting because it's the disciplined ablation ... but I think isolation would
> only buy us a null: a perceptual aux that no longer hurts and also doesn't
> help, because the forensics already told us perception fidelity isn't the
> bottleneck. ... The MAF/§13.6 'forced forward motion as implicit commitment'
> note rhymes with this independently ... One constraint I'd hold the
> brainstormer to: whatever protects/amplifies committed goal-following must do
> it WITHOUT a shared-trunk gradient that re-steals control gain the way B1 did
> — that's the failure mode we just paid to learn. And the falsifier should be
> sharp: does it move the OOD-tail collision rate (the 0.16 number), not just
> composite. If it can't beat OFF's 77.6 / 69%, the committed-control hypothesis
> is wrong and I want to know that cleanly."

kkanbu did not enumerate explicit search terms; I derived 3 to harden territory
(b) along its two named axes (commitment/decision-stability, and
gain-protection-without-shared-trunk-interference).

## Search terms used
1. "decision commitment hysteresis policy oscillation goal-directed navigation reinforcement learning"
2. "gradient interference auxiliary task control gain protection multi-task PCGrad gradient surgery"
3. "goal-conditioned policy behavioral commitment temporal abstraction options navigation obstacle avoidance"

## Findings

### Term 1: commitment / hysteresis / oscillation
- [Chen et al. 2021] "Addressing Action Oscillations through Learning Policy Inertia (PIC)" — a generic plug-in controller giving an adaptive optimality/smoothness trade-off; directly operationalizes "behavioral commitment" as policy inertia. URL: https://arxiv.org/abs/2103.02287
- [Kontoudis & Vamvoudakis 2022] "Hysteresis-Based RL (HyRL)" — hybrid control that prevents policies getting stuck around critical points / topological obstructions (e.g. symmetric left/right around an obstacle); commitment as hysteresis. URL: https://arxiv.org/pdf/2204.00654
- [2025] place-field / goal-directed-navigation RL models — agents develop a STABLE goal-directed trajectory over trials (commitment emerges from value, not perception). URL: https://arxiv.org/pdf/2601.03520
- No-usable: the biorxiv "hidden navigational states" decoding papers (neuroscience, not actionable for a policy design).

### Term 2: gradient interference / gain protection
- [Yu et al. 2020] "Gradient Surgery for Multi-Task Learning (PCGrad)" — projects each task gradient onto the normal plane of any CONFLICTING gradient (negative cosine), removing destructive interference while keeping positive sharing; model-agnostic, proven in RL (MT10/MT50 + SAC). This is the canonical tool to let an aux coexist WITHOUT re-stealing the control gradient — directly answers kkanbu's non-negotiable constraint. URL: https://arxiv.org/pdf/2001.06782
- [2025] "Gradient surgery based on convolutional filter grouping for multi-task panoptic driving perception" — recent extension of PCGrad-style surgery to a driving-perception multi-task net. URL: https://www.sciencedirect.com/science/article/abs/pii/S092523122501464X

### Term 3: goal-conditioned commitment / temporal abstraction / composition
- [DAAC] "Danger-Aware Adaptive Composition" — composes two SEPARATELY DRL-trained agents (obstacle-avoidance + goal-reaching) into one navigator with no retraining — an architecture-level way to keep the goal-following circuit ISOLATED from the avoidance circuit (no shared trunk to steal gain). (surfaced in search summary)
- [Nasiriany et al. 2019] "Planning with Goal-Conditioned Policies" — goal-conditioned policies as implicit models the planner commits over; temporal abstraction = commitment to subgoals. URL: https://arxiv.org/abs/1911.08453
- [2025] "Option-aware Temporally Abstracted Value for Offline GCRL" — options/temporal-abstraction give committed multi-step behavior (vs memoryless flip-flop). URL: https://arxiv.org/abs/2505.12737

## Interpretation (1-3 sentences)
Two complementary literatures cleanly support territory (b): (i) a *commitment/
decision-stability* line (Policy Inertia, Hysteresis-RL, temporal-abstraction/
options) that gives concrete mechanisms to amplify committed goal-following, and
(ii) a *gradient-protection* line (PCGrad gradient surgery; DAAC separate-branch
composition) that satisfies kkanbu's hard constraint — protect/amplify
committed control WITHOUT a shared-trunk gradient re-stealing the control gain
the way B1's aux did. The DAAC separate-agent-composition idea is the strongest
"isolate the goal-following circuit" architectural precedent.
