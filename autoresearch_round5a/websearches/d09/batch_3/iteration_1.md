# Iteration 1 — Stream `d09`, Batch 3

## kkanbu's request
(verbatim) kkanbu reasoned that B1 (perception↔avoidance decoupled; shared-trunk aux steals
control gain) and B2 (downstream filter dead; no topological-flip event class to commit to)
together point away from the L/R sign-commitment framing and toward the surviving smoking gun —
braking collapses and the turn-away gradient halves in clutter — i.e. a **closing-speed /
clearance-awareness (TTC) problem**, weighted toward open question #2. Its instinct: find a
mechanism that enters WITH a gradient into the representation (not a post-hoc filter) while
sitting in an auxiliary module AROUND the frozen core. The discovery question: can the braking
law be restored at high density by making closing-speed a first-class, density-invariant signal.

Suggested 3 terms (push hardest on 1 & 2; 3 is corroboration):
1. "time-to-contact gating reactive obstacle avoidance reinforcement learning braking"
2. "permutation-invariant set encoding LIDAR navigation distance-sorted KNN obstacle density generalization"
3. "clearance-aware velocity modulation legged robot navigation closing speed reward shaping out-of-distribution"

## Search terms used
1. "time-to-contact gating reactive obstacle avoidance reinforcement learning braking"
2. "permutation-invariant set encoding LIDAR navigation distance-sorted KNN obstacle density generalization"
3. "clearance-aware velocity modulation legged robot navigation closing speed reward shaping out-of-distribution"

## Findings

### Term 1: "time-to-contact gating reactive obstacle avoidance reinforcement learning braking"
- [Apple ML Research] "Safe Real-World RL for Mobile Agent Obstacle Avoidance" — combines RL + search-based online trajectory planning + automatic emergency intervention (AEB); the **RL learns search heuristics to REDUCE how often AEB fires**, i.e. the emergency-brake is a downstream safety layer the policy learns to avoid triggering. URL: https://machinelearning.apple.com/research/safe-real-world
- [—] "Autonomous Vehicle Collision Avoidance w/ Racing Parameterized DRL" — AV stacks use time-to-collision / stop / evade risk metrics to repel from obstacles (TTC as a control-shaping risk signal). URL: https://arxiv.org/html/2604.16702v1
- [Apple] note: downstream AEB is exactly the B2-falsified shape; the transferable idea is TTC as a *risk signal the policy is trained against*, not a post-hoc trigger.

### Term 2: "permutation-invariant set encoding LIDAR ... density generalization"
- [ECCV 2024] "Rethinking LiDAR Domain Generalization: Single Source as Multiple Density Domains" (2312.12098) — proposes a **Density Discriminative Feature Embedding (DDFE)** + density augmentation. KEY COUNTERPOINT to open-Q#1: the field's winning move for density DG is NOT pure permutation-invariance-by-construction; it is a lightweight module that **extracts density-DISCRIMINATIVE features** (recognize density as a learnable feature) plus exposure to a broader density spectrum. URL: https://arxiv.org/pdf/2312.12098
- [—] PointNet-family note: max-pooling symmetric aggregation gives permutation-invariant global reps directly from unordered LIDAR points; DGCNN/KPConv build KNN graphs in feature space (the distance-sorted-KNN-slots idea has direct precedent). URL: https://arxiv.org/pdf/2312.12098
- Caveat: DDFE's density augmentation = expanding the training density spectrum, which would brush the immutable single-δ/no-curriculum constraint; only the architectural DDFE (not the augmentation) is importable here.

### Term 3: "clearance-aware velocity modulation legged robot ... closing speed"
- [Zhang/He 2024, ABS] "Agile But Safe: Learning Collision-Free High-Speed Legged Locomotion" (2401.17583) — **dual-policy**: an agile policy + a recovery policy, switched by a **learned control-theoretic reach-avoid value network** that evaluates spatial safety margins and simultaneously guides the recovery (braking/evade) policy. This is a TRAINED-IN clearance-gated speed modulator (parallel circuit, not a downstream filter) — the direct precedent for restoring the collapsed braking law. URL: https://arxiv.org/pdf/2401.17583
- [—] "Omni-Perception: Omnidirectional Collision Avoidance for Legged Locomotion" (2505.19214) — combines the external velocity command with a dynamically computed avoidance velocity that pushes away from nearby obstacles (clearance-coupled velocity blending). URL: https://arxiv.org/pdf/2505.19214
- [Frontiers 2023] "Velocity range-based reward shaping for map-less LiDAR navigation" — reward-shaping on velocity range for LiDAR DRL nav. URL: https://www.frontiersin.org/journals/neurorobotics/articles/10.3389/fnbot.2023.1210442/full

## Interpretation (1-3 sentences)
The strongest lead is ABS's **reach-avoid value network** — a control-theoretic, trained-in
clearance/closing-speed critic that gates a recovery (braking) behavior as a PARALLEL circuit,
which both targets the d09 smoking gun (collapsed braking at high δ) and respects the B1 lesson
(parallel/isolated, doesn't steal goal-circuit gain) and the B2 lesson (a gradient-bearing
critic, not a post-hoc filter). The density-DG literature (DDFE) cautions that pure
permutation-invariance-by-construction is NOT the field's winning density-generalization move —
density-discriminative features beat it — which weakens open-Q#1's invariance-by-construction bet.
