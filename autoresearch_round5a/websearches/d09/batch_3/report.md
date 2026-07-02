# Websearch Report — Stream `d09`, Batch 3

**Stream**: d09
**Batch**: 3
**Total iterations**: 3 (kkanbu ENOUGH at turn 3)
**Total WebSearch calls**: 6
**Total WebFetch calls**: 5 (2 PDF fetches failed to parse → re-fetched as HTML/abstract)
**Cap hit**: no (3 of 5 iterations used)

## Conversation trace with kkanbu

### Turn 1 — frame the search after two falsifications
**kkanbu asked for**:
- "time-to-contact gating reactive obstacle avoidance reinforcement learning braking"
- "permutation-invariant set encoding LIDAR navigation distance-sorted KNN obstacle density generalization"
- "clearance-aware velocity modulation legged robot navigation closing speed reward shaping out-of-distribution"

kkanbu's read: B1 (perception↔avoidance decoupled, aux steals control gain) + B2 (downstream
filter dead, no topological-flip event to commit) ⇒ the L/R sign-commitment framing is the wrong
lever; the surviving smoking gun is collapsed braking + halved turn-gradient in clutter = a
closing-speed/clearance (TTC) problem. Wants a mechanism with a gradient INTO the representation,
in an auxiliary module AROUND the frozen core.

**Search resolution** ([see iteration_1.md](iteration_1.md)):
- TTC term → Key finding: AV stacks use time-to-collision as a control-shaping risk signal, but
  the legged precedent (Apple) keeps emergency-braking DOWNSTREAM (B2-shape). [cite: https://machinelearning.apple.com/research/safe-real-world]
- Density-DG term → Key finding: ECCV2024 DDFE shows the field's winning density-generalization
  move is density-DISCRIMINATIVE embedding + augmentation, NOT permutation-invariance-by-construction
  — weakens open-Q#1's invariance bet. [cite: https://arxiv.org/pdf/2312.12098]
- Clearance term → Key finding (STRONGEST LEAD): ABS "Agile But Safe" gates speed via a learned
  control-theoretic REACH-AVOID VALUE network driving a parallel recovery/braking policy — a
  trained-in clearance-gated braking modulator. [cite: https://arxiv.org/pdf/2401.17583]

### Turn 2 — pin the implementation + test offline feasibility
**kkanbu asked for** (run #1 FIRST as the load-bearing feasibility check):
- "control barrier function value learning offline imitation behavior cloning closing-speed" (RUN FIRST)
- "reach-avoid value function auxiliary head frozen policy braking gate parallel branch gradient isolation"
- "density discriminative feature embedding architectural ablation without augmentation point cloud"

kkanbu's tell: "I'm deliberately not declaring ENOUGH yet … the offline-trainability question is
exactly the kind of thing my Occam instinct would want to wave past — and that's the tell I distrust."

**Search resolution** ([see iteration_2.md](iteration_2.md)):
- Offline-CBF term → Key finding (FEASIBILITY = YES): V-OCBF learns a CBF safety value purely from
  offline demos, model-free (finite-difference recursion + expectile regression), demonstrated as
  BC+V-OCBF; CCBF learns CQL-style and NEEDS mixed success+collision demos. [cite: https://arxiv.org/html/2512.10822v1 ; https://arxiv.org/html/2505.00908v2]
- Reach-avoid/gradient-isolation term → Key finding: reach-avoid safety filters depend on the
  value GRADIENT (smoothness matters); PPG gives the gradient-isolation template (detached-gradient
  auxiliary value phase that doesn't disturb the policy trunk). [cite: https://arxiv.org/pdf/2112.12288 ; https://vitalab.github.io/article/2020/09/25/Phasic-Policy-Gradient.html]
- DDFE-ablation term → DEAD END (no DDFE-without-augmentation ablation located). [cite: https://arxiv.org/pdf/2307.09788]

### Turn 3 — resolve the fork → ENOUGH
**kkanbu asked for**: nothing (declared ENOUGH). Verdict recorded verbatim in
[iteration_3.md](iteration_3.md): Fork A (safety-value aux head trained INTO BC with PPG-style
detached-gradient isolation, single-axis ON/OFF A/B) over Fork B (parallel/ downstream branch),
because B2 falsified the post-hoc-filter SHAPE itself and "clearance-aware not blind" is an
over-read used to rescue an already-falsified structure.

## Citations summary
- [ABS / Zhang-He 2024] "Agile But Safe: Learning Collision-Free High-Speed Legged Locomotion" (arXiv 2401.17583) — reach-avoid value network gating a parallel recovery/braking policy — https://arxiv.org/pdf/2401.17583 — iteration_1
- [ECCV 2024] "Rethinking LiDAR Domain Generalization: Single Source as Multiple Density Domains" (DDFE) (arXiv 2312.12098) — density-discriminative embedding + density augmentation — https://arxiv.org/pdf/2312.12098 — iteration_1
- [Apple ML] "Safe Real-World RL for Mobile Agent Obstacle Avoidance" — RL learns to reduce AEB triggering (downstream) — https://machinelearning.apple.com/research/safe-real-world — iteration_1
- [—] "Autonomous Vehicle Collision Avoidance w/ Racing Parameterized DRL" (arXiv 2604.16702) — TTC/stop/evade risk metrics — https://arxiv.org/html/2604.16702v1 — iteration_1
- [—] "Omni-Perception: Omnidirectional Collision Avoidance for Legged Locomotion" (arXiv 2505.19214) — command+avoidance velocity blending — https://arxiv.org/pdf/2505.19214 — iteration_1
- [Frontiers 2023] "Velocity range-based reward shaping for map-less LiDAR navigation" — https://www.frontiersin.org/journals/neurorobotics/articles/10.3389/fnbot.2023.1210442/full — iteration_1
- [V-OCBF 2025] "Learning Safety Filters from Offline Data via Value-Guided Offline CBFs" (arXiv 2512.10822) — offline model-free CBF value, BC-compatible — https://arxiv.org/html/2512.10822v1 — iteration_2
- [CCBF 2025] "Learning Conservative Neural Control Barrier Functions from Offline Data" (arXiv 2505.00908) — CQL-style CBF, needs mixed success+collision demos — https://arxiv.org/html/2505.00908v2 — iteration_2
- [2022] "End-to-End Imitation Learning with Safety Guarantees using CBFs" (arXiv 2212.11365) — https://arxiv.org/pdf/2212.11365 — iteration_2
- [Hsu et al, RSS 2021] "Safety and Liveness Guarantees through Reach-Avoid RL" (arXiv 2112.12288) — reach-avoid value; filter uses value gradient — https://arxiv.org/pdf/2112.12288 — iteration_2
- [PPG] "Phasic Policy Gradient" — detached-gradient auxiliary value phase (gradient isolation) — https://vitalab.github.io/article/2020/09/25/Phasic-Policy-Gradient.html — iteration_2
- [2023] "Density-invariant Features for Distant Point Cloud Registration" (arXiv 2307.09788) — density-invariant descriptors (dead-end probe) — https://arxiv.org/pdf/2307.09788 — iteration_2

## Dead ends
- "permutation-invariance-by-construction for density generalization" → the ECCV2024 DDFE result
  argues the field's winning move is density-DISCRIMINATIVE features + augmentation, not pure
  invariance-by-construction. Weakens (does not kill) B2-part-7's KNN-set-encoding open question.
- "DDFE architectural ablation without augmentation" → no such ablation located; could not isolate
  how much the embedding carries without the (immutably-barred) density augmentation.
- Downstream offline-CBF QP filters (V-OCBF, CCBF as deployed) → same SHAPE as the B2-falsified
  post-hoc filter; importable as an OBJECTIVE/value-learner, NOT as a deployment pattern.

## For the brainstormer
- **kkanbu's committed slot (Fork A)**: add a **clearance / closing-speed SAFETY-VALUE auxiliary
  head trained INTO the BC objective** around the frozen (512,256,128) core — a reach-avoid /
  control-barrier value learned from the demos (incl. collision trajectories) that SHAPES the
  braking/turn law during training. Single-axis A/B = safety head ON vs OFF, everything else fixed.
  Reject the parallel/downstream branch (Fork B): B2 already falsified the post-hoc-filter SHAPE;
  "clearance-aware not blind" is an over-read to rescue it.
- **Mechanism precedents to cite**: ABS reach-avoid value (2401.17583) for the clearance-gated
  braking concept; V-OCBF (2512.10822) + CCBF (2505.00908) for **offline/BC trainability of the
  safety value** (CCBF explicitly NEEDS mixed success+collision demos — which this project's data
  has); Hsu RSS2021 (2112.12288) for the reach-avoid value formulation (filter uses value GRADIENT
  → value smoothness matters).
- **The B1 capacity-theft guard is the load-bearing design detail**: use **PPG-style
  detached-gradient / phasic isolation** (vitalab PPG note) so the safety head shapes the circuit
  WITHOUT the shared-trunk gradient that sank B1's occupancy aux. The ON/OFF A/B is the control
  that distinguishes "aux head shaped the circuit" from "trunk capacity reshuffled."
- **Sharp falsifier (kkanbu's exact words)**: δ=0.16 braking restored ≥ **+4pp WITHOUT giving back
  δ=0.12**, weighted composite beats **77.6**, and the gain is **OOD-concentrated**. A uniform lift
  or any low-density regression = window-slide / capacity reshuffle, NOT a density-invariant safety
  circuit — falsified.
- **Target the measured smoking gun, not the sign-flip**: the B2 mechanism analysis is the design
  spec — restore vx-braking at the ~0.75 m danger shell (0.86-with-brake@δ0.04 vs ~0.95
  no-brake@δ0.16) and the halved turn-away gradient (d|vyaw|/ddist −0.120→−0.061). The aux value's
  job is to re-couple speed/turn to clearance at high density.
- **Distinctness note (vs d08 / vs B1)**: d08 owns density-invariance-via-encoder; this slot owns a
  density-coupled SAFETY-VALUE that shapes CONTROL (braking/turn), not perception fidelity (B1's
  falsified bet). Frame it as control-shaping, not representation reconstruction.
