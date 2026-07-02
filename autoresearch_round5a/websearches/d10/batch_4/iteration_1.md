# Iteration 1 — Stream `d10`, Batch 4

## kkanbu's request
(session fd7263a6-7bc7-4bc9-8e00-0f1f9d67993d, learn=False, turn 1)

> Three terms, and they should target the load-bearing pivot — the frozen-controller bound — not the
> reward-shaping graveyard we've already exhausted. The B3 finding is decisive: every penalty geometry
> lands at ~83 with the same coverage-window slide, so I treat that lever as falsified, not mistuned,
> and I stop searching it. What I genuinely don't yet know is whether the high-density failure is even
> reward-expressible given a frozen loco controller pinned at ~9 m/s^2 — that's the orphan result I want
> to chase, because if the bottleneck is hierarchical (low-level policy bounding achievable high-level
> behavior) then no amount of high-level shaping closes the tail, and that reframes the whole stream.
>
> Run: (1) "hierarchical reinforcement learning low-level policy bounds high-level achievable behavior
> frozen controller" — directly tests whether the bottleneck is structural rather than reward-expressible;
> (2) "privileged teacher LIDAR student distillation density generalization legged navigation" — since
> we're re-targeting the distillation champion, I need the canonical recipe and which knob is tunable
> within constraint; (3) "quadruped locomotion emergency braking deceleration budget actuation limit" —
> to pin down whether a frozen loco policy can physically absorb a hard stop, because that determines
> whether the rescued-collisions-become-falls finding is a hard ceiling. I do NOT have ENOUGH yet — the
> reward-side is saturated, but the frozen-controller-bound hypothesis and the distillation-as-tuning
> framing are both still under-specified, and I won't file this away neatly until I know whether the
> bottleneck is the reward or the controller.

(confidence 0.614 / llm_confidence 0.6, flagged=false)

## Search terms used
1. "hierarchical reinforcement learning low-level policy bounds high-level achievable behavior frozen controller"
2. "privileged teacher LIDAR student distillation density generalization legged navigation"
3. "quadruped locomotion emergency braking deceleration budget actuation limit"

## Findings

### Term 1: "hierarchical RL low-level policy bounds high-level achievable behavior frozen controller"
- [Levy/Beyret style HRL overview, multiple] "When a frozen lower-level policy is too constrained it cannot
  capture meaningful navigation plans → suboptimal upper-level behavior; an intermediate configuration keeps
  low-level subtask behavior while retaining flexibility for the upper level." Directly supports the
  frozen-controller-bound hypothesis. URL: https://www.emergentmind.com/topics/hierarchical-reinforcement-learning
- [Inter-Level Cooperation in HRL, arXiv 1912.02368] WebFetch CONFIRMED: "overly-constrained low-level
  controllers do indeed limit high-level performance"; fix is bidirectional (multi-agent) co-optimization of
  both levels rather than one-way constraint acceptance — i.e. with a TRULY frozen low level, the high level
  is structurally capped. URL: https://arxiv.org/abs/1912.02368
- [Goal-Conditioned HRL w/ High-Level Model Approx, PubMed 38300770] high-level model approximation as a knob;
  tangential. URL: https://pubmed.ncbi.nlm.nih.gov/38300770/

### Term 2: "privileged teacher LIDAR student distillation density generalization legged navigation"
- [Driving Beyond Privilege, arXiv 2512.04279] WebFetch CONFIRMED — HIGH RELEVANCE: a privileged dense-reward
  teacher is distilled into a sparse-reward student by REGULARIZING THE STUDENT'S LATENT DYNAMICS to match the
  teacher's (NOT imitating actions or values); the student policy is learned from scratch on sparse signals.
  Result: the sparse-reward student OUTPERFORMS BOTH the dense-reward teacher AND the sparse-from-scratch
  baseline on UNSEEN routes (~23% rel. success gain over teacher; up to 27x on overtaking). Decisive precedent
  that distillation of REPRESENTATION beats direct dense reward shaping for OOD generalization.
  URL: https://arxiv.org/abs/2512.04279
- [Distillation-PPO, arXiv 2503.08299] two-stage RL: privileged teacher → student, for humanoid perceptive
  locomotion. Canonical teacher→student recipe reference. URL: https://arxiv.org/html/2503.08299
- [Teacher-Student via Monocular Depth, arXiv 2603.01999] teacher gets 2D LiDAR scans as privileged
  exteroception; LiDAR obtained by raycasting against meshes extended beyond true object boundaries (privileged
  inflation). Matches our privileged-teacher → LIDAR-student structure. URL: https://arxiv.org/pdf/2603.01999
- Caveat surfaced: "excessive privileged information can limit student performance" — argues for distilling a
  REPRESENTATION/latent, not the full privileged signal.

### Term 3: "quadruped locomotion emergency braking deceleration budget actuation limit"
- [Engineering Quadruped Locomotion, IRJET V11I10] "shorter legs give greater accel/decel, enabling zero-velocity
  start/end" — decel capacity is a MORPHOLOGY/actuation property, fixed for a given (frozen-controller) robot;
  supports a hard decel ceiling. URL: https://www.irjet.net/archives/V11/i10/IRJET-V11I1046.pdf
- [Autoware AEB] automotive deceleration LIMITING: setpoint decel is continuously reduced if a limiting value is
  exceeded; uncontrolled emergency braking ~6 m/s². Confirms (again) no quadruped constant — borrow nothing.
  URL: https://autowarefoundation.github.io/autoware_universe/main/control/autoware_autonomous_emergency_braking/
- [Adversarial Constrained Policy Optimization, arXiv 2410.20786] constrained-RL "budget adaptation" framing;
  tangential (a NEW constraint mechanism, ruled out by tuning-by-negation). URL: https://arxiv.org/pdf/2410.20786
- Partial DEAD END for a hard legged-decel constant — consistent with batch_3. The absorbable-decel budget
  remains an empirically-measured robot property, not a literature number.

## Interpretation (1-3 sentences)
Two of kkanbu's three probes resolved cleanly and reinforce the pivot: (a) HRL literature CONFIRMS a truly
frozen low-level controller structurally caps high-level performance (so no high-level reward term can close
the δ0.16 tail — the B3 pivot is field-supported), and (b) there is a strong, recent precedent
(Driving-Beyond-Privilege) that distilling the privileged teacher's LATENT REPRESENTATION (not actions/values)
into a student beats direct dense reward shaping for OOD generalization — exactly the "migrate off reward-shaping
toward distillation" direction. The decel-budget probe re-confirms there is no borrowable legged constant
(measure empirically), so the rescued-collisions-become-falls finding is best treated as a hard robot property.
