# Websearch Report — Stream `d10`, Batch 3

**Stream**: d10 (tuning within constraint)
**Batch**: 3
**Total iterations**: 2 (1 search iteration + 1 ENOUGH-close)
**Total WebSearch calls**: 3
**Total WebFetch calls**: 3 (1 PDF returned raw binary/unparseable; 1 ACM 403; 1 arXiv /abs/ HTML parsed but abstract-only)
**Cap hit**: no (kkanbu returned ENOUGH on turn 2)

> **Tooling note (honesty):** WebFetch is only partially usable in this
> environment — arXiv `/pdf/` targets return raw binary (unparseable), paywalled
> HTML (ACM) returns HTTP 403, and arXiv `/abs/` pages parse but expose only the
> abstract (reward forms live in the PDF body). No page-body content was
> fabricated; every citation resolves to a URL surfaced by WebSearch in
> iteration_1.md. kkanbu was reachable for both turns (profile `scientist`,
> learn=False, single session e82abbff-1659-4c85-b490-52e4f74db9d4).

## Re-target context (per §12.7 + orchestrator)
d10-B3 re-targets the cross-stream CHAMPION **d07-B1 armA = 87.28±0.56** (privileged-
teacher → LIDAR-student DAgger distillation). `index.md` logs a TIE with d11-B2 =
87.96±0.83 (DAgger-beta sweep on the same lineage). d10's own lineage (PPO closing-
speed reward-shaping) sits at 84.30–84.80, ~3pp below champion; its binding ceiling is
the δ=0.16 collision tail. **STRATEGIC TENSION flagged for the brainstormer** (see below):
the TTC-decel lever is a PPO REWARD-SHAPING lever and does not obviously transfer to a
BC/DAgger distillation champion.

## Conversation trace with kkanbu

### Turn 1
**kkanbu asked for**:
- "inverse time-to-collision reward shaping legged robot navigation reinforcement learning"
- "jerk limit deceleration budget frozen hierarchical locomotion controller quadruped tip-over"
- "emergency braking fall avoidance quadruped Go1 commanded deceleration limit"

(kkanbu explicitly did NOT call ENOUGH — gated on resolving (a) the inverse-TTC gate form
and (b) bounding the frozen loco controller's absorbable-decel/jerk budget.)

**Search resolution**:
- term 1 → [iteration_1.md](iteration_1.md)
  - Key finding: TTC-as-risk-signal confirmed (Tfresh); a LEGGED-RL precedent (PPL 2025) shapes a POST-COLLISION VELOCITY reward + collision penalties; Nature 2025 uses an EXPONENTIAL proximity penalty as a smooth gate alternative. [cite: https://arxiv.org/abs/2508.09950 ; https://www.nature.com/articles/s41598-025-17740-5 ; https://dl.acm.org/doi/abs/10.5555/3545946.3598797]
- term 2 → [iteration_1.md](iteration_1.md)
  - Key finding (gap b): no published quadruped decel constant, but a METHOD family — bound command SMOOTHNESS/jerk (Lipschitz-Constrained Policy) or a HARD control-limit (control-limited DDP; QP friction/torque limits trade off motion to preserve stability), i.e. the low-level QP clips an over-aggressive decel command and the residual tips the robot. [cite: https://www.frontiersin.org/journals/robotics-and-ai/articles/10.3389/frobt.2020.00048/full ; https://arxiv.org/pdf/2010.00411]
- term 3 → [iteration_1.md](iteration_1.md)
  - Key finding: DEAD END for legged robots — only automotive AEB (situation-gated decel cap, UN ECE R152 ~5 m/s²); no quadruped constant. Confirms the loco budget must be MEASURED empirically. [cite: https://autowarefoundation.github.io/autoware_universe/main/control/autoware_autonomous_emergency_braking/]

### Turn 2 — kkanbu replied `ENOUGH`
([iteration_2.md](iteration_2.md)) Reason: both gates are answered to slot-design level.
Gap (a) form confirmed (TTC = range/closing-speed; exponential proximity as the smooth
alternative), coefficient to be PILOTED not borrowed. Gap (b) honest answer is "measure
the budget empirically"; the LCP/jerk-smoothness reframe is useful but RULED OUT as a
second knob — adding it would be a paradigm/architecture change violating d10's tuning-
by-negation constraint. Slot stays a single-coefficient soft inverse-TTC penalty.

## Citations summary
- [Zhu et al. AAMAS 2023] "Mitigating Imminent Collision for Multi-robot Navigation: A TTC-force Reward Shaping Approach (Tfresh)" — https://dl.acm.org/doi/abs/10.5555/3545946.3598797 — iter 1 term 1 (WebFetch 403)
- [PPL, arXiv 2025] "Point Cloud Supervised Proprioceptive Locomotion RL for Legged Robots in Crawl Spaces" (post-collision velocity reward, collision-state estimation) — https://arxiv.org/abs/2508.09950 — iter 1 term 1 (WebFetch abstract-only)
- [Nature Sci Reports 2025] "Robot movement planning for obstacle avoidance using RL" (exponential proximity penalty) — https://www.nature.com/articles/s41598-025-17740-5 — iter 1 term 1
- [arXiv 1804.10500] "Deep RL to Acquire Navigation Skills for Wheel-Legged Robots" — https://arxiv.org/pdf/1804.10500 — iter 1 term 1
- [Frontiers Robotics & AI 2020] "An Optimization-Based Locomotion Controller for Quadruped Robots Leveraging Cartesian Impedance Control" (QP trades off motion to satisfy physical/torque limits) — https://www.frontiersin.org/journals/robotics-and-ai/articles/10.3389/frobt.2020.00048/full ; https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7805892/ — iter 1 term 2
- [ResearchGate 2023] "A Hierarchical Scheme for Adapting Learned Quadruped Locomotion" — https://www.researchgate.net/publication/376658407 — iter 1 term 2
- [arXiv 2010.00411] "A Feasibility-Driven Approach to Control-Limited DDP" (decel/torque hard constraints) — https://arxiv.org/pdf/2010.00411 — iter 1 term 2
- [Autoware] "Autonomous Emergency Braking (AEB)" (automotive situation-gated decel cap; transfer-limited) — https://autowarefoundation.github.io/autoware_universe/main/control/autoware_autonomous_emergency_braking/ — iter 1 term 3

## Dead ends
- Term 3 "emergency braking ... quadruped Go1 ... deceleration limit" → automotive/elevator AEB only; NO legged-robot decel constant. Useful negative: the absorbable-decel budget cannot be borrowed and must be measured empirically from the frozen controller.
- WebFetch deep-fetch of exact reward coefficients impossible (PDF binary, ACM 403); coefficient magnitude must be PILOTED, not pinned from literature (same conclusion as batch_2).

## For the brainstormer
- **Slot form (kkanbu-confirmed)**: a SINGLE-COEFFICIENT soft **inverse-TTC** penalty gated on short LiDAR range — TTC = closest-beam range / closing-speed; penalty ∝ closing_speed/range (or an EXPONENTIAL proximity gate as the smooth alternative to B2's hard `1[range<1.0m]` indicator). The single A/B axis is the scalar coefficient; PILOT it (small range-sweep), don't pin a literature constant — none transfers.
- **What changed vs B2's FALSIFIED knob**: B2 gated on raw closing-speed MAGNITUDE at a hard range threshold. The kkanbu/B2-part-7 fix is to gate on the CONFLICT SIGNAL itself (rate-of-range-closure / inverse-TTC), so the penalty fires only on genuine-conflict approaches and not on the winnable layouts B2 ruined into braking-tip-over falls.
- **Decel-budget / fall-rate (load-bearing)**: there is NO published quadruped decel constant — the frozen loco controller's absorbable-decel budget must be measured empirically. The field method to keep brakes inside that budget is to bound command SMOOTHNESS/jerk (Lipschitz-Constrained Policy) or use a hard control-limit — but kkanbu RULES THIS OUT as a second knob (it'd be a new mechanism → paradigm/architecture change, violating d10's tuning-by-negation §5/§12.7). So treat jerk-smoothness only as a DIAGNOSTIC FLAG: watch the mirror-image over-braking trap where collisions convert to FALLS (B2's exact failure). Add the explicit FALL-RATE GUARD to the falsifier.
- **Falsifier (carry forward, two-sided + fall guard)**: a genuine fix = δ0.16 success rises ≥+4pp WITHOUT δ0.12 giveback AND WITHOUT low-band (δ0.01–0.08) regression AND without buying δ0.16 in induced falls. The low failure-set overlap (core/union 0.12) says ~68–70 is a rescue/ruin balance, not a wall — selectivity (inverse-TTC gate) is the lever that could net-positive it.
- **STRATEGIC TENSION (escalate)**: §12.7 says d10-B3 re-targets the CHAMPION, which is a privileged-teacher→LIDAR-student DAgger DISTILLATION (d07-B1 armA / d11-B2), NOT a PPO policy. A PPO reward-shaping TTC penalty does not transfer to a BC/DAgger objective. The brainstormer must decide: (i) grind the inverse-TTC lever on d10's OWN pure_rl PPO lineage (the natural home for this lever, but it tops out ~3pp below champion), or (ii) re-target a tunable HYPERPARAMETER of the actual distillation champion (e.g. DAgger query density / beta — but d11-B2 already swept beta), in which case this batch's TTC field context does not apply. This choice is upstream of the search topic and should be resolved before the slot is fixed.
