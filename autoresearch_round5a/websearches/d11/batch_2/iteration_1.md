# Iteration 1 — Stream `d11`, Batch 2

## kkanbu's request

kkanbu committed to a single-knob lever: **tune the on-policy DAgger query mixing ratio
β** — the fraction of student-vs-teacher control during the on-policy rollouts that
generate correction queries. Everything else frozen at d07-B1 armA's DAgger recipe,
teacher = privileged_rl B0, training density pinned at δ=0.04 (no curriculum), single
scalar swept.

Verbatim mechanistic story: "the last-band clutter-commitment failure is a compounding
covariate-shift problem — the student commits to a closing trajectory and crashes on the
final approach because it never saw enough of its OWN near-contact states under
correction. Pushing β toward more student-controlled rollouts forces the teacher to label
exactly those self-induced near-clutter approach states the student actually visits, which
is the on-policy correction channel — better learning signal, not a braking penalty."
kkanbu noted this directly attacks d07's coverage-vs-invariance open question (sweeping
correction strength at FIXED δ=0.04 isolates the correction circuit from query coverage of
denser conditions), kept the falsifier (δ=0.16 ≥~+4pp without giving back low-density
bands), and confirmed orthogonality to d10-B2's reward term ("one shapes WHICH states get
labeled and the other shapes the objective"). llm_confidence 0.62; uncertainty: β-mixing
vs alternatives (query budget, teacher-label aggregation weighting) is technical
extrapolation, not a directly stored preference.

## Search terms used
1. "DAgger beta mixing schedule on-policy correction covariate shift robotics navigation"
2. "on-policy distillation query density invariance vs coverage legged navigation LIDAR"
3. "DAgger teacher relabeling near-collision states sim-to-real quadruped obstacle avoidance"

## Findings

### Term 1: "DAgger beta mixing schedule on-policy correction covariate shift robotics navigation"
- [Ross et al., DAgger canonical] β-mixing is the central DAgger knob: mixture policy
  π_i = β_i·π* + (1−β_i)·π̂_i; β high early (mostly expert, safety), decays so the policy
  encounters its own state distribution. Schedules: indicator, exponential decay, fixed
  constant. Confirms β is the legitimate single scalar to sweep. URL: https://www.roboticscenter.ai/glossary/dagger ; https://www.emergentmind.com/topics/dataset-aggregation-dagger
- [On-policy correction, robotics] DAgger lets the robot make mistakes and observe
  corrective labels in new states absent from ideal-supervisor demos; on-policy methods
  are "more adept at handling covariate shift, especially for critical states such as
  close proximity" — directly the clutter-commitment near-contact regime. URL: https://www.roboticscenter.ai/glossary/dagger
- [Laskey et al. 2017] "DART: Noise Injection for Robust Imitation Learning" — alternative
  to β-mixing: inject noise into the supervisor to broaden the labeled state distribution;
  relevant as the competing single-knob (noise σ) but a different lever than β. URL: https://arxiv.org/pdf/1703.09327
- [Cheng & Boots 2018] "Dynamic Regret ... Adaptive Regularization for On-Policy Robot
  Imitation Learning" — adaptive online-IL regret analysis; supports an adaptive vs fixed
  β schedule framing. URL: https://arxiv.org/pdf/1811.02184
- [Prakash et al. CVPR 2020] "Exploring Data Aggregation in Policy Learning for Vision-
  Based Urban Autonomous Driving" — DAgger aggregation design choices for navigation;
  on-policy aggregation strategy matters for closing the covariate-shift gap. URL: https://openaccess.thecvf.com/content_CVPR_2020/papers/Prakash_Exploring_Data_Aggregation_in_Policy_Learning_for_Vision-Based_Urban_Autonomous_CVPR_2020_paper.pdf

### Term 2: "on-policy distillation query density invariance vs coverage legged navigation LIDAR"
- [Thinking Machines Lab] "On-Policy Distillation" — OPD trains the student on its OWN
  trajectories while the teacher scores student-visited prefixes with dense per-step
  guidance; O(N) bits/episode vs sparse RL. Supports the "more student-controlled rollouts
  = denser correction signal on self-visited states" rationale behind a high-β setting.
  URL: https://thinkingmachines.ai/blog/on-policy-distillation/
- [REASAN, arXiv 2512.09537] "Learning Reactive Safe Navigation for Legged Robots" —
  modular end-to-end LIDAR-based reactive legged navigation; closest in-domain reference
  for LIDAR reactive obstacle behavior, the regime where d11's clutter failures live.
  URL: https://arxiv.org/pdf/2512.09537
- The specific "density-invariance vs coverage" framing is NOT directly addressed in any
  single paper found — confirms d07's open question is novel territory; the β-at-fixed-δ
  sweep is a genuine probe, not a re-derivation of known results.

### Term 3: "DAgger teacher relabeling near-collision states sim-to-real quadruped obstacle avoidance"
- [TRANSIC, arXiv 2405.10315] "Sim-to-Real Policy Transfer by Learning from Online
  Correction" — online human/teacher correction relabels exactly the failure states the
  student visits; mechanistically the same "label the self-induced near-contact states"
  argument kkanbu makes for high-β. URL: https://arxiv.org/html/2405.10315v1
- [teacher-student, privileged] RL teacher with privileged observations → relabeled
  dataset → BC student; the standard privileged-distillation frame d07's champion sits in.
  URL: https://arxiv.org/pdf/2409.07195 (Perceptive Pedipulation w/ Local Obstacle Avoidance)
- [REBot, arXiv 2508.06229] "Reflexive Evasion Robot for Instantaneous Dynamic Obstacle
  Avoidance" — reactive near-collision evasion; context for why last-band reactivity is a
  distinct competence from far-goal reach. URL: https://arxiv.org/pdf/2508.06229
- No paper specifically does "DAgger near-collision relabeling" as a named single knob —
  but TRANSIC + the OPD blog jointly support the mechanism that more student-controlled
  rollouts surface the near-contact states the teacher then relabels.

## Interpretation (1-3 sentences)
The literature solidly backs β-mixing as the canonical, legitimate single DAgger scalar,
and the on-policy-distillation / online-correction line (TRANSIC, Thinking Machines OPD)
directly supports the mechanism that pushing β toward student control surfaces and
relabels the self-induced near-contact states that drive d11's clutter-commitment failures.
The main competing single-knob surfaced is DART-style supervisor-noise injection (σ), a
distinct lever worth noting but not what kkanbu chose; the density-invariance-vs-coverage
framing appears genuinely novel (no direct hit), making the β-at-fixed-δ sweep a real probe.
