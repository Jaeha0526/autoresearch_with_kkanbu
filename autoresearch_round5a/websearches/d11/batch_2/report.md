# Websearch Report — Stream `d11`, Batch 2

**Stream**: d11
**Batch**: 2
**Total iterations**: 2
**Total WebSearch calls**: 3
**Total WebFetch calls**: 0 (WebFetch unavailable this run — context-mode redirect; WebSearch summaries only, per d11-B1 report and orchestrator note)
**Cap hit**: no
**kkanbu unreachable events**: 0

## Conversation trace with kkanbu

### Turn 1
**kkanbu asked for** (and committed the lever = fixed/initial DAgger β-mixing ratio on the
d07-B1 armA distillation champion):
- "DAgger beta mixing schedule on-policy correction covariate shift robotics navigation"
- "on-policy distillation query density invariance vs coverage legged navigation LIDAR"
- "DAgger teacher relabeling near-collision states sim-to-real quadruped obstacle avoidance"

**Search resolution**:
- Term 1 → [see iteration_1.md](iteration_1.md)
  - Key finding: β is the canonical single DAgger scalar (π=β·π*+(1−β)·π̂); on-policy
    correction is "most adept ... especially close proximity" — the clutter regime.
    [cite: https://www.roboticscenter.ai/glossary/dagger]
  - Competing single-knob noted: DART supervisor-noise σ. [cite: https://arxiv.org/pdf/1703.09327]
- Term 2 → [see iteration_1.md](iteration_1.md)
  - Key finding: on-policy distillation = student trains on its OWN trajectories, teacher
    gives dense per-step labels on student-visited states; "density-invariance vs coverage"
    has no direct paper hit (d07's open question is novel).
    [cite: https://thinkingmachines.ai/blog/on-policy-distillation/ ; https://arxiv.org/pdf/2512.09537]
- Term 3 → [see iteration_1.md](iteration_1.md)
  - Key finding: TRANSIC (online-correction sim-to-real) relabels exactly the failure
    states the student visits — mechanistically the high-β "label self-induced near-contact
    states" argument. [cite: https://arxiv.org/html/2405.10315v1]

### Turn 2 — ENOUGH
**kkanbu replied ENOUGH** → [see iteration_2.md](iteration_2.md). Committed parameterization:
**fixed-constant β ∈ [0,1] DAgger mixing ratio**, swept as the single scalar, everything
else at the d07-B1 armA teacher→student recipe (teacher = privileged_rl B0, train δ=0.04,
no curriculum). Rejected DART σ (its mechanism IS coverage-broadening — the confound d07
holds fixed). Rejected decay schedules (two confounded DoF: rate + floor) in favor of a
single fully-attributable scalar. No searches this turn.

## Citations summary
- [DAgger canonical / Ross et al.] "Dataset Aggregation (DAgger)" reference — https://www.roboticscenter.ai/glossary/dagger — used in: iteration_1 Term 1
- [Emergent Mind] "Dataset Aggregation (DAgger) in Imitation Learning" — https://www.emergentmind.com/topics/dataset-aggregation-dagger — used in: iteration_1 Term 1
- [Laskey et al. 2017] "DART: Noise Injection for Robust Imitation Learning" — https://arxiv.org/pdf/1703.09327 — used in: iteration_1 Term 1 (competing knob)
- [Cheng & Boots 2018] "Dynamic Regret ... Adaptive Regularization for On-Policy Robot Imitation Learning" — https://arxiv.org/pdf/1811.02184 — used in: iteration_1 Term 1
- [Prakash et al. CVPR 2020] "Exploring Data Aggregation in Policy Learning for Vision-Based Urban Autonomous Driving" — https://openaccess.thecvf.com/content_CVPR_2020/papers/Prakash_Exploring_Data_Aggregation_in_Policy_Learning_for_Vision-Based_Urban_Autonomous_CVPR_2020_paper.pdf — used in: iteration_1 Term 1
- [Thinking Machines Lab] "On-Policy Distillation" — https://thinkingmachines.ai/blog/on-policy-distillation/ — used in: iteration_1 Term 2
- [REASAN, arXiv 2512.09537] "Learning Reactive Safe Navigation for Legged Robots" — https://arxiv.org/pdf/2512.09537 — used in: iteration_1 Term 2
- [TRANSIC, arXiv 2405.10315] "Sim-to-Real Policy Transfer by Learning from Online Correction" — https://arxiv.org/html/2405.10315v1 — used in: iteration_1 Term 3
- [Perceptive Pedipulation, arXiv 2409.07195] "... with Local Obstacle Avoidance" — https://arxiv.org/pdf/2409.07195 — used in: iteration_1 Term 3
- [REBot, arXiv 2508.06229] "Reflexive Evasion Robot for Instantaneous Dynamic Obstacle Avoidance" — https://arxiv.org/pdf/2508.06229 — used in: iteration_1 Term 3

## Dead ends
- "density-invariance vs coverage" for on-policy distillation in legged LIDAR nav → no
  direct paper hit. Not wasted: it confirms d07's coverage-vs-invariance question is novel
  territory, which is itself the reason a β-at-fixed-δ sweep is a real probe rather than a
  re-derivation.
- WebFetch deepening → unavailable (harness context-mode redirect). Mitigated by relying on
  WebSearch result summaries with verified URLs; no deep quotes claimed, no fabrication.

## For the brainstormer
- **Committed single-knob lever**: tune the **fixed-constant DAgger β-mixing ratio**
  (π = β·π_teacher + (1−β)·π_student during on-policy rollouts) on the d07-B1 armA
  distillation champion. Teacher = privileged_rl B0; everything else frozen at the d07
  recipe; train δ=0.04 only; single scalar β ∈ [0,1], FIXED constant (no decay schedule).
- **Re-targets the current champion** (d07-B1 armA = 87.28 ± 0.56), satisfying §12.7's
  "later batches re-target the current cross-stream champion." This is a learning-SIGNAL
  knob, consistent with the cross-stream thesis that DAgger correction / critic-clearance
  (not structural braking) closes the δ=0.16 cliff.
- **CONFIRMED DISTINCT from d10-B2** (de-confliction satisfied): d10-B2 adds a closing-speed
  penalty REWARD term; d11-B2's β shapes WHICH states get teacher-labeled (the student's own
  near-contact δ=0.04 failure states). Different organ — state-distribution vs objective.
- **Mechanism to test**: lower β (more student control) surfaces and relabels the
  self-induced near-clutter approach states that drive the δ=0.16 clutter-commitment
  failure (median 4.6–8.1 m closest-approach crashes, timeout ~0). Field support: TRANSIC
  online-correction relabeling + Thinking Machines on-policy distillation.
- **Falsifier (carry into the card)**: δ=0.16 must rise ≥~+4 pp WITHOUT giving back the
  low-density bands (δ=0.01–0.08) — the over-correction / coverage-slide mirror-image guard.
- **Coverage-vs-invariance control**: because immutables pin training density at δ=0.04, β
  never varies OOD coverage — it only changes self-visited δ=0.04 state distribution. This
  is the clean probe of d07's open question (is the DAgger circuit already invariant, or a
  memorized union of δ=0.04 patterns?). DART supervisor-noise σ was explicitly REJECTED as
  the lever because its mechanism IS coverage-broadening — the confound to hold fixed.
- **Methodology note**: 3-seed before any sub-2pp claim; check the EMA best_step=0 →
  fall-back-to-latest checkpoint pathology PER SEED (it confounded d11-B1).
