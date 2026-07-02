# Websearch Report — Stream `d10`, Batch 4

**Stream**: d10 (tuning within constraint; re-targets cross-stream champion per §12.7 / ADR 0012)
**Batch**: 4
**Total iterations**: 2 (1 search iteration + 1 ENOUGH-close)
**Total WebSearch calls**: 3
**Total WebFetch calls**: 2 (both arXiv /abs/ — parsed successfully this batch)
**Cap hit**: no (kkanbu returned ENOUGH on turn 2)

> **Honesty / tooling note:** kkanbu was reachable for both turns (profile `scientist`, learn=False,
> single session `fd7263a6-7bc7-4bc9-8e00-0f1f9d67993d`). Both WebFetch calls (arXiv /abs/ pages
> 2512.04279 and 1912.02368) parsed and returned body-level content — unlike batch_3 where /pdf/ targets
> returned binary. No page content was fabricated; every citation resolves to a URL surfaced by WebSearch
> in iteration_1.md.

## Re-target context
d10-B4 re-targets the CURRENT promoted champion **d07-B1 armA = 87.28 ± 0.56** (privileged-teacher →
LIDAR-student DAgger distillation). The prospective +6pp candidate d07-B3 `tau_1p5`=93.28 is in 3-seed
confirm but NOT promoted, so 87.28 is the bar. d10's own pure_rl reward-shaping lineage is EXHAUSTED at
~83 (B1 entropy ~83, B2 hard-gate 84.30, B3 smooth inverse-TTC 83.26 FALSIFIED), so B4 migrates the lever.

## Conversation trace with kkanbu

### Turn 1
**kkanbu asked for** (did NOT call ENOUGH — wanted the frozen-controller-bound hypothesis and the
distillation-as-tuning framing pinned first):
- "hierarchical reinforcement learning low-level policy bounds high-level achievable behavior frozen controller"
- "privileged teacher LIDAR student distillation density generalization legged navigation"
- "quadruped locomotion emergency braking deceleration budget actuation limit"

**Search resolution**:
- term 1 → [iteration_1.md](iteration_1.md)
  - Key finding: a truly frozen / overly-constrained low-level controller STRUCTURALLY caps achievable
    high-level performance; the only published fix is bidirectional co-optimization of both levels — which is
    impossible here (loco immutably frozen). So no high-level reward term can close the δ0.16 tail. [cite:
    https://arxiv.org/abs/1912.02368]
- term 2 → [iteration_1.md](iteration_1.md)
  - Key finding: "Driving Beyond Privilege" distills the privileged dense-reward TEACHER's LATENT DYNAMICS
    (not actions/values) into a sparse-reward student; the student then OUTPERFORMS both teacher and
    from-scratch on UNSEEN conditions (~23% rel., up to 27x). Distilling the REPRESENTATION generalizes OOD
    better than direct dense reward shaping; excess privileged content can HURT the student. [cite:
    https://arxiv.org/abs/2512.04279 ; https://arxiv.org/html/2503.08299]
- term 3 → [iteration_1.md](iteration_1.md)
  - Key finding (partial dead end): no borrowable legged decel constant; decel capacity is a
    morphology/actuation property → the ~9 m/s² ceiling is a fixed robot property, confirming
    rescued-collisions-become-falls as a hard wall. [cite:
    https://www.irjet.net/archives/V11/i10/IRJET-V11I1046.pdf ;
    https://autowarefoundation.github.io/autoware_universe/main/control/autoware_autonomous_emergency_braking/]

### Turn 2 — kkanbu replied `ENOUGH`
([iteration_2.md](iteration_2.md)) Reason: Term 1 settles the negative result (frozen controller caps the
tail; reward-shaping line filed as a falsifier-confirmed dead end) and Term 2 gives the pivot knob. kkanbu
names the target knob: the distillation champion's **teacher privileged-observation CONTENT / density coverage**
— dial the privileged signal DOWN toward a latent/representation (representation-matching weight as the clean
sweepable scalar). Falsifier design: a **density-coverage-FIXED control** is non-negotiable (separates a real
density-invariant circuit from a memorized union of densities) plus the two-sided δ-band guard.

## Citations summary
- [Inter-Level Cooperation in HRL, arXiv 1912.02368] "Inter-Level Cooperation in Hierarchical Reinforcement
  Learning" — overly-constrained/frozen low level limits high-level performance; fix is bidirectional
  co-optimization. https://arxiv.org/abs/1912.02368 — used in: iter 1 term 1 (WebFetch confirmed)
- [HRL overview, EmergentMind] frozen-too-constrained low level → suboptimal upper level; intermediate
  flexibility needed. https://www.emergentmind.com/topics/hierarchical-reinforcement-learning — iter 1 term 1
- [Goal-Conditioned HRL w/ High-Level Model Approx, PubMed 38300770]
  https://pubmed.ncbi.nlm.nih.gov/38300770/ — iter 1 term 1 (tangential)
- [Driving Beyond Privilege, arXiv 2512.04279] "Distilling Dense-Reward Knowledge into Sparse-Reward Policies"
  — distill teacher LATENT DYNAMICS into sparse student; student beats teacher OOD; excess privileged content
  hurts. https://arxiv.org/abs/2512.04279 — iter 1 term 2 (WebFetch confirmed, HIGH RELEVANCE)
- [Distillation-PPO, arXiv 2503.08299] two-stage privileged-teacher→student RL for perceptive locomotion;
  canonical recipe ref. https://arxiv.org/html/2503.08299 — iter 1 term 2
- [Teacher-Student via Monocular Depth, arXiv 2603.01999] teacher gets privileged 2D-LiDAR raycast vs
  inflated meshes → LIDAR student. https://arxiv.org/pdf/2603.01999 — iter 1 term 2
- [Engineering Quadruped Locomotion, IRJET V11I10] decel capacity is a morphology/actuation property.
  https://www.irjet.net/archives/V11/i10/IRJET-V11I1046.pdf — iter 1 term 3
- [Autoware AEB] automotive decel limiting (~6 m/s²); no quadruped constant.
  https://autowarefoundation.github.io/autoware_universe/main/control/autoware_autonomous_emergency_braking/ — iter 1 term 3
- [Adversarial Constrained Policy Optimization, arXiv 2410.20786] constrained-RL budget adaptation (tangential;
  a NEW mechanism, ruled out by tuning-by-negation). https://arxiv.org/pdf/2410.20786 — iter 1 term 3

## Dead ends
- Term 3 "quadruped emergency braking decel budget" → still no borrowable legged decel constant (automotive AEB
  only). Useful NEGATIVE: the ~9 m/s² ceiling is a fixed robot/actuation property → the high-density tail is
  NOT closeable by any high-level reward term; confirms the B3 pivot off reward-shaping.
- Bidirectional level co-optimization (the HRL fix) and constrained-RL decel budgets are both NEW mechanisms →
  ruled out by d10's §5/§12.7 tuning-by-negation constraint. Carry only as diagnostic framing.

## For the brainstormer
- **Reward-shaping is a confirmed dead end for d10.** HRL literature (arXiv 1912.02368) backs the B3 pivot: a
  truly frozen low-level controller structurally caps high-level performance, so no high-level penalty can
  close the δ0.16 tail; the ~9 m/s² decel ceiling is a fixed morphology property (no borrowable legged
  constant). Stop searching the penalty geometry.
- **Pivot to the distillation champion (d07-B1, 87.28).** Per §12.7 d10-B4 re-targets the champion, which IS a
  privileged-teacher→LIDAR-student DAgger distillation — so this pivot stays inside tuning-by-negation IF it
  re-targets an EXISTING knob (no new loss/paradigm/architecture).
- **kkanbu's named knob: the teacher's privileged-observation CONTENT / density coverage** — dial the
  privileged signal DOWN toward a latent/representation rather than the full privileged content. Precedent:
  "Driving Beyond Privilege" (arXiv 2512.04279) shows distilling the teacher's REPRESENTATION (not full
  privileged signal) beats direct dense reward shaping OOD, and that EXCESS privileged content can HURT the
  student. The **representation-matching weight is the clean single sweepable scalar** for clean attribution;
  the privileged-content density is the mechanism it proxies.
- **Falsifier design (kkanbu, non-negotiable): hold the teacher's training-density coverage FIXED while
  toggling the privileged-content knob.** Any surviving OOD lift at δ0.16 must then come from a genuinely
  density-invariant representation, not a memorized union of densities (the Chollet coverage-vs-invariance
  worry). Keep the two-sided δ-band guard: δ0.16 must rise WITHOUT a δ0.12 giveback AND no δ0.01–0.08 low-band
  regression.
- **Watch the fall/collision mirror trap** carried from B2/B3: any rescue at δ0.16 that reappears as FALLS is a
  fake gain (the frozen controller can't absorb the brake). Add the explicit fall-rate guard to the falsifier.
- **Open tension to resolve in the slot:** confirm the chosen knob is actually a tunable hyperparameter of the
  EXISTING distillation champion's recipe (privileged-obs content / representation-matching weight / temperature
  or beta schedule), not a re-architecting of the teacher — otherwise it violates §5/§12.7.
