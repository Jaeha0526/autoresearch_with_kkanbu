# Websearch Report — Stream `d07`, Batch 4

**Stream**: d07 (hybrid — cross-stream CHAMPION line; privileged-teacher → LIDAR-student DAgger student
wrapped in an inference-time collision-cone velocity regulator)
**Batch**: 4
**Total iterations**: 2 (kkanbu turns; loop closed on ENOUGH at turn 2)
**Total WebSearch calls**: 3
**Total WebFetch calls**: 2 (both succeeded: 2510.01402 DPCBF, 2412.09989 One-Filter)
**Cap hit**: no (closed on ENOUGH at turn 2, well under the 5-iteration cap)

## Batch-4 focus (kkanbu-committed)
The **(tau × DELTA_MAX) 2D grid on the FROZEN d07-B3 champion policy**. Establish whether the τ=1.5 champion
peak (92.43 ± 0.69) is a genuine mechanism invariant riding a clean operating-point ridge, or an artifact
conditional on the unswept ±0.15 m/s/step decel-cap (DELTA_MAX). Transfer-to-other-frozen-champions and
touching the regulation FORM are both explicitly DEFERRED ("map the ridge first"; "one lever's worth of
change per slot").

## Conversation trace with kkanbu

### Turn 1
**kkanbu committed the focus** (graph conf 0.653): the (τ × DELTA_MAX) grid — "a score I can't explain isn't
a real result to me… whether the peak is a mechanism invariant sitting on a clean ridge, or an artifact
conditional on an unswept pilot constant." Deferred the transfer idea as "premature generalization." Asked
for 3 searches:
- "collision cone CBF safety filter deceleration bound conservatism parameter sensitivity 2D"
- "inverse time-to-collision braking gate induced collision trade-off reactive navigation"
- "minimally-invasive velocity filter frozen policy operating-point ridge robustness legged navigation"

**Search resolution** (full detail in [iteration_1.md](iteration_1.md)):
- term 1 → Key finding: DPCBF (2510.01402, full-text) independently names d07's TWO failure modes —
  "constant deceleration" (over-fire throttle) vs "large detour" (induced-collision give-back) — but does
  NOT map a 2D decel-bound × gating-threshold ridge. The ridge d07 wants is unmapped in the literature.
  [cite: https://arxiv.org/html/2510.01402v1 ; legged C3BF https://arxiv.org/pdf/2309.01898 ; canonical
  C3BF QP + kappa gain https://arxiv.org/pdf/2209.11524]
- term 2 → Key finding: min-TTC threat prioritization (2409.11962) matches d07's worst-in-cone selection;
  inverse-TTC alert-timing (Kiefer 2005) is the fire-early-vs-late human-factors analogue of the firing-
  duty-cycle bracket; IVO (1905.01438) gives the inverse velocity-obstacle gate geometry.
  [cite: https://arxiv.org/abs/2409.11962 ; https://pubmed.ncbi.nlm.nih.gov/15667816/ ;
  https://arxiv.org/pdf/1905.01438 ; https://arxiv.org/pdf/2103.12239]
- term 3 → Key finding: "One Filter to Deploy Them All" (2412.09989, full-text) — a least-restrictive
  reachability filter wrapping FROZEN quadruped controllers (passthrough outside danger, corrective near
  boundary = d07's design), no policy-specific tuning, generalizing across heterogeneous frozen policies.
  Supplies (a) a candidate steering-preserving/minimally-invasive QP form for the induced-collision give-
  back, and (b) prior evidence for the deferred transfer idea. Layered Safety (2603.00338) gives explicit
  operating-point-tradeoff language. [cite: https://arxiv.org/html/2412.09989 ;
  https://arxiv.org/html/2603.00338v1]

### Turn 2
**kkanbu replied ENOUGH** ([iteration_2.md](iteration_2.md)). Rationale: the single open question — does the
literature already map the 2D surface — was answered decisively NO, confirming the (τ × DELTA_MAX) grid is
genuinely novel. Two design directives for the planner: (1) the grid must NOT be a blind sweep — include the
control that separates a genuine ridge from a decel-cap ARTIFACT (hold one constant, probe whether the
give-back moves with the GATE or only with the CAP, at the OOD densities weighted most heavily); (2) DEFER
the least-restrictive regulation form — keep the two swept constants clean for attribution ("one lever's
worth of change per slot"); confounding the ridge with a regulation-smoothing change breaks attribution.

## Citations summary
- [2025] "Beyond Collision Cones: Dynamic Obstacle Avoidance for Nonholonomic Robots via Dynamic Parabolic
  CBF (DPCBF)" — https://arxiv.org/html/2510.01402v1 — used in: iteration_1 (term 1), WebFetch-confirmed
- [Manjunath & Kolathaya 2023] "Safe Legged Locomotion using Collision Cone Control Barrier Functions
  (C3BFs)" — https://arxiv.org/pdf/2309.01898 — used in: iteration_1 (term 1)
- [Goswami/Singletary/Ames 2022] "Collision Cone Control Barrier Functions for Kinematic Obstacle
  Avoidance" — https://arxiv.org/pdf/2209.11524 — used in: iteration_1 (term 1)
- [Naga Jyotish et al. 2019] "IVO: Inverse Velocity Obstacles for Real-Time Navigation" —
  https://arxiv.org/pdf/1905.01438 — used in: iteration_1 (term 2)
- [2024] "Reactive Collision Avoidance for Safe Agile Navigation" — https://arxiv.org/abs/2409.11962 —
  used in: iteration_1 (term 2)
- [Kiefer et al. 2005, Accid. Anal. Prev.] "Developing an inverse-TTC crash-alert timing approach based on
  drivers' last-second braking judgments" — https://pubmed.ncbi.nlm.nih.gov/15667816/ — used in: iteration_1 (term 2)
- [2021] "Biologically Inspired Collision Avoidance Without Distance Information" —
  https://arxiv.org/pdf/2103.12239 — used in: iteration_1 (term 2)
- [Jung/Sreenath et al. 2024] "One Filter to Deploy Them All: Robust Safety for Quadrupedal Navigation in
  Unknown Environments" — https://arxiv.org/html/2412.09989 — used in: iteration_1 (term 3), WebFetch-confirmed
- [2026] "Layered Safety: Enhancing Autonomous Collision Avoidance via Multistage CBF Safety Filters" —
  https://arxiv.org/html/2603.00338v1 — used in: iteration_1 (term 3)

## Dead ends
- No published work maps a 2D (deceleration-bound × gating-threshold) parameter ridge for a collision-cone /
  TTC filter — DPCBF (the closest) explicitly stays qualitative. This is NOT a wasted search: it is the
  decisive finding that makes the (τ × DELTA_MAX) grid genuinely novel rather than a re-derivation (kkanbu
  called this "the point I care about most").
- No off-the-shelf protocol co-tunes a firing-duty-cycle gate against a decel-cap on a distilled LIDAR
  student over a frozen low-level controller — the literature supplies the failure-mode SHAPE (constant-
  decel vs large-detour) and QP forms, not a drop-in grid design. The planner must construct the grid + the
  ridge-vs-artifact control.

## For the brainstormer
- **Batch-4 focus (kkanbu-committed): a (τ × DELTA_MAX) 2D grid on the FROZEN d07-B3 champion** (byte-
  identical weights, inference-time filter only — no retraining, §5/§12.8-legal). The question is whether the
  τ=1.5 peak (92.43 ± 0.69, CI [91.89, 93.28]) is a mechanism invariant on a clean ridge or an artifact of
  the frozen ±0.15 m/s/step decel-cap.
- **The grid must carry a ridge-vs-artifact CONTROL, not be a blind sweep (kkanbu's hard directive).** Hold
  one constant and probe whether the induced-collision give-back moves with the GATE (τ) or only with the
  CAP (DELTA_MAX), specifically at the high-δ (0.12/0.16) OOD densities that carry the composite weight.
  This is the direct analogue of the d10-B2 "give-back hides in falls, not collisions" lesson.
- **Keep it single-lever for attribution: DEFER the least-restrictive/steering-preserving regulation FORM.**
  Sweeping the two constants AND changing the regulation form in the same slot confounds whether a gain came
  from the ridge or from regulation smoothing. The minimally-invasive QP form (One-Filter 2412.09989) is a
  logged FUTURE lever, not this batch.
- **The literature validates the mechanism but not the ridge.** DPCBF (2510.01402) independently names the
  exact two-failure-mode bracket (constant-deceleration over-fire vs large-detour induced-collision), which
  strengthens the mechanism story; but NO paper maps the 2D surface, so the grid is novel field work. The
  kappa class-K gain in the canonical C3BF QP (2209.11524) is the closest literature analogue of a joint
  firing-rate × conservatism knob — useful framing that τ and DELTA_MAX are two coupled axes of ONE
  operating point, not independent.
- **Falsifier lens (unchanged from B3): per-density, coverage-vs-invariance.** A real ridge lifts the δ0.16
  tail without δ0.12 give-back and without δ0.01–0.08 regression; a "peak that dissolves the moment DELTA_MAX
  moves" is the artifact to falsify. Fall-rate stays a first-class guard (the frozen-gait decel-absorption
  budget is what DELTA_MAX encodes physically).
- **Deferred threads (logged, NOT this batch): (1)** transfer the frozen-policy cone filter to other
  paradigm champions (pure_rl, pil) — One-Filter (2412.09989) is prior evidence such filters generalize
  across heterogeneous frozen policies; **(2)** a least-restrictive/steering-preserving regulation form to
  cut the intrinsic induced-collision give-back.
