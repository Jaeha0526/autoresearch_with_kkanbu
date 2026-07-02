# Websearch Report — Stream `pil_trajectory`, Batch 2

**Stream**: pil_trajectory
**Batch**: 2
**Total iterations**: 1 (kkanbu returned ENOUGH turn 1)
**Total WebSearch calls**: 3 (kkanbu-invited grounding searches)
**Total WebFetch calls**: 0 (WebFetch unavailable in this harness; WebSearch summaries only)
**Cap hit**: no

## Conversation trace with kkanbu

### Turn 1 — ENOUGH
**kkanbu's decision**: returned the literal token **ENOUGH** and committed the B2 lever
without requiring field grounding, because the B1 mechanism analysis already isolates the
failure (premature-release fingerprint: deflection decaying while obstacle still closing in
the 1.5->0.7m window, ~61-64% of collisions vs ~28-32% of successes = a spatial closed-loop
deficit, not memorylessness).

**Committed single-axis lever**: **clearance-gated pure-pursuit lookahead** — the lookahead
distance shrinks (or hard-floors) as a function of nearest-LIDAR clearance, so the
controller physically cannot re-commit to goal-bearing while an obstacle is still closing
inside the <1m window. Lives entirely in the trajectory->velocity conversion; touches no
immutable (LIDAR-only, trajectory_scale=5.0, horizon 10, core MLP fixed).

**Falsifier kkanbu set**: d0.16 dense tier must genuinely lift WITHOUT giving back the
mid-density (d0.04/d0.08) threading gain. If it only slides the competence window (as k=1
did in B1), that is a coverage shift, not the claimed spatial-horizon fix.

**kkanbu-invited grounding searches** (to refine the gate's functional form, NOT to decide
direction):
- "adaptive lookahead pure pursuit obstacle clearance gated" → [see iteration_1.md](iteration_1.md)
  - Key finding: lookahead is the canonical single steering-reactivity knob (short=reactive/unstable, long=smooth/corner-cutting); adaptive/learned-lookahead is established practice. [cite: arXiv 2111.08873; Coulter 1992 CMU; ACM ICAR 2021]
- "collision-aware pure pursuit path tracking close-range deceleration" → [see iteration_1.md](iteration_1.md)
  - Key finding: Regulated Pure Pursuit (RPP) gates pursuit reactivity by obstacle proximity AND curvature (slows/halts near obstacles) — but RPP regulates *velocity*, whereas B2 gates *lookahead*; closest published precedent, not an exact match. [cite: arXiv 2305.20026; Nav2 docs]
  - Resolution: B2 = intersection of RPP's proximity-gating principle with the adaptive-lookahead steering axis.
- "waypoint following goal-bearing recommitment premature avoidance release" → [see iteration_1.md](iteration_1.md)
  - Key finding: closest published analogue to the re-commitment failure is goal-directed↔goal-repulsive gating on limit-cycle detection (Liu et al., Academia Sinica); "premature avoidance release" remains the project's own diagnostic term. [cite: Sinica 18176-F; arXiv 2506.20311]

## Citations summary
- [Macenski et al. 2023] "Regulated Pure Pursuit for Robot Path Tracking" — https://arxiv.org/pdf/2305.20026 (and ar5iv https://ar5iv.labs.arxiv.org/html/2305.20026 ; Autonomous Robots https://dl.acm.org/doi/abs/10.1007/s10514-023-10097-6) — used in: iteration_1 Terms 1 & 2 (proximity+curvature velocity regulation; the closest precedent for clearance-gating pursuit reactivity)
- [Nav2 / ros-navigation] "Regulated Pure Pursuit Controller" — https://github.com/ros-navigation/navigation2/blob/main/nav2_regulated_pure_pursuit_controller/README.md ; https://docs.nav2.org/configuration/packages/configuring-regulated-pp.html — used in: iteration_1 Terms 1 & 2 (production RPP: proximity speed-scaling + forward-sim collision check)
- [Autonomous Racing 2021] "Adaptive Lookahead Pure-Pursuit for Autonomous Racing" — https://arxiv.org/pdf/2111.08873 — used in: iteration_1 Term 1 (lookahead is the single reactivity-vs-smoothness knob; short lookahead = more reactive)
- [ICAR 2021, ACM] "Adaptive Look-ahead distance for Pure Pursuit Controller with Deep RL" — https://dl.acm.org/doi/10.1145/3478586.3478600 — used in: iteration_1 Term 1 (lookahead adapted online as a control axis)
- [Coulter 1992, CMU RI] "Implementation of the Pure Pursuit Path Tracking Algorithm" — https://www.ri.cmu.edu/pub_files/pub3/coulter_r_craig_1992_1/coulter_r_craig_1992_1.pdf — used in: iteration_1 Term 1 (lookahead is the sole tuning parameter)
- [Black Coffee Robotics] "Vector Pursuit vs Pure Pursuit ROS2 comparison" — https://www.blackcoffeerobotics.com/blog/vector-pursuit-vs-pure-pursuit-ros2-controller-plugins — used in: iteration_1 Term 2 (pursuit-controller reactivity/safety tradeoffs)
- [Liu et al., Academia Sinica] "Waypoint Navigation with Limit Cycle Avoidance for Mobile Robots" — https://homepage.iis.sinica.edu.tw/papers/liu/18176-F.pdf — used in: iteration_1 Term 3 (goal-directed↔goal-repulsive gating; closest analogue to re-commitment failure)
- [arXiv 2506.20311] "Real-Time Obstacle Avoidance Algorithms for Unmanned Aerial and Ground Vehicles" — https://arxiv.org/pdf/2506.20311 — used in: iteration_1 Term 3 (reactive local-avoidance control-rule survey)

## Dead ends
- WebFetch is unavailable in this harness, so no full-text deepening was possible; all
  findings are from WebSearch result summaries (not a content dead end — the summaries
  carried sufficient grounded signal, consistent with the B1-batch experience).
- No paper directly studies a *clearance/LIDAR-gated lookahead* (gating the lookahead
  DISTANCE by obstacle proximity). Published proximity-gating regulates *velocity* (RPP).
  This is the project's own contribution direction — the closest precedent is RPP's
  principle applied to a different axis. Noted, not fabricated.
- No paper named "premature avoidance release"; it is the project's diagnostic term. The
  closest published framing is goal-directed↔goal-repulsive switching (Liu et al.).

## For the brainstormer
- **Committed B2 lever (kkanbu, ENOUGH turn 1)**: a single-axis **clearance-gated
  pure-pursuit lookahead** in the trajectory->velocity conversion. The lookahead distance
  shrinks / hard-floors as a function of nearest-LIDAR clearance, so pure-pursuit cannot
  re-commit to goal-bearing while an obstacle is still closing in the <1m window. Sweep the
  clearance→lookahead MAPPING as the single axis. NOT memory, NOT a new loss/architecture.
- **Stay inside the immutables**: LIDAR-only, trajectory_scale=5.0, horizon 10, core MLP
  (512,256,128) all fixed. The lever is paradigm-internal (the pure-pursuit converter),
  so it does not touch any immutable. Hold the B0 BC recipe; vary ONLY the lookahead gate.
- **Train/eval lookahead confound (carry from B1 report)**: trajectory EVAL currently uses
  `lookahead_index=5` while training used 1. Keep the swept gate train/eval-consistent and
  attributable, or the result is un-interpretable (this exact mismatch faked a verdict in
  R5 history — see CLAUDE.md memory `project_r5_traj_eval_lookahead`).
- **Published grounding is two-sided, not a drop-in**: (a) lookahead IS the canonical
  single steering-reactivity knob (short=reactive) — Adaptive-Lookahead racing, Coulter
  1992; (b) proximity-gating of pursuit reactivity is published as Regulated Pure Pursuit
  (Nav2 / Macenski 2023) — BUT RPP gates *velocity*, not *lookahead*. The brainstormer
  should frame B2 as RPP's proximity-gating principle applied to the lookahead axis; a
  velocity-regulation variant is the obvious alternative arm to keep single-axis-clean.
- **kkanbu's decisive falsifier** (use as the card's expected_falsification): d0.16 must
  genuinely lift WITHOUT giving back the d0.04/d0.08 mid-density threading gain. A window-
  slide (mid up, dense flat/down — the k=1 signature from B1) FALSIFIES the spatial-horizon
  claim; only a dense-tier lift that PRESERVES mid-density confirms it. Metric = dense-tier
  (d0.16) collision rate.
- **Open question to keep live**: is the early-bend-then-release in the EXPERT demos
  (teacher re-commits) or a student under-fit of the bend (B1 part-6 Q3)? If the gate fails
  to recover d0.16, the deficit is upstream in the committed waypoint plan → next follow-up
  is replanning / collision-aware waypoint selection, not pursuit tuning.
