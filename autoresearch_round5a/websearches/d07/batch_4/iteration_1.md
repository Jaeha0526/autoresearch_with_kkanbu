# Iteration 1 — Stream `d07`, Batch 4

## kkanbu's request
(verbatim, graph conf 0.653 / llm_conf 0.82, session 254c75a1)

"The batch-4 focus has to be the (tau x DELTA_MAX) grid on the frozen policy. Everything in me points
there, because the mechanism analyzer flagged exactly the thing I refuse to let myself rationalize away:
the tau=1.5 peak was found on a 1D sweep of what is genuinely a 2D knob, and the tau=0.5 catastrophe is
*confessedly* a decel-cap artifact. That means the current headline result is a score I can't yet fully
explain mechanistically — and a score I can't explain isn't a real result to me. The whole question is
whether the peak is a mechanism invariant sitting on a clean ridge, or an artifact conditional on an
unswept pilot constant. That's the honest falsifier: can I explain the peak within my own framework, or
does it dissolve the moment I move DELTA_MAX? If a gentler decel-cap lets tau push higher and buy more of
that +9.33 dense-tail coverage without paying the induced-collision give-back, then I've found a real
operating-point structure, not a lucky corner. I'd hold the transfer-to-other-paradigms idea for later —
it's seductive breadth, but it's premature generalization until I actually understand what makes THIS
filter work on THIS frozen student. Map the ridge first, then ask if the mechanism travels. Three searches
I'd run: (1) 'collision cone CBF safety filter deceleration bound conservatism parameter sensitivity 2D',
(2) 'inverse time-to-collision braking gate induced collision trade-off reactive navigation',
(3) 'minimally-invasive velocity filter frozen policy operating-point ridge robustness legged navigation'."

**Committed batch-4 focus**: the (tau x DELTA_MAX) 2D grid on the FROZEN d07-B3 champion policy — establish
whether the tau=1.5 peak is a mechanism invariant on a clean ridge or an artifact of the unswept DELTA_MAX
decel-cap. Transfer-to-other-champions is explicitly DEFERRED ("map the ridge first").

## Search terms used
1. "collision cone CBF safety filter deceleration bound conservatism parameter sensitivity"
2. "inverse time-to-collision braking gate induced collision trade-off reactive navigation"
3. "minimally-invasive velocity filter frozen policy operating point robustness legged navigation"

## Findings

### Term 1: "collision cone CBF ... deceleration bound conservatism parameter sensitivity"
- [2025] "Beyond Collision Cones: Dynamic Obstacle Avoidance for Nonholonomic Robots via Dynamic Parabolic
  CBF (DPCBF)" — **LOAD-BEARING (WebFetch-confirmed)**. Characterizes C3BF conservatism as TWO failure
  modes that map exactly onto d07's bracketed peak: (i) QP infeasibility when relative velocity lies inside
  the cone (= d07's over-firing throttle); (ii) dense-environment failure where the union of cones shrinks
  the admissible-velocity set, forcing the robot to either maintain minimum velocity through "constant
  deceleration" OR take a "large detour from the optimal trajectory" (= d07's induced-collision give-back
  via trajectory perturbation). CRITICAL GAP: the paper does NOT develop a 2D parameter surface / ridge
  between the decel bound and the gating threshold — its contribution is qualitative. URL: https://arxiv.org/html/2510.01402v1
- [Manjunath/Kolathaya 2023] "Safe Legged Locomotion using Collision Cone Control Barrier Functions
  (C3BFs)" — C3BF applied to a LEGGED platform (closest paradigm match); QP safety-filter that keeps the
  relative-velocity vector out of the collision cone. URL: https://arxiv.org/pdf/2309.01898
- [Goswami/Singletary/Ames 2022] "Collision Cone Control Barrier Functions for Kinematic Obstacle
  Avoidance" — the canonical C3BF QP safety-filter formulation (minimal input modification, kappa class-K
  gain as the conservatism knob). URL: https://arxiv.org/pdf/2209.11524

### Term 2: "inverse time-to-collision braking gate induced collision trade-off reactive navigation"
- [Naga Jyotish et al. 2019] "IVO: Inverse Velocity Obstacles for Real-Time Navigation" — an INVERSE
  velocity-obstacle formulation for real-time reactive nav; a velocity-space gate analogous to the
  inverse-TTC cone, useful framing for the gate geometry. URL: https://arxiv.org/pdf/1905.01438
- [2024] "Reactive Collision Avoidance for Safe Agile Navigation" — prioritizes the MINIMUM-TTC point (the
  most-imminent threat) — directly analogous to d07's "worst in-cone bearing" selection and the medium-
  imminence threats that slip through at high tau. URL: https://arxiv.org/abs/2409.11962
- [Kiefer et al. 2005, Accident Analysis & Prevention] "Developing an inverse-TTC crash-alert timing
  approach based on drivers' last-second braking judgments" — the inverse-TTC ALERT-TIMING trade-off (fire
  too early = nuisance/over-conservative; too late = collision) is the human-factors analogue of tau's
  firing-duty-cycle bracket (over-fire vs under-cover). URL: https://pubmed.ncbi.nlm.nih.gov/15667816/
- [2021] "Biologically Inspired Collision Avoidance Without Distance Information" — looming/tau gate that
  brakes from closing-rate WITHOUT explicit distance, matching d07's closing-speed x inverse-TTC gate.
  URL: https://arxiv.org/pdf/2103.12239

### Term 3: "minimally-invasive velocity filter frozen policy operating point robustness legged navigation"
- [Jung/Sreenath et al. 2024] "One Filter to Deploy Them All: Robust Safety for Quadrupedal Navigation in
  Unknown Environments" — **LOAD-BEARING (WebFetch-confirmed)**. An Observation-Conditioned Reachability
  (OCR) safety filter that WRAPS FROZEN hierarchical quadruped controllers with NO retraining and NO
  policy-specific tuning, modifying HIGH-LEVEL twist commands (forward v, yaw rate). Least-restrictive /
  minimally-invasive QP: passthrough when V(x,t) > 0 (outside danger), corrective only near the unsafe
  boundary — structurally identical to d07's "silent in open field, fires on cone." Two direct signals:
  (a) the least-restrictive QP (minimize deviation from nominal) is the "steering-preserving / smoother
  regulation" form that could reduce d07's induced-collision give-back; (b) it demonstrates ONE filter
  generalizing across heterogeneous frozen policies (learned, model-based, teleop) — evidence for the
  DEFERRED transfer-to-other-champions idea. URL: https://arxiv.org/html/2412.09989
- [2026] "Layered Safety: Enhancing Autonomous Collision Avoidance via Multistage CBF Safety Filters" — an
  intermediate OPERATING POINT that trades optimality vs robustness by minimally modifying the planner's
  intent at runtime; explicit "operating-point tradeoff" language matching the (tau x DELTA_MAX) ridge
  framing. URL: https://arxiv.org/html/2603.00338v1

## Interpretation (1-3 sentences)
The literature independently validates d07's bracketed two-failure-mode mechanism — DPCBF names precisely
the same "constant deceleration" (over-fire throttle) vs "large detour" (induced-collision) pair — but
CONFIRMS that no published work maps the 2D decel-bound x gating-threshold ridge d07 wants to sweep, so the
(tau x DELTA_MAX) grid is genuinely novel field work, not a re-derivation. "One Filter to Deploy Them All"
supplies both the least-restrictive / minimally-invasive QP form (a candidate fix for the induced-collision
give-back) and prior evidence that such a frozen-policy filter can transfer across heterogeneous policies
(supporting kkanbu's deferred transfer question). The kappa class-K gain in the canonical C3BF QP is the
literature's closest analogue to a joint firing-rate x conservatism knob, reinforcing that DELTA_MAX and
tau are two coupled axes of one operating point.
