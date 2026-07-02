# Iteration 1 — Stream `d11`, Batch 4

## kkanbu's request
[verbatim, profile=scientist, learn=False, session 7b5f4dce]

"I want exactly one more pass, because the gap I actually care about isn't the
existence of CBF speed governors — B3 and the d10 lineage already gave me the
cone-gated C3BF form and the limited-actuation decel cap. The thing I can't yet
explain within my own framework is whether wrapping a clamp around a FROZEN policy
at inference counts as a legitimate tuning of the policy versus a new module —
that's the honest unresolved question for §12.7, and I won't file it away neatly.
So run: (1) "control barrier function safety filter frozen learned policy
inference-time velocity" — to nail the post-hoc-wrapper-as-filter framing;
(2) "density-invariant geometric speed limit reactive collision avoidance LIDAR"
— to confirm the per-step-geometry invariant-by-construction claim is grounded and
not my Occam's-razor instinct overreaching; (3) "legged robot deceleration limit
admissible braking frozen locomotion controller" — to pin the absorbable-decel
budget so the rescue can't tip a collision into a fall, which is the exact d10-B2
failure I refuse to reintroduce. If those three come back clean, that's ENOUGH —
the form is invariant-by-construction, the falsifier is already two-sided with the
fall-rate guard, and the single clearance-scaling scalar is the only thing left to
pilot. I'd rather stop searching and let the per-density falsifier render the
verdict than keep buying confidence I don't need."

(graph confidence 0.627; llm_confidence 0.70; not flagged)

## Search terms used
1. "control barrier function safety filter frozen learned policy inference-time velocity"
2. "density-invariant geometric speed limit reactive collision avoidance LIDAR"
3. "legged robot deceleration limit admissible braking frozen locomotion controller"

## Findings

### Term 1: "control barrier function safety filter frozen learned policy inference-time velocity"
- [Knödler et al. 2024/2025, "Safety on the Fly", arXiv 2410.11157] Runtime CBF
  safety filter wrapped around a **FIXED nominal policy, no retraining**. Explicitly
  framed as a POST-HOC MINIMAL MODIFICATION: solve a CBF-QP that minimizes
  ‖π_filt − π_nom‖² subject to a barrier constraint
  (L_f B + L_g B·u ≤ −α(B)), keeping the deployed action "close to a performant,
  possibly unsafe nominal policy." VERIFIED via WebFetch. URL: https://arxiv.org/html/2410.11157
- [Knödler et al., RA-L, "Constructing Robust Safety Filters via Policy CBFs"]
  Robust Policy-CBF (RPCBF) — approximates the robust value function of a system
  for an arbitrary nominal policy at runtime; the RPCBF-Safety-Filter "ensures safety
  for any unsafe nominal policy." URL: https://autonomousrobots.nl/assets/files/publications/25-knoedler-ral.pdf
- [arXiv 2404.12329] "Practical Considerations for Discrete-Time Implementations of
  Continuous-Time CBF-Based Safety Filters" — discrete-time (per-step) CBF filter
  implementation caveats (relevant: our cap is per-step geometry at control rate).
  URL: https://arxiv.org/pdf/2404.12329
- [safe-control-gym, arXiv 2109.06325] benchmark suite treating the safety filter as a
  standard modular wrapper around learning-based controllers. URL: https://arxiv.org/pdf/2109.06325
- Field-standard definition surfaced repeatedly: "a safety filter finds the minimal
  modification to a potentially arbitrary control input proposed by an uncertified
  control policy that still achieves safety" — i.e. the wrapper is a RUNTIME SHIELD,
  named as a distinct component, not a hyperparameter of the policy.

### Term 2: "density-invariant geometric speed limit reactive collision avoidance LIDAR"
- [Reactive Base Control, arXiv 2309.09393] A module "monitors obstacles detected by
  the 2D LiDAR in front of and behind the robot and **progressively scales base velocity
  as the robot approaches nearby objects**" — a clearance-conditioned speed scaling layered
  on top of a separate motion controller (the exact v_cap(c)-monotone-in-clearance shape).
  (WebFetch on the PDF failed — binary; finding from the indexed snippet.)
  URL: https://arxiv.org/pdf/2309.09393
- [Collision-cone reactive avoidance, MDPI Remote Sensing 12(6):975] Geometric
  collision-cone strategy: avoidance fires ONLY when the approach/closing vector points
  into the obstacle cone — grounds the "fired only when approach vector points into the
  obstacle cone" gating in established geometry. URL: https://www.mdpi.com/2072-4292/12/6/975
- [Omni-Perception, arXiv 2505.19214v2] CONTRAST case (VERIFIED via WebFetch): legged
  LIDAR collision avoidance done as an **end-to-end LEARNED** "velocity-blending" reward,
  NOT a frozen wrapper — i.e. the field's alternative to the post-hoc filter; generalizes
  across obstacle types but is integrated into the policy, not bolted on. URL: https://arxiv.org/html/2505.19214v2
- No paper uses the exact phrase "density-invariant geometric speed limit"; the
  invariant-by-construction claim is supported by the per-step geometric collision-cone +
  velocity-scaling primitives, not by a single named result. (Honest: the precise framing
  is this project's, consistent with — but not lifted from — the field.)

### Term 3: "legged robot deceleration limit admissible braking frozen locomotion controller"
- [Walking with Confidence, arXiv 1903.08327] Safety regulation for full-order biped
  models under **strong limits on available actuation torque** — formalizes that a legged
  body has a bounded admissible decel/braking authority (the "absorbable budget" the cap
  must respect to avoid converting a collision into a fall). URL: https://arxiv.org/pdf/1903.08327
- [Terrain-Aware Locomotion, arXiv 2212.00683] Locomotion frameworks bounded by kinematic
  limits and torque constraints — corroborates a measurable decel budget for the frozen loco
  layer. URL: https://arxiv.org/pdf/2212.00683
- No result frames the loco controller as literally "frozen" while a higher layer caps
  speed; the decel-budget concept is established, the "frozen + capped" composition is the
  project's. (Honest gap noted.)

## Interpretation (1-3 sentences)
All three terms came back grounded: the velocity safety filter IS a recognized field
primitive, and — critically for the §12.7 legality question — the literature uniformly
frames it as a NAMED, DISTINCT runtime component (a CBF-QP "minimal modification" /
"safety filter" / "runtime shield" around an arbitrary fixed nominal policy), not as a
hyperparameter of the underlying policy. The clearance-monotone velocity scaling, the
approach-cone gating, and the bounded legged decel budget each have independent support,
so the B4 cap is buildable and grounded; the open issue is purely whether bolting on a
named runtime component counts as "tuning-by-negation" or a new module.
