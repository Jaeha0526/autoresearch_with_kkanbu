# Iteration 1 — Stream `d07`, Batch 3

## kkanbu's request
> I don't think this is a coverage problem anymore — B2 settled that, the circuit is genuinely density-invariant on the held-out family. So the question that actually bites is the one part-7 names: is δ0.16 a margin limit, not a competence limit? That's the unexplained thing I want to sit inside, and the d10-B2 collision→fall regression is the real constraint the field context has to speak to. I don't have enough field grounding on how to shift a clearance margin near contact WITHOUT destabilizing the gait, so I'd run these:
>
> TTC-gated reactive collision avoidance LIDAR local planner decel cap
> speed regulation near obstacles quadruped legged navigation fall stability tradeoff
> control barrier function clearance margin reactive braking mobile robot navigation
>
> The second one matters most to me — the whole d10-B2 lesson is that braking converted clips into falls, so the literature on the speed-vs-stability Pareto for legged platforms is exactly the failure mode I need bounded before I commit a decel-cap and a fall-rate guard. The third is because a CBF-style formulation is the cleanest principled way I know of to think about enforcing a clearance margin as a hard-ish constraint rather than a blunt penalty that the policy just pays its way through into a fall.

(graph confidence 0.668, llm_confidence 0.70, flagged=false)

## Search terms used
1. "TTC-gated reactive collision avoidance LIDAR local planner decel cap"
2. "speed regulation near obstacles quadruped legged navigation fall stability tradeoff"
3. "control barrier function clearance margin reactive braking mobile robot navigation"

## Findings

### Term 1: "TTC-gated reactive collision avoidance LIDAR local planner decel cap"
- [Davis/Karamouzas/Guy 2019] "NH-TTC: A gradient-based framework for generalized anticipatory collision avoidance" — gradient-based anticipatory avoidance using a smooth time-to-collision objective; differentiable TTC term, the canonical formulation for closing-speed-aware reaction. URL: https://arxiv.org/pdf/1907.05945
- [SACPlanner 2023] "Real-World Collision Avoidance with a Soft Actor Critic Local Planner and Polar State Representations" — RL local planner on a polar (LIDAR-like) state; relevant precedent for a learned reactive avoider in polar coordinates. URL: https://arxiv.org/pdf/2303.11801
- [2024] "Reactive Collision Avoidance for Safe Agile Navigation" — short-horizon reactive avoidance for agile platforms; TTC-style urgency from shortest-range LIDAR. URL: https://arxiv.org/pdf/2409.11962
- [Xiao et al. AURO 2022] "Motion planning and control for mobile robot navigation using ML" survey — confirms TTC = (shortest LIDAR range)/(speed along that bearing); a simple per-step urgency estimate, basis for quick reactive maneuvers. URL: https://www.cs.utexas.edu/~pstone/Papers/bib2html-links/auro22-xiao.pdf
- Key synthesis: TTC is computed directly from LIDAR shortest-range ÷ closing speed — cheap, no calibration; "decel cap" as an explicit constraint was NOT detailed in any source (it's an engineering knob, not a published primitive).

### Term 2: "speed regulation near obstacles quadruped legged navigation fall stability tradeoff"
- [Science Robotics 2025] "High-speed control and navigation for quadrupedal robots on complex and discrete terrain" — high-speed legged nav in geometrically complex terrain is hard due to high-DOF dynamics; uses a HIERARCHICAL pipeline that tracks synthesized speed + yaw-rate commands to stay safe. Implies a navigation layer that emits speed commands a low-level controller can execute without falling. URL: https://arxiv.org/pdf/2506.02835 (also https://www.science.org/doi/10.1126/scirobotics.ads6192)
- [Ames group 2023] "Safety-Critical Control with Bounded Inputs via Reduced Order Models" — enforces safety under BOUNDED control inputs via a reduced-order model; directly the "decel-cap" question (achievable braking is limited by actuation bounds, which limits the clearance you can guarantee). URL: https://arxiv.org/pdf/2303.03247 (PDF unreadable via fetch; relevance from title/abstract)
- [Frontiers Neurorobotics 2023] "Leg-body coordination strategies for obstacle avoidance and narrow space navigation of multi-segmented legged robots" — gait-level speed/stability tradeoff: faster gaits trade stability margin; tetrapod>tripod for stability. URL: https://www.frontiersin.org/journals/neurorobotics/articles/10.3389/fnbot.2023.1214248/full
- Key synthesis: confirms the d10-B2 failure shape — for legged platforms there IS a speed regime where stability/fall-margin degrades; the principled fix is to emit a regulated speed command (hierarchical) rather than a raw braking force, so the frozen low-level controller stays in its stable envelope.

### Term 3: "control barrier function clearance margin reactive braking mobile robot navigation"
- [2026] "Reactive Robot-Centric Safety for Autonomous Navigation in Constrained and Dynamic Environments" — CBF safety filter with an ELLIPSOIDAL (anisotropic, body-frame) safety envelope around the robot, not a uniform sphere; QP filter is "minimally invasive," nudges velocity only when safety at risk → gradual corrections, not emergency stops. (WebFetch confirmed: distance-based, but continuous CBF gives smooth steering before hard contact.) URL: https://arxiv.org/html/2605.15782
- [2024] "Reactive Robot Navigation Using Quasi-conformal Mappings and Control Barrier Functions" — provably-safe reactive nav by mapping workspace to a ball world; CBF guarantees clearance. URL: https://arxiv.org/pdf/2411.14908
- [collision-cone CBF, from search digest] — KEY DISTINCTION: distance-based CBFs activate reactively only when an obstacle is ALREADY close; collision-cone CBFs activate PROACTIVELY (gated on closing velocity/bearing), letting the robot adjust earlier → smoother, safer maneuvers. This is exactly the "TTC-gated" vs "blunt last-moment penalty" contrast d10-B2 ran afoul of. URL: https://arxiv.org/html/2404.05952v1 (MPC+CBF dynamic-env), collision-cone CBF literature.
- [2024] "Neural Control Barrier Functions for Safe Navigation" — learned CBF for nav; precedent for a learned safety term compatible with a neural policy. URL: https://arxiv.org/pdf/2407.19907

## Interpretation (1-3 sentences)
The field strongly supports kkanbu's instinct: the fix for the δ0.16 knife-edge is a clearance/closing-speed margin shaped as a SMOOTH, proactively-gated speed regulation (collision-cone / TTC-style activation before contact), NOT a blunt last-moment penalty — exactly the d10-B2 failure mode. For a legged platform the decel-cap and fall guard are physically grounded: braking authority is bounded by actuation (Ames reduced-order safety), and emitting a regulated SPEED command (hierarchical, low-level-controller-respecting) keeps the frozen gait controller inside its stable envelope instead of forcing it into a fall.
