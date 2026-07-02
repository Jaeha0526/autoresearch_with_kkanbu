# Iteration 1 — Stream `d11`, Batch 5

## kkanbu's request
(verbatim) "The diagnosis here is clean, and I want to honor it rather than file it away too
neatly: batch-4 was inert because it acted on the wrong channel (speed, not heading) too late
(near-contact, not anticipatory). The sibling already owns 'early-trigger + direction-reroute,'
so the interesting boundary condition isn't 'do it earlier and steer' — that niche is taken. The
live question is whether there's a DISTINCT inference-time construct that changes WHETHER without
being a re-skin of the tau-filter. So I'd search to map the field around lateral/omnidirectional
actuation the frozen champion isn't already exploiting, and around shields that manipulate the full
velocity command (vy/vyaw) rather than just vx. Concretely: (1) 'velocity obstacle inference-time
collision avoidance holonomic lateral velocity quadruped' — to see if the vy/vyaw degrees of freedom
the cap left frozen are a genuine untapped channel; (2) 'control barrier function safety filter
omnidirectional velocity command quadruped LIDAR runtime' — CBF acting on the full 2D velocity, not
decel-only, on a fixed policy; (3) 'reachability-based failure prediction runtime intervention frozen
policy shielding heading-committed' — because the δ0.16 tail being heading-committed is the crux, and
I want to know if the field has a construct that intervenes on already-committed approaches or predicts
irrecoverability before commitment. That third one is the one I'd chase hardest, since the committed-
heading failure mode is the anomaly that resists the obvious fix — and that resistance is exactly the
signal that a real, differentiated lever might live there rather than in another speed-softener."

(confidence 0.835; llm_confidence 0.70; not flagged)

## Search terms used
1. "velocity obstacle inference-time collision avoidance holonomic lateral velocity quadruped"
2. "control barrier function safety filter omnidirectional velocity command quadruped LIDAR runtime"
3. "reachability-based failure prediction runtime intervention frozen policy shielding" (heading-committed dropped by search engine as too specific)

## Findings

### Term 1: "velocity obstacle ... holonomic lateral velocity quadruped"
- [Wilkie/van den Berg-lineage; Autonomous Robots] "Velocity obstacle based local collision avoidance for a holonomic elliptic robot" — the VO for robot A vs obstacle B is the SET of *linear velocities* (all directions, incl. lateral) that cause a collision within a finite time horizon; choosing any velocity OUTSIDE the VO cone avoids — i.e. the avoidance lever is the full velocity DIRECTION, not speed magnitude. URL: https://dl.acm.org/doi/abs/10.1007/s10514-016-9580-2
- [Curvature Velocity Obstacle] For non-holonomic robots the input is (linear, angular) velocity drawing circular arcs — the natural vyaw analogue. URL (snippet, via KTH survey): https://kth.diva-portal.org/smash/get/diva2:1836829/FULLTEXT01.pdf
- Interpretation: confirms vy/vyaw is a genuine untapped avoidance channel — VO is a per-step geometric construct selecting a collision-free *velocity vector*, exactly the DOF d11-B4's vx-only cap left frozen.

### Term 2: "CBF safety filter omnidirectional velocity command quadruped LIDAR runtime"
- [Yamaguchi, Bena, Bahati, Ames 2026 "Layered Safety: Enhancing Autonomous Collision Avoidance via Multistage CBF Safety Filters"] arXiv 2603.00338 — WebFetch-VERIFIED: a runtime CBF filter that minimally modifies the nominal velocity command across **lateral and angular** components (not just forward speed), wraps an existing controller **without retraining**, LIDAR-point-cloud driven, validated on Unitree Go2. "Multistage" = layered/sequential CBF constraints per obstacle. URL: https://arxiv.org/pdf/2603.00338
- [Reactive Robot-Centric Safety for Autonomous Navigation in Constrained and Dynamic Environments] arXiv 2605.15782 — WebFetch-VERIFIED: real-time CBF-QP filter u* = argmin‖u − u_nom‖ s.t. safety, acting on the **full 3D velocity vector** (lateral+forward+angular), **inference-only no retraining**, per-LIDAR-point time-varying CBF (body-frame ellipsoid → world-frame via rotation matrix), NEAR-ZERO modification in open space (structurally protects low-density), solves 800–1300 constraints in <20µs, traverses narrow passages where distance-only methods deadlock. URL: https://arxiv.org/html/2605.15782v1
- [Knödler et al. RA-L] "Constructing Robust Safety Filters via Policy CBFs" — safety for ANY unsafe nominal policy (carried from B4). URL: https://autonomousrobots.nl/assets/files/publications/25-knoedler-ral.pdf
- Interpretation: the field HAS a directly-usable, inference-only, LIDAR-driven CBF-QP that reroutes the FULL velocity command (vy/vyaw included) around a fixed policy — a distinct construct from d07-B4's TTC-triggered discrete steering-deviation budget (a QP-projection onto the safe velocity set vs a gated bearing nudge).

### Term 3: "reachability-based failure prediction runtime intervention frozen policy shielding"
- [Römer et al. 2025 "Failure Prediction at Runtime for Generative Robot Policies" (FIPER)] arXiv 2510.09459 — WebFetch-VERIFIED: predicts failure at runtime for a FROZEN generative policy WITHOUT failure data, via (i) OOD detection (random network distillation in the policy embedding) + (ii) an action-chunk entropy uncertainty score, aggregated over a short window, conformal-calibrated on successful rollouts; predicts failures "more accurately and EARLIER than existing methods" — an anticipatory alarm BEFORE commitment. URL: https://arxiv.org/abs/2510.09459
- [Miller/Zeitler et al. "Searching for Optimal Runtime Assurance via Reachability and RL"] arXiv 2310.04288 — runtime-assurance switching between an untrusted controller and a certified safe backup, reachability-defined switch set. URL: https://arxiv.org/html/2310.04288
- [Synthesizing Efficient and Permissive Programmatic Runtime Shields for Neural Policies] arXiv 2410.05641 — programmatic shield projecting actions onto an admissible set at runtime. URL: https://arxiv.org/pdf/2410.05641
- Interpretation: there IS a differentiated TRIGGER construct — a policy-internal anticipatory failure predictor (OOD + action-uncertainty) that fires BEFORE the champion commits its heading, orthogonal to the geometric TTC trigger d07-B4 uses. This is the "distinct inference-time construct" kkanbu chased hardest: predict irrecoverability early, then hand off to a full-velocity reroute (Term 2) or a certified backup (RTA).

## Interpretation (summary)
The two halves of a differentiated d11-B5 lever are now grounded: (a) a TRIGGER that is not a re-skin
of TTC — an anticipatory policy-internal failure/OOD predictor (FIPER) that fires before heading
commitment; and (b) an ACTUATION channel the champion leaves frozen — a full-velocity CBF-QP / velocity-
obstacle reroute of vy/vyaw (Reactive Robot-Centric arXiv 2605.15782; Layered-Safety Go2 arXiv 2603.00338),
inference-only, LIDAR-driven, near-zero intervention in open space. Both are legal inference-time wrappers
on the frozen champion.
