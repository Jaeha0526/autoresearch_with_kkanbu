# Iteration 2 — Stream `pil_trajectory`, Batch 2

## Search rationale
Iteration 1 established (i) classic PP zeroes vy and (ii) the lookahead tradeoff. Two gaps remained for the brainstormer's design: (1) FEASIBILITY of a LEARNED tracker trained on the SAME demos (no re-collection) — does the two-stage "predict waypoints -> learned controller tracks them" pattern exist and how is it supervised; (2) a CHEAP non-learned holonomic alternative (VFH / potential-field) and the quadruped-specific caveat that lateral motion is anisotropic/limited (frozen locomotion may not track vy well). Terms target these.

## Search terms used
1. "waypoint conditioned velocity tracking learned from demonstrations two-stage planner controller imitation"
2. "vector field histogram potential field local planner holonomic lateral velocity dense obstacle avoidance"
3. "quadruped omnidirectional sidestep lateral velocity obstacle avoidance navigation evasive maneuver"

## Findings

### Term 1: "waypoint conditioned velocity tracking learned from demonstrations two-stage planner controller"
- HIERARCHICAL planner-controller (PoPi / "Planner-Ordered Policy"): a global planner emits waypoints; a LOCAL motion-control policy is learned via IMITATION LEARNING to track them — exactly the two-stage decomposition pil_trajectory uses, but with a LEARNED local tracker instead of geometric PP. URL: https://www.cs.utexas.edu/~pstone/Papers/bib2html-links/auro22-xiao.pdf
- SUPERVISION pattern: "imitation learning can train a controller using demonstrations from an MPC/expert to obtain state-to-control mapping data; a feed-forward net takes relative position + orientation of the target waypoint + velocity as inputs" -> outputs control. Confirms a learned waypoint->velocity tracker is supervised from paired (waypoint, expert-velocity) demos — which pil ALREADY HAS (`v5_clean.hdf5` velocity + `v5_clean_trajectory.hdf5` waypoints are two views of the SAME demos; project.yaml `demo_dataset`/`demo_dataset_trajectory`). So a learned tracker needs NO re-collection. URL: https://arxiv.org/html/2605.11762 (NavOL, online IL)
- [arxiv 2410.06911] "Combining Planning and Diffusion for Mobility with Unknown Dynamics" — learns to track planner waypoints under unknown dynamics. URL: https://arxiv.org/html/2410.06911v1

### Term 2: "vector field histogram / potential field ... holonomic lateral ... dense obstacle"
- [Borenstein & Koren 1991] Vector Field Histogram (VFH) — real-time reactive local planner; builds a polar obstacle histogram from range data, picks the low-density sector, outputs steering + speed. "Takes into account the dynamics and shape of the robot and returns steering commands specific to the platform." A non-learned holonomic-capable local planner, BUT consumes LIDAR directly (reactive) rather than tracking predicted waypoints — would bypass the waypoint head, changing the paradigm. URL: https://en.wikipedia.org/wiki/Vector_Field_Histogram ; https://www.researchgate.net/publication/3298222
- [arxiv 2205.04928] "Fast Obstacle Avoidance Based on Real-Time Sensing" — potential-field-style holonomic avoidance retaining lateral motion. URL: https://arxiv.org/pdf/2205.04928
- Interpretation: VFH/potential-field offer lateral motion but are reactive planners, not waypoint trackers — using them would replace the waypoint paradigm rather than fix the tracker. Lower fit than a learned waypoint-conditioned tracker.

### Term 3: "quadruped ... lateral velocity ... evasive maneuver / motion anisotropy"
- [arxiv 2403.10101] "Agile and Safe Trajectory Planning for Quadruped Navigation with Motion ANISOTROPY Awareness" — KEY CAVEAT: quadruped motion is ANISOTROPIC; forward speed >> lateral; "fast lateral walking is a specific concern." So lateral (vy) commands are slower/costlier to execute and the FROZEN Go1 locomotion may track vy imperfectly. URL: https://arxiv.org/html/2403.10101v1
- [REBot, arxiv 2508.06229] reflexive evasion for quadrupeds via avoidance+recovery FSM — evasive maneuvers ARE achievable on quadrupeds but need low-latency reactive control. URL: https://arxiv.org/html/2508.06229
- Interpretation: matches the env command space `max_velocity=[1.5, 0.8, 1.2]` (vy capped at 0.8 < vx 1.5). A holonomic/learned tracker CAN command vy, but its payoff is bounded by anisotropy + the frozen locomotion's vy-tracking fidelity — the brainstormer should not assume vy evasion is as cheap as yaw evasion.

## ENOUGH — reason
The pivotal §5 question is fully resolved by codebase inspection (tracker params §5-tunable; classic PP structurally zeroes vy; learned/holonomic tracker is a load_checkpoint-side boundary call, not a frozen-rollout edit), and the field now supplies both the cheap-lever prior (small lookahead = agile cornering) and the bigger-lever feasibility (two-stage learned tracker supervised from the existing paired demos) plus its key caveat (quadruped motion anisotropy + frozen-locomotion vy fidelity). The brainstormer has what it needs to propose the slot.
