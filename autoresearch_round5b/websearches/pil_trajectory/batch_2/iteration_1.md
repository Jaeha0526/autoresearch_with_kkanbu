# Iteration 1 — Stream `pil_trajectory`, Batch 2

## Search rationale
B1's mechanism analysis localized the -9.85 pp loss to the pure-pursuit TRACKER (mean|vy|=0, yaw <=17% of ceiling), not the waypoint head. Codebase inspection confirmed (a) tracker params (lookahead_index, MAF, max_speed, max_yaw_rate) are §5-tunable config knobs, and (b) pure-pursuit HARD-ZEROES vy (non-holonomic unicycle geometry). So the two highest-value field questions are: (1) what trackers RETAIN lateral motion that pure-pursuit discards (holonomic / learned), and (2) what does the lookahead/MAF tuning literature say about cornering aggressiveness in clutter, to prior the cheap param sweep. Terms target exactly these.

## Search terms used
1. "holonomic pure pursuit controller lateral velocity omnidirectional robot trajectory tracking"
2. "learned differentiable trajectory tracking controller waypoint to velocity policy quadruped navigation"
3. "pure pursuit lookahead distance tuning cornering accuracy oscillation tradeoff cluttered environment"

## Findings

### Term 1: "holonomic pure pursuit ... omnidirectional ... lateral velocity"
- [MDPI Biomimetics 2024] "Biomimetic Adaptive Pure Pursuit Control ... Inspired by Natural Motion Constraints" — adaptive PP that introduces adaptability in BOTH lateral and longitudinal dimensions (i.e. a PP variant that can modulate lateral motion). URL: https://www.mdpi.com/2313-7673/9/1/41 (fetch 403; snippet-level only)
- [Macenski et al. 2023] "Regulated Pure Pursuit for Robot Path Tracking" — the Nav2 RPP controller; regulates linear velocity by path curvature and proximity to obstacles + adaptive lookahead. URL: https://arxiv.org/pdf/2305.20026 (PDF binary unparseable; known: still differential-drive linear+angular output).
- KEY SNIPPET FINDING: "omnidirectional robots ... will be restricted from performing lateral movements if using TRADITIONAL pure pursuit approaches." Confirms the vy=0 fact is intrinsic to classic PP geometry, NOT a config bug — recovering vy requires a different controller class (MPC, sliding-mode, vector-field, or an adaptive/holonomic PP).
- [ResearchGate] "Trajectory Tracking Control of an Omnidirectional Mobile Robot Based on MPC" — MPC over the holonomic kinematic model achieves simultaneous translation+rotation tracking (a lateral-preserving alternative). URL: https://www.researchgate.net/publication/265599286

### Term 2: "learned differentiable trajectory tracking ... waypoint to velocity policy quadruped"
- [Zhu et al. 2026, J. Field Robotics] "Learning Accurate and Robust Velocity Tracking for Quadrupedal Robots" — learned controller; future reference appears as a HORIZON OF FUTURE WAYPOINTS appended to the obs for the tracking policy (feedforward waypoint conditioning). URL: https://onlinelibrary.wiley.com/doi/10.1002/rob.70028
- [SEA-Nav] differentiable CBF-based shield constrains a learned navigation policy to output SAFE velocity commands — a learned-tracker pattern that filters velocity for safety. URL: (via snippet; SEA-Nav quadruped navigation)
- [DATT, arxiv 2310.09053] "Deep Adaptive Trajectory Tracking for Quadrotor Control" — end-to-end learned trajectory tracker; pattern transfers (feedforward reference + learned residual). URL: https://arxiv.org/html/2310.09053
- Interpretation: a learned waypoint->velocity head conditioned on the predicted trajectory + obs is an established pattern and can output the full [vx,vy,vyaw] (no unicycle constraint), so it CAN preserve lateral evasion.

### Term 3: "pure pursuit lookahead ... cornering ... oscillation tradeoff"
- [arxiv 2603.28625] "Dynamic Lookahead Distance via RL-Based Pure Pursuit" — makes lookahead velocity-dependent / curvature-adaptive. URL: https://arxiv.org/html/2603.28625
- [arxiv 2602.18386] "Learning to Tune Pure Pursuit ... Joint Lookahead and Steering-Gain Control with PPO" — PPO maps speed + multi-horizon curvature to an online lookahead command. URL: https://arxiv.org/html/2602.18386
- CORE TRADEOFF (multiple sources, incl. stevengong.co/notes/Pure-Pursuit, MATLAB Nav docs): **SMALL lookahead -> agile cornering, faster directional changes, but oscillation/instability on straights; LARGE lookahead -> smoother/stable but CUTS CORNERS and poor on sharp turns.** URL: https://stevengong.co/notes/Pure-Pursuit ; https://www.mathworks.com/help/nav/ug/pure-pursuit-controller.html

## Interpretation (1-3 sentences)
Two cleanly separable batch-2 levers emerge: (i) a CHEAP, unambiguously §5-legal param sweep — lower `lookahead_index` (B0=5, mid-horizon) toward 1-3 to recover the back-loaded curvature the analysis showed pure-pursuit skips (field consensus: small lookahead = agile cornering), raise `max_yaw_rate`, and possibly toggle `use_lidar_safety`; this attacks the YAW-evasion deficit but CANNOT restore vy. (ii) A larger, boundary-call lever — replace geometric pure-pursuit with a holonomic/learned tracker (MPC over the holonomic model, or a learned waypoint+obs->[vx,vy,vyaw] head trained offline on the SAME demos) — the ONLY route to lateral (vy) evasion, since classic PP structurally zeroes it.
