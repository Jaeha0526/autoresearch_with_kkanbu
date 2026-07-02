# Websearch Report — Stream `pil_trajectory`, Batch 3

**Stream**: pil_trajectory | **Batch**: 3 | **Iterations**: 2 | **WebSearch**: 5 | **WebFetch**: 2 | **Cap hit**: no (ENOUGH at iter 2)

> Persisted by the orchestrator from the websearcher's inline return (bg-agent Write to websearches/ was permission-blocked; content authoritative).

## Search trace

### Turn 1 — trajectory-native evasion generation (gaps the d07 velocity report didn't cover)
- **Voronoi/clearance global planners**: Voronoi-Field + improved A* gives *controllable obstacle distance* by tuning navigation-area boundaries — near-drop-in clearance-routing that emits lateral-offset waypoints directly. [https://www.sciopen.com/article/10.1108/JICV-01-2022-0001 ; https://www.researchgate.net/publication/3344960 ; https://arxiv.org/pdf/2411.05279 ; https://arxiv.org/pdf/2307.08141]
- **BC of lateral-offset waypoints (DECISIVE)**: Liu et al. 2024 — a BC policy outputs lateral offsets on reference waypoints to nudge around obstacles, trained from a Pure-Pursuit/MPC path-tracker expert → resolves B3 open-question #2 affirmatively (the waypoint head CAN learn lateral-offset evasion). [https://arxiv.org/html/2409.05289v3 ; AWE https://www.researchgate.net/publication/372654832 ; https://www.nature.com/articles/s41598-022-23546-6]
- **Potential-field demo generation**: APF/VO/MPC are standard legitimate generators of evasive training trajectories. [https://www.frontiersin.org/journals/robotics-and-ai/articles/10.3389/frobt.2025.1658643/full ; https://arxiv.org/pdf/2209.10780 ; https://www.cs.utexas.edu/~pstone/Papers/bib2html-links/auro22-xiao.pdf]

### Turn 2 — the curvature(yaw)-vs-strafe(vy) fork (determines B3 tracking risk)
- **Pure-pursuit curvature**: curved evasive waypoints track via heading change (yaw) without lateral velocity; quadruped strafe-vs-curvature under-documented → verify loco-vy empirically. [https://it.mathworks.com/help/robotics/ref/purepursuit.html ; https://vinesmsuic.github.io/robotics-purepersuit/index.html ; https://duckietown.com/pure-pursuit-lane-following-with-obstacle-avoidance/]
- **A* inflation/margin → curved clearance waypoints**: raising the obstacle-inflation/safety margin pushes the min-length A* path to curve around obstacles with clearance; post-processing (arc-length resample + cubic spline) maximizes clearance → curvature-continuous margin-routed waypoints. [https://arxiv.org/html/2507.04086 ; https://arxiv.org/pdf/2204.08647 ; https://pmc.ncbi.nlm.nih.gov/articles/PMC8204187/]

## Dead ends
- Quadruped-specific holonomic-strafe-vs-curvature literature is sparse; loco-vy feasibility must be verified empirically against the frozen Go1JoystickFlatTerrain (same conclusion d07-B3 reached).
- Multi-agent ORCA/RVO dynamic avoidance irrelevant (forest obstacles static; single-agent core only).

## For the brainstormer
1. **Data-side diagnosis settled & convergent (B2 + d07-B1/B2): binding ceiling = expert's non-evasive repertoire, not architecture.** B3 = EXPERT/DATA-GENERATION track. The B2 stack (frozen B0 waypoint head + learned holonomic tracker) is reusable as-is; SINGLE new variable = the EXPERT. Control = B2 tracker on the old vy-zero demos.
2. **Cheapest reuse (verified)**: d07-B3's APF strafe+brake layer (`worktrees/d07/B3-E1/.../apf_reactive_layer.py`) at the `collect_demos_vmap.py` seam → robot physically strafes/brakes → positions inherit lateral/brake structure → `convert_to_trajectory_dataset_from_positions.py --horizon 10` (reads ACTUAL future positions, verified) emits lateral-offset waypoints for free. No new conversion code; same ~10k scale, δ=0.04, trajectory_scale=5.0.
3. **Decision fork on HOW to express evasion (distinct risk profiles):**
   - *Curvature/yaw* (raise A* inflation/safety margin or Voronoi clearance-routed global): lowest tracking risk — evasion is heading change, the channel B2 ALREADY recovers (gain lives here, corr 0.853). Caveat: amplifies the already-working axis → diminishing returns; demos already came from a 0.5m-margin A*.
   - *Brake/vx* (proximity-modulated slowdown via APF brake-only, vy_cap=0): safest genuinely-NEW primitive — unambiguously loco-trackable. Design target = calibrated near-obstacle-only brake (B2's failure was timeout-dominated over-caution from diffuse slowdown, so NOT blanket slowing).
   - *Strafe/vy* (APF strafe, vy_cap>0): highest-upside NEW primitive but loco-vy feasibility risk B2 never resolved (mean|vy|≈0.0002). Gate on the d07-B3 loco-vy feasibility check; brake-only is the fallback.
4. **BC learnability de-risked**: a BC waypoint policy provably learns lateral-offset evasive waypoints from a path-tracker expert (arXiv 2409.05289); AWE-style minimal-waypoint extraction is an optional compounding-error mitigation.
5. **Pre-register the same two B2/d07 falsifiers**: (a) loco-vy feasibility (fallback brake-only/curvature); (b) trajectory-space covariate shift (holonomic/clearance-routed expert visits states the clean A* never did, weakly LIDAR-cued → student may fail to imitate even when demonstrated). Win = δ0.12/0.16 tail success-lift + mechanism corroboration (eval mean|vy|>0.1 OR proximity-correlated vx-brake engaging) vs the 63.39 anchor.

## Citations
- Liu et al. 2024 BC+PPO obstacle nudging — https://arxiv.org/html/2409.05289v3
- Voronoi Field + A* controllable distance — https://www.sciopen.com/article/10.1108/JICV-01-2022-0001
- Voronoi clearance shortest path — https://www.researchgate.net/publication/3344960
- Superquadrics+Voronoi cluttered planning — https://arxiv.org/pdf/2411.05279
- POA passable-obstacle-aware — https://arxiv.org/pdf/2307.08141
- AWE waypoint extraction — https://www.researchgate.net/publication/372654832
- Look-ahead-point IL — https://www.nature.com/articles/s41598-022-23546-6
- Social-nav review (PF/VO demo gen) — https://www.frontiersin.org/journals/robotics-and-ai/articles/10.3389/frobt.2025.1658643/full
- Xiao et al. motion-planning survey (ILPP) — https://www.cs.utexas.edu/~pstone/Papers/bib2html-links/auro22-xiao.pdf
- MPC-as-expert — https://arxiv.org/pdf/2209.10780
- Pure pursuit curvature — https://it.mathworks.com/help/robotics/ref/purepursuit.html
- Pure pursuit lookahead trade-offs — https://vinesmsuic.github.io/robotics-purepersuit/index.html
- Pure pursuit + obstacle avoidance (quadruped gap) — https://duckietown.com/pure-pursuit-lane-following-with-obstacle-avoidance/
- A* inflation min-length / soft margin — https://arxiv.org/html/2507.04086
- Clearance-max path post-processing — https://arxiv.org/pdf/2204.08647
- A*-waypoints + learned local planner — https://pmc.ncbi.nlm.nih.gov/articles/PMC8204187/
