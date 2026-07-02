# Websearch Report — Stream `pil_trajectory`, Batch 2

**Stream**: pil_trajectory
**Batch**: 2
**Total iterations**: 2
**Total WebSearch calls**: 6
**Total WebFetch calls**: 2 (both blocked — PDF binary unparseable + MDPI 403; snippet-level evidence used instead)
**Cap hit**: no (stopped at ENOUGH after iteration 2)

## Pivotal §5 finding (resolved by codebase inspection, not web)

**Q (from orchestrator): is the pure-pursuit tracker (a) trainable/replaceable, or (b) part of the immutable eval pipeline?**

**A: (a)-leaning HYBRID. The tracker is NOT in the frozen rollout. Its scalar parameters are explicitly §5-tunable config; the conversion function lives in the checkpoint-load path that B1 already legally extended; only the density-sweep rollout + composite scoring are immutable.**

Evidence:
- Conversion `trajectory_to_velocity` (pure pursuit) is defined in `src/navigation/imitation/forest/trajectory_to_velocity_wrapper.py` and invoked inside the loaded policy `apply_fn`/`apply_fn_batched` closure in `src/navigation/utils/load_checkpoint.py` (L472-525). Network -> 20D waypoints -> PP -> [vx,vy,vyaw].
- Tracker params read from the MUTABLE `trajectory_config` in `.../configs/Go1NavigationForestEnvV5/pil_trajectory/evaluation_config.py`: `lookahead_index=5`, `min_alignment_factor`(MAF)`=0.0`, `max_speed=0.75`, `max_yaw_rate=0.75`, `goal_threshold=0.5`, `use_lidar_safety` switch. program.md §5 lists "Control-side parameters — MAF, Pure-Pursuit lookahead_index, trajectory horizon" as CHANGEABLE; §12.5 + the config comment call them kkanbu-tunable. => tuning the tracker is unambiguously §5-legal.
- STRUCTURAL FACT: classic PP is non-holonomic (unicycle). `trajectory_to_velocity_wrapper.py` L223: `safe_vy = base_velocity[1]  # Always 0 from pure pursuit`. vy=0 is hard-wired by controller geometry — param tuning can NEVER restore lateral evasion; only a different (holonomic/learned) tracker can. Env DOES accept lateral cmds (`command_config.max_velocity=[1.5,0.8,1.2]`, vy<=0.8 m/s).
- A learned/holonomic tracker would live in `load_checkpoint.py`'s apply_fn — the SAME file B1 extended with a `cvae_trajectory` network-rebuild branch under code-review approval — NOT in the frozen `evaluator.py::evaluate()`. So it is a boundary judgment call for brainstormer + code-reviewer, but B1 sets precedent for load-side extensions.

## Search trace

### Turn 1 (iteration_1.md)
**Terms chosen** (and why): localize field knowledge to the tracker bottleneck B1 isolated — (1) holonomic/lateral-preserving trackers, (2) learned waypoint->velocity controllers, (3) lookahead/MAF tuning effects on cornering.
- "holonomic pure pursuit ... omnidirectional ... lateral velocity" -> [see iteration_1.md]
  - Key finding: traditional PP restricts lateral movement even on omnidirectional robots; recovering vy needs a different controller class (MPC/sliding-mode/adaptive-PP). [Biomimetics 2024 https://www.mdpi.com/2313-7673/9/1/41 ; Regulated PP https://arxiv.org/pdf/2305.20026 ; omni-MPC https://www.researchgate.net/publication/265599286]
- "learned differentiable trajectory tracking ... waypoint to velocity policy quadruped" -> [see iteration_1.md]
  - Key finding: learned trackers conditioned on a horizon of future waypoints are an established pattern and can output full [vx,vy,vyaw]. [Zhu 2026 https://onlinelibrary.wiley.com/doi/10.1002/rob.70028 ; DATT https://arxiv.org/html/2310.09053]
- "pure pursuit lookahead ... cornering oscillation tradeoff" -> [see iteration_1.md]
  - Key finding: SMALL lookahead = agile cornering / fast direction change but oscillation on straights; LARGE = smooth but CUTS CORNERS. B0's lookahead_index=5 (mid-horizon) is corner-cutting — lowering it should recover the back-loaded curvature the analysis showed PP skips. [stevengong.co/notes/Pure-Pursuit ; MATLAB nav docs ; dynamic-lookahead https://arxiv.org/html/2603.28625 ; PPO-tuned PP https://arxiv.org/html/2602.18386]

### Turn 2 (iteration_2.md)
**Terms chosen** (and why): close two design gaps — feasibility of a LEARNED tracker on the SAME demos, a cheap non-learned holonomic alternative, and quadruped lateral-motion caveats.
- "waypoint conditioned velocity tracking learned from demonstrations two-stage planner controller" -> [see iteration_2.md]
  - Key finding: hierarchical planner + IL-learned local tracker (PoPi) is standard; supervised from paired (waypoint, expert-velocity) demos — which pil already has (v5_clean velocity + v5_clean_trajectory waypoints = same demos) -> a learned tracker needs NO re-collection. [Xiao auro22 https://www.cs.utexas.edu/~pstone/Papers/bib2html-links/auro22-xiao.pdf ; NavOL https://arxiv.org/html/2605.11762]
- "vector field histogram / potential field ... holonomic lateral ... dense obstacle" -> [see iteration_2.md]
  - Key finding: VFH/potential-field give lateral motion but are REACTIVE LIDAR planners (bypass the waypoint head -> would change the paradigm), lower fit than a learned waypoint-conditioned tracker. [VFH https://en.wikipedia.org/wiki/Vector_Field_Histogram ; https://arxiv.org/pdf/2205.04928]
- "quadruped ... lateral velocity ... evasive maneuver / motion anisotropy" -> [see iteration_2.md]
  - Key finding: quadruped motion is ANISOTROPIC (vy << vx; cf. env cap 0.8 vs 1.5); lateral evasion is costlier and the FROZEN locomotion may track vy imperfectly — vy evasion is not as cheap as yaw evasion. [Motion-Anisotropy planning https://arxiv.org/html/2403.10101v1 ; REBot https://arxiv.org/html/2508.06229]

## Citations summary
- [Macenski et al. 2023] "Regulated Pure Pursuit for Robot Path Tracking" — https://arxiv.org/pdf/2305.20026 — iteration_1
- [Biomimetics 2024] "Biomimetic Adaptive Pure Pursuit Control" — https://www.mdpi.com/2313-7673/9/1/41 — iteration_1 (fetch 403, snippet only)
- "Trajectory Tracking Control of an Omnidirectional Mobile Robot Based on MPC" — https://www.researchgate.net/publication/265599286 — iteration_1
- [Zhu et al. 2026, J. Field Robotics] "Learning Accurate and Robust Velocity Tracking for Quadrupedal Robots" — https://onlinelibrary.wiley.com/doi/10.1002/rob.70028 — iteration_1
- [DATT] "Deep Adaptive Trajectory Tracking for Quadrotor Control" — https://arxiv.org/html/2310.09053 — iteration_1
- "Dynamic Lookahead Distance via RL-Based Pure Pursuit" — https://arxiv.org/html/2603.28625 — iteration_1
- "Learning to Tune Pure Pursuit ... PPO" — https://arxiv.org/html/2602.18386 — iteration_1
- Pure Pursuit notes (lookahead tradeoff) — https://stevengong.co/notes/Pure-Pursuit — iteration_1
- MATLAB Pure Pursuit Controller docs — https://www.mathworks.com/help/nav/ug/pure-pursuit-controller.html — iteration_1
- [Xiao et al., AuRo 2022] hierarchical planner + IL local controller (PoPi) — https://www.cs.utexas.edu/~pstone/Papers/bib2html-links/auro22-xiao.pdf — iteration_2
- [NavOL] "Navigation Policy with Online Imitation Learning" — https://arxiv.org/html/2605.11762 — iteration_2
- "Combining Planning and Diffusion for Mobility with Unknown Dynamics" — https://arxiv.org/html/2410.06911v1 — iteration_2
- [Borenstein & Koren 1991] Vector Field Histogram — https://en.wikipedia.org/wiki/Vector_Field_Histogram ; https://www.researchgate.net/publication/3298222 — iteration_2
- "Fast Obstacle Avoidance Based on Real-Time Sensing" — https://arxiv.org/pdf/2205.04928 — iteration_2
- "Agile and Safe Trajectory Planning for Quadruped Navigation with Motion Anisotropy Awareness" — https://arxiv.org/html/2403.10101v1 — iteration_2
- [REBot] "Reflexive Evasion Robot for Instantaneous Dynamic Obstacle Avoidance" — https://arxiv.org/html/2508.06229 — iteration_2

## Dead ends
- WebFetch of arxiv 2305.20026 (Regulated PP) — PDF returned as binary, unparseable; used known/snippet content instead.
- WebFetch of mdpi 2313-7673/9/1/41 (Biomimetic Adaptive PP) — HTTP 403; used search snippet ("adaptability in both lateral and longitudinal dimensions") instead.
- VFH / potential-field — surfaced but LOW FIT: they are reactive LIDAR planners that bypass the waypoint head, i.e. a different paradigm, not a tracker fix for pil_trajectory.

## For the brainstormer
1. **§5 verdict (act on this): the tracker is REPLACEABLE/TUNABLE, not eval-frozen.** Scalar params (`lookahead_index`, MAF, `max_speed`, `max_yaw_rate`, `goal_threshold`, `use_lidar_safety`) are explicitly §5-tunable in `evaluation_config.py`'s `trajectory_config`. A learned/holonomic tracker lives in `load_checkpoint.py`'s apply_fn (the file B1 already extended) — legal as a network-side artifact, but flag it for code-reviewer sign-off; the FROZEN line is `evaluator.py::evaluate()` rollout + composite scoring. pil_trajectory is NOT anchor-bounded.
2. **Cheapest high-value first move (unambiguously legal): a tracker param sweep on the PLAIN-MLP B0 checkpoint** — primarily LOWER `lookahead_index` from 5 toward 1-3 (field consensus: small lookahead = agile cornering; B0's mid-horizon index cuts corners and skips the back-loaded |y10|~1.2 m curvature the head DOES emit), plus raise `max_yaw_rate` and try `use_lidar_safety=True`. This attacks the YAW-evasion deficit (|vyaw|~17% of ceiling) with zero training cost. It CANNOT fix vy.
3. **Bigger lever for the vy=0 wall: replace geometric pure-pursuit with a LEARNED waypoint-conditioned velocity tracker** that outputs full [vx,vy,vyaw]. Feasible WITHOUT demo re-collection: supervise it from the existing paired demos (`v5_clean.hdf5` expert velocity <- input (predicted/GT waypoints + obs)); two-stage planner+IL-tracker (PoPi-style) is an established pattern. This is the ONLY route to lateral evasion, which classic PP structurally zeroes.
4. **Sequencing recommendation**: run the cheap param sweep FIRST to quantify how much of the 15.33 pp trajectory-mode handicap is recoverable by yaw-only re-tuning, BEFORE committing to a learned tracker. If the sweep saturates well below the pil_control velocity ceiling (78.72), the residual is the vy gap -> justifies the learned tracker.
5. **Caveat to bake into expectations**: quadruped motion is ANISOTROPIC (env caps vy at 0.8 vs vx 1.5) and the FROZEN Go1 locomotion may track lateral commands imperfectly — vy evasion's payoff is bounded and not as cheap as yaw evasion. Frame batch-2 as recovering tracker-discarded evasion toward 78.72, not beating the RL streams (83-86).
6. **Drop the CVAE head** (B1): its only realizable benefit (~12% bimodal tail) is dwarfed by its 76%-worse-fit capacity tax; the head was never the bottleneck.
