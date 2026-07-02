# Websearch Report — Stream `pil_trajectory`, Batch 3

**Stream**: pil_trajectory
**Batch**: 3
**Total iterations**: 2 (kkanbu returned ENOUGH on turn 2)
**Total WebSearch calls**: 3
**Total WebFetch calls**: 4 (2 PDFs unreadable/oversized; 2 HTML pages returned usable signal)
**Cap hit**: no (well under the 5-iteration cap)
**kkanbu unreachable events**: 0
**kkanbu session**: b7e7cd59-5bcc-43f2-acb0-2371972c7b8e (reused both turns; learn=False both calls; profile=scientist)

## Conversation trace with kkanbu

### Turn 1
**kkanbu asked for** (3 terms; did NOT return ENOUGH — wanted to ground the planner-commitment-vs-sensing-coverage fork from B2 part 7):
- "collision-aware waypoint selection learned trajectory policy obstacle avoidance imitation learning"
- "behavior cloning waypoint horizon length covariate shift trajectory prediction navigation"
- "frontal LiDAR field-of-view coverage failure obstacle avoidance quadruped navigation"

**Search resolution**:
- Term 1 (planner-commitment arm) → [see iteration_1.md](iteration_1.md)
  - Key finding: a learned forward-dynamics model + Informed Trajectory Sampler SELECTS among candidate trajectories by a learned safety predictor for quadruped collision avoidance — the "collision-aware re-selection at fixed sensing, auxiliary module around a fixed controller" pattern. [cite: arXiv 2204.08647]
  - Supporting: BC-as-lateral-offset-on-a-committed-plan [arXiv 2409.05289]; diffusion collision-avoidance CAPE [arXiv 2511.22773].
- Term 2 (commitment-length arm) → [see iteration_1.md](iteration_1.md)
  - Key finding: selecting a subset of key waypoints REDUCES the effective BC horizon and mitigates compounding error → support that a shorter committed horizon helps. [cite: arXiv 2307.14326; NeurIPS Foster/Block/Misra 2024]
  - Caveat surfaced: waypoint abstraction is published to REDUCE closed-loop error vs velocity prediction — the opposite of our trajectory<velocity empirical state; the over/under-commit flanking tradeoff B2 measured has no published guidance (it is our own result).
- Term 3 (sensing-coverage arm) → [see iteration_1.md](iteration_1.md)
  - Key finding: a frontal head-mounted LiDAR has very limited near/low-obstacle coverage (avoided 0.34 m but missed a 0.3 m obstacle out of view); FOV/beam config strongly governs avoidance success — a concrete sensing-coverage failure mode relevant to our 2/3-collisions-never-engaged split. Our LIDAR is an immutable fixed 64-beam 2D ring, so this is a DIAGNOSTIC axis only, not a lever. [cite: Frontiers frobt.2025.1601862; PMC10747335]

### Turn 2 — ENOUGH
**kkanbu's decision**: returned ENOUGH and committed batch 3 to a SINGLE decisive experiment.
- **Committed direction (lever b)**: a **collision-aware auxiliary re-selection / nudge module** around the FIXED core-MLP (FDM/ITS-style or lateral-offset-style), trained at fixed sensing, that re-selects or nudges the committed 10-waypoint plan when an obstacle is sensed in the danger window.
- **Mandatory instrumentation**: a **frontal-cone-sampling diagnostic** from the start, so the falsifier separates two mechanisms: (i) the committed plan threads through obstacles the 64-beam frontal cone NEVER sampled = coverage-blind = immutable dead end; (ii) the plan SAW the obstacle and committed anyway = genuine commitment failure the module can fix.
- **Deprioritized (lever a)**: a trained shorter-horizon / lo3-centered waypoint student — because published horizon theory predicts the OPPOSITE of our trajectory<velocity state, an unresolved contradiction kkanbu would rather not build on.
- No new search terms (loop closed). [see iteration_2.md](iteration_2.md)

## Citations summary
- [Kim et al. 2022] "Learning Forward Dynamics Model and Informed Trajectory Sampler for Safe Quadruped Navigation" — https://arxiv.org/abs/2204.08647 (pdf https://arxiv.org/pdf/2204.08647) — used in: iteration_1 Term 1 (the FDM+ITS collision-aware-selection precedent; closest runnable analogue to lever b). WebFetch of the PDF returned binary; abstract page confirmed FDM+sampling-MPC+ITS but not sensor modality/FOV.
- [2024] "Trajectory Planning with Behavioral Cloning and PPO for Path-Tracking and Static Obstacle Nudging" — https://arxiv.org/html/2409.05289v1 — used in: iteration_1 Terms 1 & 2 (BC action = lateral offset on a committed trajectory).
- [2025] "CAPE: Context-Aware Diffusion Policy Via Proximal Mode Expansion for Collision Avoidance" — https://arxiv.org/pdf/2511.22773 — used in: iteration_1 Term 1 (collision-aware multimodal trajectory generation from demos).
- [2022] "SAFER: Safe Collision Avoidance using Focused and Efficient Trajectory Search with RL" — https://arxiv.org/pdf/2209.11789 — used in: iteration_1 Term 1 (focused candidate-trajectory search).
- [Shi et al. 2023] "Waypoint-Based Imitation Learning for Robotic Manipulation" — https://arxiv.org/pdf/2307.14326 — used in: iteration_1 Term 2 (waypoints reduce effective BC horizon / compounding error).
- [Foster, Block, Misra 2024, NeurIPS] "Is Behavior Cloning All You Need? Understanding Horizon in Imitation Learning" — https://dl.acm.org/doi/10.5555/3737916.3741750 — used in: iteration_1 Term 2 (canonical horizon/compounding-error theory).
- [2024] "Stable-BC: Controlling Covariate Shift with Stable Behavior Cloning" — https://arxiv.org/html/2408.06246v1 — used in: iteration_1 Term 2 (stability regularizer vs closed-loop covariate shift).
- [2025] "RoaD: Rollouts as Demonstrations for Closed-Loop SFT of Driving Policies" — https://arxiv.org/html/2512.01993 — used in: iteration_1 Term 2 (DAgger-family closed-loop covariate-shift fix).
- [Frontiers 2025] "Autonomous navigation of quadrupeds using coverage path planning with morphological skeleton maps" — https://www.frontiersin.org/journals/robotics-and-ai/articles/10.3389/frobt.2025.1601862/full — used in: iteration_1 Term 3 (frontal head-LiDAR near/low-obstacle coverage gap).
- [2023] "The Impact of LiDAR Configuration on Goal-Based Navigation within a DRL Framework" — https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10747335/ — used in: iteration_1 Term 3 (FOV/beam config governs avoidance success).
- [2024] "One Filter to Deploy Them All: Robust Safety for Quadrupedal Navigation in Unknown Environments" — https://arxiv.org/html/2412.09989 — used in: iteration_1 Term 3 (LiDAR-based dynamic safe-region construction).
- [2025] "REASAN: Learning Reactive Safe Navigation for Legged Robots" — https://arxiv.org/pdf/2512.09537 — used in: iteration_1 Term 3 (reactive safe legged navigation from range sensing).

## Dead ends
- WebFetch on arXiv PDFs is not usable in this harness: 2204.08647 returned raw binary; 2307.14326 exceeded the 10 MB content cap. HTML/abstract pages (arxiv.org/abs, emergentmind topic page) returned partial but usable signal. All findings above are from WebSearch summaries + the two usable HTML fetches — no fabrication.
- No published paper studies the project's exact over-commit (long lookahead, corner-cut) vs under-commit (short lookahead, goal-bearing wander) FLANKING tradeoff that B2's static-lookahead grid measured — that Pareto-knee-at-lo3 result is the project's own. Noted, not invented.
- The sensing-coverage arm (Term 3) is a real failure mode in the literature but is an IMMUTABLE for us (fixed 64-beam 2D ring) — usable only as a diagnostic, not a lever. kkanbu folded it into the falsifier rather than as a build axis.

## For the brainstormer
- **Committed batch-3 lever (kkanbu, ENOUGH turn 2)**: build a SINGLE decisive experiment = a **collision-aware auxiliary re-selection / nudge module** around the FIXED core-MLP (FDM/ITS-style learned-safety selection, or lateral-offset-on-the-committed-plan), trained at fixed sensing. It re-selects or nudges the committed 10-waypoint plan when an obstacle is sensed in the danger window — attacking the COMMITTED-PLAN binding constraint B2 isolated, not the conversion-layer lookahead knob (proven cosmetic) and not memory (B1, ruled out).
- **Mandatory instrumentation = the falsifier**: instrument the frontal-cone-sampling at every dense-tier collision. The card's expected_falsification must split the 2/3-never-engaged collisions into (i) coverage-blind (the 64-beam frontal cone never sampled the obstacle → no module can fix it → immutable dead end, paradigm verdict) vs (ii) sensed-but-committed (genuine commitment failure the module should convert). A composite lift that does NOT come with a measured drop in sensed-but-committed collisions is a window-slide, not a fix.
- **Respect immutables**: LIDAR-only fixed 64-beam 2D ring (NO FOV/beam change), trajectory_scale=5.0, horizon=10, core MLP (512,256,128). The collision-aware re-selection is an AUXILIARY MODULE around the core (§12.8 allows auxiliary perception/selection heads); it must NOT become a new paradigm or replace the core.
- **Carry the train/eval lookahead consistency warning**: trajectory eval uses lookahead_index that historically mismatched training (memory `project_r5_traj_eval_lookahead`); B2 also found static lo3 (74.39) >> lo5 anchor recipe. Whatever pure-pursuit conversion the new module uses, keep it train/eval-consistent and report the static-lookahead baseline (lo3) so the module's gain is attributable beyond the free +11pp eval-time lo3 win.
- **Deprioritized but documented (lever a)**: a trained shorter-horizon / lo3-centered student is the obvious cheaper alternative arm, but kkanbu set it aside because the published horizon theory (Shi 2023: waypoints reduce closed-loop error) predicts the OPPOSITE of our trajectory<velocity state — an unresolved contradiction. If the brainstormer wants a low-risk fallback slot, lever (a) is grounded and runnable; kkanbu just judged it less mechanistically decisive than the diagnostic-instrumented re-selection module.
- **Grounding is supportive, not drop-in**: the FDM+ITS quadruped precedent (Kim 2022) uses sampling-MPC over candidate trajectories with a learned safety predictor; CAPE/SAFER select collision-free trajectories from a candidate set. None is a direct match to a 10-waypoint pure-pursuit BC student, so the module is the project's own synthesis of "learned collision-aware candidate re-selection" applied to the committed waypoint plan at fixed 2D-ring sensing.
