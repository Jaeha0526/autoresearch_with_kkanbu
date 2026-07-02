# Websearch Report — Stream `pil_trajectory`, Batch 5

**Stream**: pil_trajectory
**Batch**: 5
**Total iterations**: 2 (kkanbu returned ENOUGH on turn 2)
**Total WebSearch calls**: 3
**Total WebFetch calls**: 4 (3 usable: CCIL, CLIC, DWPP; 1 dead — LiDAR multi-constraint PDF did not parse)
**Cap hit**: no (well under the 5-iteration cap)
**kkanbu unreachable events**: 0
**kkanbu session**: cfd803fa-a730-4ffb-913b-814a77568973 (reused both turns; learn=False both calls; profile=scientist)

## Conversation trace with kkanbu

### Turn 1
**kkanbu asked for** (3 orthogonal terms, one per open question; did NOT return ENOUGH — wanted to ground the relabel-vs-reweight distinction, the LIDAR clearance-target derivation, and the inference-time reroute precedent):
- "label correction behavioral cloning arbitrary expert supervision geometry-aware target relabeling"
- "minimum clearance waypoint target LIDAR ring local goal reachability obstacle avoidance no map"
- "pure pursuit obstacle avoidance dynamic window trajectory reroute learned waypoint composition"

**Search resolution**:
- Term 1 (label correction vs loss reweighting) → [see iteration_1.md](iteration_1.md)
  - Key finding: **CLIC** (set-valued, task-geometry-aligned targets) is the exact precedent for our defect — an expert label arbitrary w.r.t. clearance; distinct from the dead reweighting lever. CCIL (dynamics-model corrective labels) is target-correction but only for covariate shift, not arbitrary labels. Hindsight/goal-conditioned relabeling confirms target correction is a recognized family. [cite: arXiv 2502.07645, 2405.19307, 1906.05838, 2002.11089]
- Term 2 (clearance-optimal LIDAR local goal, no map) → [see iteration_1.md](iteration_1.md)
  - Key finding: VFH / follow-the-gap / **Naive-Valley-Path** (valley = widest LIDAR gap = max-clearance heading) is the standard recipe to derive a min-clearance-margin target straight from the ring — supports the 88%-learnable DERIVED relabel as legal-in-kind. [cite: arXiv 2108.09117, 2006.00142]
- Term 3 (inference-time reroute over pure-pursuit / waypoints) → [see iteration_1.md](iteration_1.md)
  - Key finding: the BRAKE lives in the pure-pursuit VELOCITY stage — **Regulated Pure Pursuit** regulates speed by obstacle proximity; **DWPP** picks a safe-stop velocity window. A lateral-only waypoint nudge may be structurally unable to express a brake → the diagnostic reroute may need to touch the velocity conversion. [cite: DWPP arXiv 2601.15006, Nav2 RPP / Macenski 2023, MathWorks, Duckietown]

### Turn 2 — ENOUGH
**kkanbu's decision**: returned ENOUGH. CLIC = the supervision-correction anchor (intrinsically-arbitrary label case CCIL doesn't cover); VFH/valley-path = the clearance-relabel derivation from canonical LIDAR (legal-in-kind, scale fixed); and the Term-3 velocity-stage-brake tension is embraced — the diagnostic reroute may need to touch the velocity conversion, kept as a DIAGNOSTIC CEILING upper-bound with the "supervision-alone vs velocity-channel" structural question left open. No new terms. [see iteration_2.md](iteration_2.md)

## Citations summary
- [CLIC] "From Action Labels to Sets: Rethinking Action Supervision for Imitation Learning from Corrective Feedback" — https://arxiv.org/pdf/2502.07645 — used in: iteration_1 Term 1 (set-valued / task-geometry-aligned targets; the closest precedent to the arbitrary-expert-label defect). THE load-bearing citation for the relabel move.
- [Ke et al. 2024] "Data Efficient Behavior Cloning for Fine Manipulation via Continuity-based Corrective Labels" (CCIL) — https://arxiv.org/abs/2405.19307 — used in: iteration_1 Term 1 (dynamics-model corrective labels; target correction but only for covariate shift, NOT arbitrary labels — the contrast case).
- [Ding et al. 2019] "Goal-conditioned Imitation Learning" — https://arxiv.org/pdf/1906.05838 — used in: iteration_1 Term 1 (goal/target relabeling family).
- [Eysenbach et al. 2020] "Rewriting History with Inverse RL: Hindsight Inference for Policy Improvement" — https://arxiv.org/pdf/2002.11089 — used in: iteration_1 Term 1 (hindsight target relabeling, distinct from reweighting).
- [Wang & Fazlyab 2023] "Improving Behavioural Cloning with Positive Unlabeled Learning" — https://arxiv.org/html/2301.11734.pdf — used in: iteration_1 Term 1 (target-treatment, not loss-weight, lever).
- [Wang et al. 2020] "A real-time multi-constraints obstacle avoidance method using LiDAR" — https://arxiv.org/pdf/2006.00142 — used in: iteration_1 Term 2 (sector-based clearance/goal cost local-goal selection; PDF did not parse, taxonomy from search abstract).
- [Sánchez-Ibáñez et al. 2021] "OpenStreetMap-based Autonomous Navigation With LiDAR Naive-Valley-Path Obstacle Avoidance" — https://arxiv.org/html/2108.09117v5 — used in: iteration_1 Term 2 (valley = widest gap = max-clearance local heading, map-free; the clearance-relabel derivation recipe).
- [DWPP 2026] "Dynamic Window Pure Pursuit Considering Velocity and Acceleration Constraints" — https://arxiv.org/html/2601.15006 — used in: iteration_1 Term 3 (safe-stop velocity window; brake lives in the velocity stage).
- [Macenski et al. 2023] "Regulated Pure Pursuit for Robot Path Tracking" (Nav2 RPP) — https://docs.nav2.org/configuration/packages/configuring-regulated-pp.html ; https://www.researchgate.net/publication/371176216_Regulated_Pure_Pursuit_for_Robot_Path_Tracking — used in: iteration_1 Term 3 (clearance-driven speed regulation = the geometric brake at the pure-pursuit velocity stage).
- [MathWorks] "Path Following with Obstacle Avoidance in Simulink" — https://www.mathworks.com/help/nav/ug/path-following-with-obstacle-avoidance-in-simulink.html — used in: iteration_1 Term 3 (adaptive PP target reroute for collision-free tracking).
- [Duckietown] "Pure Pursuit Lane Following with Obstacle Avoidance" — https://duckietown.com/pure-pursuit-lane-following-with-obstacle-avoidance/ — used in: iteration_1 Term 3 (adaptive PP obstacle-avoidance layer).

## Dead ends
- WebFetch of the LiDAR multi-constraints PDF (arXiv 2006.00142) returned unparsed binary; the sector-based clearance/goal cost taxonomy was taken from the WebSearch abstract, not full text. No fabrication.
- CCIL turned out to be a CONTRAST, not a match: it corrects labels for covariate shift, not for intrinsically-arbitrary labels — so it does not directly precedent our relabel (CLIC does). Documented so the brainstormer does not over-cite CCIL.

## For the brainstormer
- **The relabel move has a named precedent — CLIC (arXiv 2502.07645)**: treat the supervision target as a SET of semantically-equivalent, task-geometry-aligned actions rather than the single arbitrary expert-lateral label. This is the field's answer to exactly the B4-proven defect (expert lateral offset 50.8% clearance-agreement = chance; 19% learnable vs 88% for the clearance target). It is a LABEL/TARGET correction, categorically distinct from the dead loss-reweighting lever (B4). Frame batch-5's relabel as this, not as another weighting scheme.
- **The clearance-optimal relabel is derivable from the canonical LIDAR ring** via VFH / follow-the-gap / Naive-Valley-Path (arXiv 2108.09117): the "valley" = widest gap = max-min-clearance local heading. This gives a concrete, map-free construction for the 88%-learnable min-clearance-margin waypoint target — a DERIVED relabel from canonical LIDAR/positions, scale unchanged, legal-in-kind with the existing v5_clean→trajectory derivation (kkanbu confirmed §5-legal as a method-side intervention).
- **SHARPENED CEILING QUESTION (the key new signal)**: literature (Regulated Pure Pursuit, DWPP) shows the BRAKE structurally lives in the pure-pursuit VELOCITY stage — RPP regulates linear speed by obstacle proximity; DWPP selects a safe-stop velocity window. Implication: a purely LATERAL waypoint nudge may be geometrically incapable of expressing a brake regardless of how correct the label is. So the diagnostic-ceiling reroute likely needs to touch the velocity/pure-pursuit conversion, NOT just the waypoints. kkanbu embraced this: stage the clearance-relabel + a VELOCITY-AWARE (clearance-regulated) reroute as the diagnostic CEILING.
- **Legality bounds to encode in the slot**: (i) the clearance RELABEL is legal (derived target, training-data scale fixed); (ii) the inference-time velocity-aware reroute is legal ONLY as a DIAGNOSTIC CEILING measurement (upper-bound signal), NOT a shippable policy — it touches the frozen eval/pure-pursuit path, so it must not be reported as the deliverable composite; keep the trainable deliverable = the relabeled head evaluated on the immutable eval path.
- **Falsifier hook (carry B4's discipline)**: the load-bearing metric is `frac_sensed_but_committed` at d0.12/d0.16 (pinned at 1.0 across all of B3/B4). Decoupled read: if relabel + velocity-aware reroute DROPS it and recovers dense-tier collisions → the label was the whole defect and (some) supervision correction suffices; if it stays ~1.0 even with the correct learnable target AND the geometric reroute in the loop → the frozen forward-committed core/velocity stage is the structural ceiling and the next lever moves UP-PLAN (unfreeze/brake the core, not correct it sideways). RPP/DWPP predict the latter is plausible — surface both outcomes as pre-registered.
- **Tool already exists**: `tools/supervision_target_diagnostics.py` (input-separability oracle + swap-target control) is the promoted diagnostic that produced the 88%-vs-19% learnability split — reuse it to verify the clearance relabel is faithfully learnable before spending closed-loop eval.
