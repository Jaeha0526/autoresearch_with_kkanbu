# Websearch Report — Stream `d07`, Batch 3

**Stream**: d07 (hybrid — CHAMPION stream; privileged-teacher → LIDAR-student DAgger distillation, `dagger_student`)
**Batch**: 3
**Total iterations**: 2 (kkanbu turns; loop closed on ENOUGH at turn 2)
**Total WebSearch calls**: 3
**Total WebFetch calls**: 3 attempted (1 succeeded: 2605.15782 HTML; 2 failed: 2303.03247 PDF binary-unreadable, 2506.02835 size-limit — both grounded from WebSearch digests instead)
**Cap hit**: no (closed on ENOUGH at turn 2, well under the 5-iteration cap)

## Conversation trace with kkanbu

### Turn 1
**kkanbu framed the problem** (graph conf 0.668): "this is not a coverage problem anymore — B2 settled that." The biting question is part-7's "is δ0.16 a MARGIN limit, not a competence limit?" and the binding constraint is the d10-B2 collision→fall regression. It asked for field grounding on shifting a clearance margin near contact WITHOUT destabilizing the gait, requesting:
- "TTC-gated reactive collision avoidance LIDAR local planner decel cap"
- "speed regulation near obstacles quadruped legged navigation fall stability tradeoff" (flagged as MOST important)
- "control barrier function clearance margin reactive braking mobile robot navigation"

**Search resolution**:
- term 1 → [see iteration_1.md](iteration_1.md)
  - Key finding: TTC is computable directly from the LIDAR state (shortest-range ÷ closing speed) — cheap, calibration-free; NH-TTC gives a smooth differentiable TTC objective. "decel cap" is an engineering knob, not a published primitive. [cite: https://arxiv.org/pdf/1907.05945 ; https://www.cs.utexas.edu/~pstone/Papers/bib2html-links/auro22-xiao.pdf]
  - Supporting: SACPlanner — learned RL local planner on a polar/LIDAR-like state. [cite: https://arxiv.org/pdf/2303.11801]
- term 2 → [see iteration_1.md](iteration_1.md)
  - Key finding: legged high-speed nav uses a HIERARCHICAL pipeline that emits regulated SPEED+yaw commands the low-level controller can execute safely — regulate the command, not the force. [cite: https://arxiv.org/pdf/2506.02835]
  - Key finding: safety under BOUNDED control inputs — achievable braking is bounded by actuation, which bounds guaranteeable clearance (the decel-cap physics). [cite: https://arxiv.org/pdf/2303.03247]
  - Supporting: gait-level speed/stability tradeoff is real (faster gait → less stability margin). [cite: Frontiers Neurorobotics 2023 1214248]
- term 3 → [see iteration_1.md](iteration_1.md)
  - Key finding (LOAD-BEARING): distance-based CBFs activate only when an obstacle is ALREADY close; COLLISION-CONE CBFs activate PROACTIVELY, gated on closing velocity/bearing → earlier, smoother avoidance. Exactly the "TTC-gated smooth-early" vs "blunt last-moment penalty" contrast d10-B2 failed. [cite: https://arxiv.org/html/2404.05952v1]
  - Supporting (WebFetch-confirmed): minimally-invasive QP CBF filter, anisotropic ellipsoidal body-frame envelope, gradual corrections not emergency stops. [cite: https://arxiv.org/html/2605.15782]
  - Supporting: learned/neural CBF precedent compatible with a neural policy. [cite: https://arxiv.org/pdf/2407.19907]

### Turn 2
**kkanbu replied ENOUGH** ([see iteration_2.md](iteration_2.md)). Committed to: an auxiliary OUTPUT-side, TTC-gated, minimally-invasive regulator of the student's emitted 3D velocity command (proactive collision-cone-style activation), NOT a braking force and NOT core surgery. Decisive control: coverage-vs-invariance (Chollet) at the per-density level — the falsifier must show δ0.16 ≥ ~+4pp WITHOUT give-back at δ0.12 and no regression at δ0.01–0.08, guarding against a global-slowdown "window-slide" artifact.

## Citations summary
- [Davis/Karamouzas/Guy 2019] "NH-TTC: A gradient-based framework for generalized anticipatory collision avoidance" — https://arxiv.org/pdf/1907.05945 — used in: iteration_1 (term 1) — differentiable TTC objective
- [SACPlanner 2023] "Real-World Collision Avoidance with a Soft Actor Critic Local Planner and Polar State Representations" — https://arxiv.org/pdf/2303.11801 — used in: iteration_1 (term 1)
- [2024] "Reactive Collision Avoidance for Safe Agile Navigation" — https://arxiv.org/pdf/2409.11962 — used in: iteration_1 (term 1)
- [Xiao et al. AURO 2022] "Motion planning and control for mobile robot navigation using ML" (survey) — https://www.cs.utexas.edu/~pstone/Papers/bib2html-links/auro22-xiao.pdf — used in: iteration_1 (term 1) — TTC = range÷closing-speed
- [Science Robotics 2025] "High-speed control and navigation for quadrupedal robots on complex and discrete terrain" — https://arxiv.org/pdf/2506.02835 (https://www.science.org/doi/10.1126/scirobotics.ads6192) — used in: iteration_1 (term 2) — hierarchical regulated-speed command
- [Ames group 2023] "Safety-Critical Control with Bounded Inputs via Reduced Order Models" — https://arxiv.org/pdf/2303.03247 — used in: iteration_1 (term 2) — bounded-braking / decel-cap physics
- [Frontiers Neurorobotics 2023] "Leg-body coordination strategies for obstacle avoidance and narrow space navigation of multi-segmented legged robots" — https://www.frontiersin.org/journals/neurorobotics/articles/10.3389/fnbot.2023.1214248/full — used in: iteration_1 (term 2) — gait speed/stability tradeoff
- [2024] "Robot Safe Planning In Dynamic Environments Based On MPC Using Control Barrier Function" — https://arxiv.org/html/2404.05952v1 — used in: iteration_1 (term 3) — collision-cone vs distance-based CBF distinction (LOAD-BEARING)
- [2026] "Reactive Robot-Centric Safety for Autonomous Navigation in Constrained and Dynamic Environments" — https://arxiv.org/html/2605.15782 — used in: iteration_1 (term 3) — minimally-invasive QP filter, ellipsoidal envelope (WebFetch-confirmed)
- [2024] "Reactive Robot Navigation Using Quasi-conformal Mappings and Control Barrier Functions" — https://arxiv.org/pdf/2411.14908 — used in: iteration_1 (term 3)
- [2024] "Neural Control Barrier Functions for Safe Navigation" — https://arxiv.org/pdf/2407.19907 — used in: iteration_1 (term 3) — learned-CBF precedent

## Dead ends
- "decel cap" as a named published primitive → none exists; it is an engineering knob. kkanbu explicitly accepted this ("I never needed a literature constant, I needed the principled shape").
- No off-the-shelf protocol fuses a TTC/collision-cone safety filter with a DISTILLED LIDAR student emitting velocity to a FROZEN low-level controller — the brainstormer must construct the output-side regulator; the literature gives the shape (proactive, closing-velocity-gated, minimally-invasive), not a drop-in.
- WebFetch unreliable here (2303.03247 PDF returned binary; 2506.02835 exceeded size limit) — both grounded from WebSearch digests; no claim depends on full-text those digests didn't state.

## For the brainstormer
- **Direction committed (kkanbu ENOUGH, turn 2): an auxiliary OUTPUT-side velocity-command regulator, NOT a braking force and NOT core-MLP surgery.** Act on the student's emitted 3D velocity command; the immutable (512,256,128) core stays untouched (auxiliary output head around the core is §5/§12.8-legal).
- **Activation must be PROACTIVE and closing-velocity-gated (collision-cone / TTC style), not a blunt last-moment penalty.** The d10-B2 failure (blunt PPO closing-speed penalty → 84.30, collisions converted to FALLS) is the precise anti-pattern; distance-based last-moment triggers are what to avoid. [2404.05952 collision-cone vs distance-based; 1907.05945 smooth TTC]
- **TTC is computable from the existing LIDAR state** (shortest-beam range ÷ closing speed along that bearing) — no new sensor, no new obs contract. Use it to GATE the regulation so it fires only on genuine closing-velocity risk. [Xiao AURO-2022; NH-TTC]
- **Regulate a SPEED command, respecting the frozen low-level controller's stable envelope** — for legged platforms the safe lever is a regulated command the gait controller can execute, NOT a raw braking force that pushes it out of envelope into a fall. Pair with a decel-cap (bounded command change) and a fall-rate guard. [Science Robotics 2506.02835; Ames bounded-input 2303.03247; Frontiers gait tradeoff]
- **THE decisive control (kkanbu's hard requirement): a PER-DENSITY falsifier that distinguishes a genuine δ0.16 tail fix from a global-slowdown window-slide.** Must show δ0.16 ≥ ~+4pp AND no give-back at δ0.12 AND no regression at δ0.01–0.08. A smooth gate that just slows the robot everywhere is the mirror-image speed-vs-safety Pareto trap (the same artifact d10 already named) and must be falsified, not rationalized.
- **Benchmark/immutables**: beat the within-stream champion d07-B1 armA = 87.28 ± 0.56 (3-seed); anchor_reference = privileged_rl (85.83). Note d11-B2 (beta sweep on this same armA recipe) already sits at 87.96 (tie) — the bar to clear as a real step-up is a CI above the champion, driven by the δ0.16 tail specifically. LIDAR-only student, frozen loco, dagger_student substrate, δ=0.04 queries — all unchanged.
