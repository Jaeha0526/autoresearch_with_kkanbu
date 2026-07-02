# Websearch Report — Stream `d11`, Batch 5

**Stream**: d11
**Batch**: 5
**Total iterations**: 2 (1 search turn + 1 terminal ENOUGH)
**Total WebSearch calls**: 3
**Total WebFetch calls**: 3 (all 3 succeeded — 2 arXiv /html/ + 1 arXiv PDF)
**Cap hit**: no (terminal ENOUGH on turn 2; 5-iteration cap not reached)
**kkanbu unreachable events**: 0 (HEALTHY; profile=scientist verified before first call)

## Conversation trace with kkanbu

### Turn 1
**kkanbu asked for** (chasing a DISTINCT inference-time construct, not a re-skin of the d07-B4
τ-filter's "early-trigger + direction-reroute" niche):
- "velocity obstacle inference-time collision avoidance holonomic lateral velocity quadruped"
- "control barrier function safety filter omnidirectional velocity command quadruped LIDAR runtime"
- "reachability-based failure prediction runtime intervention frozen policy shielding heading-committed"
  (search engine trimmed "heading-committed" as over-specific)

**Search resolution** (full detail in [iteration_1.md](iteration_1.md)):
- Term 1 → Key finding: the Velocity Obstacle is a per-step geometric construct selecting a
  collision-free *velocity vector* in ALL directions (incl. lateral) — confirms vy/vyaw is a genuine
  untapped avoidance channel, the exact DOF d11-B4's vx-only cap left frozen.
  [cite: https://dl.acm.org/doi/abs/10.1007/s10514-016-9580-2]
- Term 2 → Key finding: the field has a directly-buildable INFERENCE-ONLY CBF-QP that reroutes the
  FULL velocity command (vy/vyaw included) around a fixed policy, LIDAR-driven, near-zero modification
  in open space. (Reactive Robot-Centric arXiv 2605.15782 fetch-verified; Layered-Safety Go2
  arXiv 2603.00338 fetch-verified.) [cite: https://arxiv.org/html/2605.15782v1]
- Term 3 → Key finding: a differentiated anticipatory TRIGGER exists — FIPER predicts failure at
  runtime for a FROZEN policy WITHOUT failure data (OOD + action-uncertainty, conformal-calibrated),
  firing EARLIER than prior methods, before heading commitment — categorically distinct from a
  geometric TTC gate. [cite: https://arxiv.org/abs/2510.09459]

### Turn 2 — terminal
**kkanbu replied ENOUGH** → see [iteration_2.md](iteration_2.md). Reasoning: both halves of a distinct
d11-B5 lever are grounded with fetch-verified, legal inference-only constructs — (a) a non-TTC
anticipatory policy-internal failure/OOD trigger, (b) an untapped full-velocity (vy/vyaw) CBF-QP /
velocity-obstacle reroute channel — and the near-zero-modification-in-open-space property structurally
protects the low-density OOD regime kkanbu cares about. Further searching would be redundant.

## Citations summary (deduplicated)
- [van den Berg/Wilkie-lineage, Autonomous Robots] "Velocity obstacle based local collision avoidance
  for a holonomic elliptic robot" — https://dl.acm.org/doi/abs/10.1007/s10514-016-9580-2 — used in: iteration_1 Term 1
- [Curvature Velocity Obstacle survey (KTH)] — https://kth.diva-portal.org/smash/get/diva2:1836829/FULLTEXT01.pdf — used in: iteration_1 Term 1
- [Yamaguchi, Bena, Bahati, Ames 2026] "Layered Safety: Enhancing Autonomous Collision Avoidance via
  Multistage CBF Safety Filters" — https://arxiv.org/pdf/2603.00338 — used in: iteration_1 Term 2 (WebFetch-VERIFIED: full-velocity CBF filter, Go2 LIDAR, no retraining)
- [Reactive Robot-Centric Safety for Autonomous Navigation in Constrained and Dynamic Environments]
  arXiv 2605.15782 — https://arxiv.org/html/2605.15782v1 — used in: iteration_1 Term 2 (WebFetch-VERIFIED: full-3D-velocity CBF-QP min‖u−u_nom‖, inference-only, near-zero mod in open space, <20µs)
- [Knödler et al. RA-L] "Constructing Robust Safety Filters via Policy CBFs" — https://autonomousrobots.nl/assets/files/publications/25-knoedler-ral.pdf — used in: iteration_1 Term 2 (carried from B4)
- [Römer et al. 2025] "Failure Prediction at Runtime for Generative Robot Policies" (FIPER)
  arXiv 2510.09459 — https://arxiv.org/abs/2510.09459 — used in: iteration_1 Term 3 (WebFetch-VERIFIED: OOD + action-uncertainty anticipatory trigger on a frozen policy, no failure data)
- [Miller/Zeitler et al.] "Searching for Optimal Runtime Assurance via Reachability and RL"
  arXiv 2310.04288 — https://arxiv.org/html/2310.04288 — used in: iteration_1 Term 3 (RTA switch to certified backup)
- [Synthesizing Efficient and Permissive Programmatic Runtime Shields for Neural Policies]
  arXiv 2410.05641 — https://arxiv.org/pdf/2410.05641 — used in: iteration_1 Term 3 (action-projection onto admissible set)

## Dead ends
- The literal "heading-committed" qualifier on Term 3 was dropped by the search engine as over-specific;
  the runtime-shielding / failure-prediction results still landed on the intended anticipatory-trigger
  construct (FIPER), so not wasted — but no paper names the "intervene on an already-committed heading"
  case directly (consistent with d11-B4's finding that committed contacts resist patching; the fix the
  field offers is to predict/reroute BEFORE commitment, not after).

## For the brainstormer
- **A genuinely differentiated d11-B5 lever is grounded, distinct from both siblings.** It has two
  legal inference-only halves on the FROZEN champion: (a) a **non-TTC anticipatory TRIGGER** — a
  policy-internal failure/OOD predictor à la FIPER (arXiv 2510.09459: random-network-distillation OOD +
  action-chunk-entropy uncertainty, conformal-calibrated on successful rollouts, fires BEFORE heading
  commitment, no failure data), categorically different from d07-B4's geometric TTC gate; and (b) an
  **untapped ACTUATION channel** — a full-velocity (vy/vyaw, not vx-only) CBF-QP / velocity-obstacle
  reroute (Reactive Robot-Centric arXiv 2605.15782; Layered-Safety Go2 arXiv 2603.00338), the exact DOF
  d11-B4's vx-only cap left frozen.
- **The full-velocity CBF-QP is directly buildable and structurally low-density-safe.** Canonical form
  u* = argmin‖u − u_nom‖² s.t. per-LIDAR-point barrier constraint; near-ZERO modification in open space
  (arXiv 2605.15782), which structurally protects δ0.01–0.08 — the exact side the two-sided falsifier
  guards. Reads the same short-range LIDAR the champion sees; <20µs solve; no retraining, policy-side
  wrapper only (must NOT touch the six-density evaluator, per §12.7 — carry the B4 hard constraint).
- **Design the trigger→actuation handoff as a CONTROL, per kkanbu's explicit closing flag.** kkanbu
  wants the slot to isolate whether any gain comes from the anticipatory TIMING or the full-velocity
  ACTUATION — i.e. a factorized design (e.g. always-on CBF-QP vs FIPER-gated CBF-QP; and reroute-channel
  vx-only vs full-velocity) so a single combined win isn't over-read. This mirrors d11-B4 part 7's
  channel×timing ablation prescription.
- **Differentiation from d07-B4 must be explicit in the slot.** d07-B4 = TTC-triggered discrete
  steering-DEVIATION budget (a gated bearing nudge). d11-B5's reroute = QP-projection onto the safe-
  VELOCITY SET (opens vy/vyaw jointly, minimally invasive), optionally gated by an anticipatory
  policy-internal predictor rather than geometric TTC. Same frozen champion; different construct.
- **Benchmark to beat (re-derive):** frozen champion d07-B1 = 87.28 ± 0.56; stream prior best
  d11-B2 = 87.96 ± 0.83. δ0.16 champion tail = 74.3. Carry B4's two-sided fall-guarded falsifier
  (δ0.16 lift ≥ +4pp, no δ0.12 give-back, no δ0.01–0.08 regression, FLAT δ0.16 fall-rate).
- **Legality note (surface, do not resolve here):** as in B4, the field NAMES a CBF-QP a distinct
  runtime module. B4's kkanbu ruling held an inference-only policy-side wrapper LEGAL under §12.7
  (touches no training/loss/weights/architecture; core MLP bit-for-bit intact) provided it does NOT
  edit the immutable six-density evaluator. A FIPER-style predictor adds a small auxiliary network read
  at inference — confirm with kkanbu it is treated as eval-time post-processing (no gradients into the
  frozen champion), same class as the B4 cap, before building.
