# Summary So Far — Stream `privileged_rl`, Batch 3

## Current state relevant to this stream

**Anchor** (`state/anchors/privileged_rl.json`): `composite_weighted = 85.83` (single-seed anchor; CI collapsed to point). Per-density success: d0.01=99, d0.02=100, d0.04=99, d0.08=91, d0.12=89, **d0.16=64** (the weakest band, weight 2.5). Any B3 claim inside seed noise (~±2 pp on composite) is not a meaningful improvement.

**Cross-stream champion**: d07-B1 armA = 87.28 (CI [86.89, 88.00]).

**privileged_rl-B2 result** (`experiment_cards/privileged_rl/batch_2/B2.json`, parts 5/6/7): tested `ttc_brake`, a reactive-braking-at-contact tail-fix (k-coefficient sweep, winner k_0.3). 3-seed composite = **87.09 ± 1.94 (CI [85.11, 89.00])** — a STATISTICAL TIE with the champion, **NOT a beat**; +0.44 over B1 (within noise). Falsifier TRIGGERED: d0.16 rose only **+0.7 pp** (73.3 vs target ≥+4). FALSIFIED. Composite lift was carried by the d0.08 mid-band (+3.3), not the tail.

**Dominant failure mechanism (B2 part 6 — the round's pivotal quantified finding): the UNIVERSAL FROZEN-LOCO BRAKE CEILING.** The δ0.16 tail is collision-dominated (24% coll vs 2.3% timeout, 0.3% fall). The frozen read-only locomotion controller delivers ~0 SUSTAINED deceleration near contact (median −0.21 m/s², i.e. still ACCELERATING in); the robot reaches contact at ~1.40 m/s (cruise). The "brake-feasible lever" was an artifact of PEAK single-step decel (3–8 m/s²) the closed loop never sustains — a 10× penalty leaves speed-at-contact unmoved (~1.34–1.38 m/s; coefficient-proof). **84–86% of δ0.16 collisions are ALREADY KINEMATICALLY COMMITTED when the contact-horizon gate fires** (point-of-no-return ≈ 0.47 m clearance; gate fired at 0.30 m — too late, downstream of commitment). Near-zero timeout is the tell: the robot never decelerates, so it always reaches contact (collision), never stops short (timeout). This ceiling recurs across ~6 streams (d06/d10/d11/pure_rl/privileged_rl).

## Thesis for B3 (from B2 part 7)

Reward-shaped braking-AT-CONTACT for δ0.16 is a **DEAD CLASS** — out-of-envelope for the read-only loco. STOP attacking δ0.16 at the contact horizon. INSTEAD apply the **privileged critic's clearance signal at the APPROACH HORIZON**: a swept approach-speed prior gated on projected TTC in the **1.0–1.5 m band**, BEFORE the 0.47 m point-of-no-return, so the robot ENTERS the danger zone slower (lower speed-at-contact). Falsifier: δ0.16 ≥ +4 pp via LOWER speed-at-contact without regressing δ0.01–0.08. Fallback: if speed-at-contact still doesn't move, accept the ceiling and optimize the d0.08 mid-band where the loco responds.

**Distinctive privileged_rl lever** (vs siblings): use the PRIVILEGED CRITIC / teacher's clearance/value signal to shape the approach-speed prior — privileged-information-guided speed regulation, not a pure_rl LIDAR reward.

## Relevant prior websearch (batch_2 report `For the brainstormer`)

- Speed and clearance/safety lie on a SMOOTH Pareto (MDPI JMSE 13:2233) → falsifier must guard BOTH bands (δ0.16 lift AND no δ0.01–0.08 over-braking regression).
- A fast platform charges through dense gaps when actuation lag exceeds the control horizon (arXiv:2409.11962, Reactive Collision Avoidance / Safe Agile Navigation) — names the exact charge-through mechanism the B2 contact-brake could not actuate.
- Geometric-state-gated reward terms make a brake clutter-conditional (ScienceDirect S0019057824005032) to avoid the low-density regression without a curriculum.

## Cross-stream (surface to kkanbu, DO NOT duplicate)

- **d06-B3 (running)** attacks the same approach horizon via a pure_rl CBDR upstream reward + CaT decel-termination.
- **d11-B4 (running)** via an inference-time clearance speed cap.
- privileged_rl-B3's DISTINCTION must be the PRIVILEGED CRITIC signal — an approach-horizon speed prior guided by teacher/critic clearance, not a re-run of d06-B3's student-LIDAR CBDR.

## Known open questions

1. Prior art on **anticipatory / approach-horizon speed regulation gated on projected TTC at a FAR horizon** vs contact-horizon braking, for navigation in obstacle fields.
2. Using a **privileged critic/teacher value or clearance signal to shape a student's approach speed** (privileged-information-guided speed priors).
3. The **"enter slow" / speed-before-clutter** strategy vs "brake-in-clutter" when the low-level controller has a fixed decel ceiling.
4. How to make a frozen low-level controller's **morphological decel limit a HARD design constraint** the high-level respects (enter-slow-enough-to-stop; control-barrier / reachability framings).
