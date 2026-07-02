# Summary So Far — Brainstormer, Stream `d07`, Batch 3

Stream `d07` is the **CHAMPION** stream (privileged-teacher → LIDAR-student DAgger
distillation, `dagger_student`). Champion = `d07-B1` armA (raw-LIDAR DAgger) =
**87.28 ± 0.56** composite (3-seed). `d11-B2` (beta sweep on this same armA recipe)
already ties at 87.96 — so the bar for a *real* step-up is a CI **above** 87.28,
**driven by the δ0.16 tail specifically**, not a global window-slide.

## 1. This stream-batch's websearch findings
(Source: `websearches/d07/batch_3/report.md`; kkanbu closed on ENOUGH at turn 2.)
- **kkanbu already committed a direction** (turn-2 ENOUGH): an auxiliary **OUTPUT-side
  velocity-command regulator** of the student's emitted 3D velocity command — NOT a
  braking force, NOT core-MLP surgery (an aux output head around the immutable core is
  §5/§12.8-legal). [report.md "For the brainstormer"]
- **Activation must be PROACTIVE + closing-velocity-gated** (collision-cone / TTC style),
  not a blunt last-moment penalty. Distance-based last-moment CBFs fire only once an
  obstacle is *already* close; **collision-cone CBFs fire proactively on closing
  velocity/bearing** → earlier, smoother avoidance. [arXiv 2404.05952, LOAD-BEARING;
  1907.05945 smooth differentiable TTC]
- **TTC is computable from the existing LIDAR state** (shortest-beam range ÷ closing
  speed along that bearing) — no new sensor, no new obs contract. Use it to *gate* the
  regulation. [Xiao AURO-2022 survey; NH-TTC 1907.05945]
- **Regulate a SPEED command inside the frozen low-level controller's stable envelope**,
  paired with a **decel-cap** (bounded command change) + a **fall-rate guard** — for
  legged platforms a raw braking force pushes the gait out of envelope into a fall
  (the exact d10-B2 failure mode). [Science Robotics 2506.02835 regulated-speed command;
  Ames 2303.03247 bounded-input braking physics; Frontiers 1214248 gait speed/stability
  tradeoff]
- **kkanbu's hard requirement (decisive control):** a **PER-DENSITY falsifier**
  distinguishing a genuine δ0.16 tail fix from a global-slowdown window-slide — must show
  **δ0.16 ≥ ~+4pp AND no give-back at δ0.12 AND no regression at δ0.01–0.08**.

## 2. Project conventions for this stream (verbatim from program.md)
- §12.6: "**d06–d07**: combination / improvement of the paradigm streams. … batch-1
  designs from paradigm priors (blind to siblings); batches 2–4 fold in whatever sibling
  results have completed." (d07 = hybrid/improvement stream.)
- §12.8: "only auxiliary modules around the immutable core MLP are free … Specifying a
  non-default LIDAR architecture is a kkanbu-available design decision in any stream's
  slot proposal (assuming it doesn't violate the core-MLP immutability — auxiliary
  perception heads around the core are free)."
- §5 (immutable): "**Network hidden sizes for the core policy MLP**: `(512, 256, 128)`.
  Non-negotiable. Auxiliary modules around the core MLP may have their own
  dimensionalities — those are free."
- §5 (immutable): "**Training distribution is fixed throughout training (no curriculum
  learning).** … Optimization-side schedules (LR, warmup, batch size, exploration noise
  / entropy coefficient) are permitted — these are not curriculum."
- §12 cross-stream: "**LIDAR**: 64 beams, 2D ring topology. Beam 63 is adjacent to beam
  0." / "Action space (RL & PIL-Control): 3D body-frame velocity (v_x, v_y, v_yaw)." /
  eval = six-density sweep {0.01,0.02,0.04,0.08,0.12,0.16} weighted [1,1,1,1.5,2,2.5]/9.0.

## 3. Within-stream prior cards (R5)
Champion recipe (frozen baseline for B3) = `d07-B1` armA: privileged_rl-B0 PPO teacher
→ raw-LIDAR DAgger student into the immutable (512,256,128) core; DAgger correction
queries ONLY at fixed δ=0.04; build_commit 59f96ec. anchor_reference=[privileged_rl]
(85.83). (Card: `experiment_cards/d07/batch_1/B1.json`.)
- **d07-B1** (status complete): the APRL density-invariance aux *input* head was
  **FALSIFIED in the wrong direction** (Δ=−11.54 composite; head loses fine bearing
  geometry). armA raw-LIDAR DAgger = **87.28 ± 0.56** is the champion. Part-7 flipped the
  question to: is armA's circuit *already* density-invariant, or a memorized union?
- **d07-B2** (status complete; anchor_reference=[privileged_rl, pil_control]): PVR-style
  GATE-conjunction holdout. Held-out-family falsifier **SURVIVED** (composed circuit looks
  genuinely density-invariant). Mechanism work pinned the real frontier: **at δ0.16 both
  arms sit in an intrinsic knife-edge margin regime** — ~76% of episodes near min-clearance
  margin, ~32/100 outcome-flips, **collision-count variance not behavior variance**,
  composite RNG-dominated. Part-7 verdict: "**is the δ0.16 ceiling a competence limit or a
  margin limit?** If failures are knife-edge coin-flips at identical operating points, no
  amount of scene-coverage moves it; **the lever has to be the reactive operating point
  itself — the closing-speed/clearance margin near contact.**" Part-7 even pre-names the
  B3 experiment: "hold the distilled circuit fixed and toggle ONE thing that directly
  shifts the margin distribution — a short-range braking/closing-speed term — and check
  whether the knife-edge mass at δ0.16 actually thins … rather than just sliding the
  competence window." (Card: `experiment_cards/d07/batch_2/B2.json`.)

## 4. Cross-stream R5 cards relevant to this stream
- **d10-B2** (the BLUNT anti-pattern): added ONE PPO reward term
  `−k·closing_speed·1[min_beam_range < d_gate]` on the pure_rl-B0 restore recipe, swept k.
  Result at piloted peak k=0.5 = **84.30 ± 0.42** — a REGRESSION; the blunt closing-speed
  penalty **converted collisions into FALLS** (gait pushed out of envelope). This is the
  precise anti-pattern the B3 regulator must avoid: proactive/collision-cone-gated +
  decel-capped + fall-rate-guarded, not a blunt last-moment penalty.
  (Card: `experiment_cards/d10/batch_2/B2.json`.)

## 5. Reopen candidates in this stream
None. `d07-B1` and `d07-B2` both have `reopen_candidate: false`, status `complete`.

## 6. What is UNKNOWN
The single open question d07 has converged on (B2 part-7 + d10/d11 independently):
**Is the δ0.16 ceiling a competence limit or a margin limit, and can an output-side
reactive regulator thin the knife-edge margin mass WITHOUT a global slowdown?**

Specific sub-unknowns for kkanbu's proposal to pin down:
1. **The precise gate form.** Collision-cone vs raw TTC threshold: what closing-velocity /
   bearing condition fires the regulator, computed from the 64-beam LIDAR state only?
2. **What exactly is regulated, and how minimally.** A speed-command cap inside the frozen
   controller's stable envelope + a decel-cap (bounded per-step command change) — what is
   the one swept coefficient (e.g. the gate's TTC threshold, or the regulation strength)?
3. **Is this a train-time aux head or an inference-time output filter?** Either is §5/§12.8
   legal if it leaves the core MLP and frozen loco untouched; kkanbu must specify which,
   and confirm it is single-axis vs the champion recipe.
4. **The fall-rate guard.** d10-B2 traded collisions for falls; how does the proposal
   prevent that (decel-cap magnitude / envelope respect), and how is it falsified?
5. **The per-density two-sided falsifier.** δ0.16 ≥ ~+4pp AND no δ0.12 give-back AND no
   δ0.01–0.08 regression AND fall-rate not worse — the exact bar that separates a genuine
   tail fix from a window-slide.
