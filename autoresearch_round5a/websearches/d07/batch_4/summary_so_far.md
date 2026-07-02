# Summary So Far — Stream `d07`, Batch 4

Stream `d07` is the cross-paradigm hybrid line and currently holds the **cross-stream championship**.
This document is written BEFORE any kkanbu call, to seed the batch-4 search loop.

## Current state relevant to this stream

**No `state/anchors/d07.json` exists** (d07 is a hybrid stream; per program.md §12 line 244 its
threshold is `max(referenced anchor means)` over its non-provisional references, not a fixed anchor).
The relevant benchmark is therefore the stream's own realized leaderboard, drawn from the cards under
`experiment_cards/d07/`.

- **d07-B1 armA** (privileged_rl-B0 teacher → raw-LIDAR DAgger student into the immutable (512,256,128)
  core; build 59f96ec) was the prior cross-stream champion at **87.28 ± 0.56** (3-seed, weighted
  composite per ADR 0003). Source: `experiment_cards/d07/batch_3/B3.json` part 5.
- **d07-B3 is the NEW cross-stream champion**: an inference-time collision-cone velocity-command
  regulator wrapped around the FROZEN d07-B1 armA student (zero retraining), sweeping ONLY the
  cone-selectivity scalar τ (inverse-TTC gate). 3-seed result (`B3.json` part 5):
  τ_1.5 = **92.43 ± 0.69**, CI [91.89, 93.28] — a CLEAN displacement (no CI overlap; ~+3pp of clear
  air below its CI-lower vs both co-leaders d11-B2 87.96 and d07-B1 armA 87.28).
  Any claim within [91.89, 93.28] is within seed noise and not a meaningful improvement over the champion.
- **τ response curve** (composite means, `B3.json` part 5): 87.54(off) → 69.61(0.5, CATASTROPHIC) →
  88.30(1.0) → **92.43(1.5, PEAK)** → 90.28(2.5). Clean single interior maximum at τ=1.5.
- **Per-density (τ_1.5, 3-seed mean succ)**: δ0.01 99.67 / δ0.02 99.33 / δ0.04 98.33 / δ0.08 94.67 /
  δ0.12 91.67 / δ0.16 83.67. Benefit concentrates on the dense tail: τ_1.5 − τ_off = +0.67/+1.00/
  +3.00/+4.00/+5.00/**+9.33** — silent in open field, big at δ0.16 by construction.

## Dominant mechanism (from B3 parts 6–7, verified per-episode)

The champion is a **genuine reactive-operating-point margin mechanism**, NOT a global-slowdown window-slide
(paired per-episode quintile analysis: intervention is silent above ~0.83 m clearance, concentrates on the
knife-edge tail; 39 collision→success flips traced to entry-geometry change, +0.06–0.12 m clearance,
−0.2–0.5 m/s entry speed). τ is the **firing duty cycle** of a shared collision-cone brake + a
**±0.15 m/s/step decel-cap (DELTA_MAX)**. The interior peak is bracketed by TWO different failure modes:
τ too HIGH under-covers the dense tail (medium-imminence threats slip into collisions); τ too LOW over-fires
the always-on rate limiter and throttles the frozen policy's own reactive dodges (couldn't-dodge collisions
explode). Two card sub-hypotheses were corrected: τ=0.5 fails by over-firing (not mis-steer); the τ_1.5-vs-2.5
give-back is induced-collision (not over-braking timeout).

## Flagged open question (B3 part 7, mechanism-analyzer)

The τ=1.5 peak was found on a **1D sweep of what is genuinely a 2D knob** — DELTA_MAX (the ±0.15 m/s/step
decel-cap) and the A_DEC=2.0/D_MARGIN=0.5 pilot constants were FROZEN, never swept. The τ=0.5 catastrophe
IS a decel-cap artifact, so the interior peak is "almost certainly conditional on that specific DELTA_MAX."
The analyzer's proposed resolver: a **(τ × DELTA_MAX) grid on the frozen policy** to see whether the peak is a
mechanism invariant riding a clean ridge or an artifact of an unswept pilot constant, and whether a gentler
decel-cap lets τ push higher for more dense-tail coverage without the induced-collision penalty.
**This is a natural candidate but kkanbu decides the batch-4 focus — it is NOT presupposed here.**

## Relevant prior websearch reports

- `websearches/d07/batch_3/report.md` established the field shape for the OUTPUT-side regulator kkanbu
  committed to in B3: proactive **collision-cone / closing-velocity-gated** activation (NOT distance-based
  last-moment), regulate a **speed command** the frozen loco controller can execute (NOT a braking force →
  the d10-B2 collision→fall anti-pattern), pair with a decel-cap + fall-rate guard. Key primitives cited:
  collision-cone vs distance-based CBF (arXiv 2404.05952), differentiable TTC (NH-TTC 1907.05945), TTC =
  range÷closing-speed (Xiao AURO-2022), bounded-input braking physics (Ames 2303.03247), regulated-speed
  hierarchical legged nav (Sci. Robotics 2506.02835), minimally-invasive QP filter (2605.15782).
  It also flagged: no off-the-shelf protocol fuses a TTC/collision-cone filter with a distilled LIDAR
  student on a FROZEN low-level controller — the literature gives the *shape*, not a drop-in.
- `websearches/d07/batch_2/report.md`: earlier compositional-generalization / holdout framing (angular-motif
  holdout, coverage-vs-invariance) — less relevant to a batch-4 that would extend the B3 regulator, but the
  coverage-vs-invariance discipline (Chollet) remains the decisive falsifier lens kkanbu applies.

## Known open questions (batch-4 candidate territory)

1. Is the τ=1.5 peak a mechanism invariant or a DELTA_MAX artifact? (the flagged 2D (τ × DELTA_MAX) grid)
2. Can a smoother / steering-preserving regulation form reduce the intrinsic **induced-collision** give-back
   (trajectory perturbation routing the robot into new obstacles) that caps the achievable gain?
3. Does the same inference-time cone filter TRANSFER to the OTHER frozen paradigm champions (pure_rl, pil
   streams), or is it specific to this DAgger student's reactive operating point?
4. Co-tuning the decel-cap (DELTA_MAX) against the firing rate (τ): is there a clean ridge, and does a
   gentler cap trade induced-collisions for tail coverage?
