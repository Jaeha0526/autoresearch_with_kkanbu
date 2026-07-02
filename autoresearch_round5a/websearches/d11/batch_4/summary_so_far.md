# summary_so_far — Stream `d11`, Batch 4

## Current state relevant to this stream

d11 is a **§12.7 tuning-within-constraint** stream ("no new losses, no new
paradigms, no architectural changes; network core immutable; any other
hyperparameter is fair"). Later batches **re-target the current cross-stream
champion**, read from `index.md`: **d07-B1 armA = 87.28 ± 0.56, CI [86.89, 88.00]**
(WEIGHTED composite, ADR 0003; weights 1/1/1/1.5/2/2.5, divisor 9.0). d07-B3
tau_1.5=93.28 is seed-1-only and NOT promoted — champion still holds. Any claim
inside [86.89, 88.00] is seed/eval noise, not a beat.

**d11-B3 result (just completed, `experiment_cards/d11/batch_3/B3.json`)**:
A clearance-gated (inverse-TTC) relabel of the teacher's commanded v_x BC target,
single swept decel-cap fraction κ. Winner κ_0.85 = **87.09 ± 0.50** — a STATISTICAL
TIE with the champion (CIs overlap), **FALSIFIED** (no δ=0.16 tail lift; δ=0.16
success 73.0 vs 74.3 champion). The relabel was provably active (frac_softened≈0.52
on the buffer) and cleanly fit, yet produced **NO closed-loop reactive braking**.

**Dominant failure mechanism (B3 part 6)**: the δ=0.16 collision tail is a
**REACTIVE BRAKING-COMMITMENT problem at minimum clearance** — comparable-quality
checkpoints **charge into clutter at POSITIVE closing velocity** (collision-dominated,
near-zero timeouts), NOT a far-goal capture failure. The open-loop label relabel
can't fix it for two compounding reasons (part 6): (1) the gate centre INV_TTC_CRIT=5/s
sits at the buffer's ~99.8 percentile, so its real footprint is ~0.3% of states at a
vanishing ~0.016 m/s perturbation; (2) the **deployed circuit doesn't condition forward
speed on live clearance** — an open-loop relabel of a near-identity training label
cannot install that conditioning.

**B3 part 7 (kkanbu's own B4 thesis)**: take the strongest deployed policy ENTIRELY
FIXED (no retraining/gradients/checkpoint change) and wrap an **INFERENCE-ONLY,
density-invariant, clearance-conditioned speed cap** around it: read closest-beam
clearance `c` + closing-speed direction from LIDAR, clamp commanded forward velocity to
`v_cap(c)` (monotone in clearance), fired ONLY when the approach vector points into the
obstacle cone, hard-bounded to the loco controller's measured **absorbable decel budget**
(so the rescue can't tip a collision into a fall). Computed from per-step geometry →
identical form at every density → **INVARIANT-BY-CONSTRUCTION** (fixes δ=0.16 without
ever training on δ=0.16, which immutable #8 forbids). Sweep the single clearance-scaling
scalar; confirm: δ=0.16 ≥ +4pp AND δ=0.12 not given back AND δ=0.01–0.08 unregressed AND
δ=0.16 fall-rate flat.

## Relevant prior websearch reports (this stream)

- **batch_1** (`websearches/d11/batch_1/report.md`): pure_rl PPO entropy-coeff tuning
  (legal optimizer knob, not a new loss). Off-topic for B4.
- **batch_2** (`websearches/d11/batch_2/report.md`): DAgger β-mixing on the d07 champion;
  surfaced [REASAN arXiv 2512.09537] "Learning Reactive Safe Navigation for Legged Robots",
  [REBot arXiv 2508.06229] reflexive evasion, [Perceptive Pedipulation arXiv 2409.07195]
  local obstacle avoidance — the closest field-context to a reactive-safety wrapper. Noted
  "density-invariance vs coverage" has NO direct paper hit (novel territory).
- **batch_3** (`websearches/d11/batch_3/report.md`): NO searches issued — kkanbu judged the
  open question internal (mechanism-discrimination on saved rollouts). Carried the two-sided
  falsifier and decel-cap guardrail (blunt PPO closing-speed penalty d10-B2 converted
  collisions→falls; loco can't absorb abrupt braking).

## Known open questions (B4 topic)

1. Is there prior art on **inference-time / test-time safety filters** — control-barrier-function
   (CBF) or time-to-collision speed governors — wrapped around a *frozen* learned nav policy
   (clearance/TTC-conditioned velocity clamps that don't touch the policy weights)?
2. **Density/clutter-invariant** reactive collision avoidance via purely geometric speed limits?
3. **Decel-budget / absorbable-braking limits for legged robots** — so the cap respects the
   frozen loco controller and never induces a fall?
4. **LEGALITY (flag for brainstormer, do NOT resolve here)**: is a post-hoc inference-only
   geometric speed-cap MODULE a legal §5/§12.7 "tuning-by-negation" (it is NOT a hyperparameter
   of the existing recipe), or is it a new module / re-architecting (cf. d10-B4, where a
   websearch-suggested new loss was rejected as illegal)? Search both the technique AND how the
   field frames such wrappers (tuning vs new component / runtime shield vs learned module).
