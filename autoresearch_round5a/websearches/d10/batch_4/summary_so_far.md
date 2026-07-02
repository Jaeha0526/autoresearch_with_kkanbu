# summary_so_far — Stream `d10`, Batch 4

Stream `d10` is a **tuning-within-constraint** stream (program.md §5/§12.7): no new losses, no
new paradigms, no new architectures. It re-targets the cross-stream **champion** each batch
(ADR 0012). Source files: `experiment_cards/d10/batch_3/B3.json`, `state/anchors/pure_rl.json`,
`websearches/d10/batch_3/report.md`.

## Current state relevant to this stream

**Re-target bar (champion).** The CURRENT promoted champion is **d07-B1 armA = 87.28 ± 0.56**
(privileged-teacher -> LIDAR-student DAgger distillation). A prospective +6pp candidate,
**d07-B3 `tau_1p5` = 93.28** (single-seed), is in 3-seed confirm but **NOT yet promoted**, so B4
re-targets the CURRENT champion **87.28** per the orchestrator directive. Any d10 claim inside
the champion's +/-0.56 CI is not a meaningful improvement.

**d10's own lineage (pure_rl PPO reward-shaping) is stuck at the unshaped baseline.** The
stream's natural anchor is the pure_rl baseline composite **83.00** (`state/anchors/pure_rl.json`,
weighted composite per ADR 0003; per-density means, cross-density weighted [1,1,1,1.5,2,2.5]/9).
Three successive reward-shaping batches all land there:
- B1 (entropy bump) -> ~83
- B2 (hard-gated closing-speed penalty) -> 3-seed **84.30 +/- 0.42**
- B3 (smooth inverse-TTC, k in {0.25,0.5,1.0}) -> 3-seed **83.26 +/- 0.92**, **FALSIFIED**

**Dominant failure mechanism (B3 parts 6/7).** The binding ceiling is the **delta0.16 collision tail**
(3-seed collision 23%, success 68.7%). B3's decisive finding: the **reward-shaping lever is
EXHAUSTED** on this lineage. Every penalty geometry (magnitude / gate / smoothness) produces ONE
invariant failure mode -- a **coverage-window slide**: the term rescues ~21 delta0.16 collisions but
manufactures over-conservative reversing/loitering that ruins winnable delta0.08-0.12 layouts
(closing-brake on 14/28 ruined eps vs 2/28 unshaped; braking at 1.72 m clearance vs 1.13 m). The
strong arm (k=1.0) also destabilizes PPO (variance x1.62, reproducible across 3 seeds); the stable
weak arms (k=0.25/0.5) bought nothing -> the lever is exhausted, not mistuned.

**B3 part-7 PIVOT (the load-bearing open question for B4).** The delta0.16 "charge-through-at-positive-vx"
failure may NOT be **reward-expressible at all**: the frozen loco controller cannot absorb a true
emergency brake -- rescued collisions reappear as **FALLS** (fall@delta0.16 8.3% > B2's 5.7%), and peak
decel is pinned at ~9 m/s^2 regardless of reward. So the question has migrated from "how do I shape
the reward" to "is density-invariant competence even inducible through this paradigm's degrees of
freedom". B3 names the next move: **migrate OFF reward-shaping** toward the **cross-paradigm
direction** (d07-style teacher / privileged-information distillation, density-invariant encoding),
run as a clean **density-coverage-fixed control** so a genuinely invariant circuit is
distinguishable from a memorized union of densities.

## Relevant prior websearch findings (batch_3 report.md)

- Inverse-TTC / TTC-as-risk reward shaping is published (Tfresh AAMAS 2023; exponential proximity
  penalty Nature 2025) but NONE transfers a usable coefficient -- must be piloted. **This whole line
  is now closed by B3's falsification.**
- **No published quadruped decel constant** exists; the absorbable-decel budget must be measured
  empirically. Bounding command jerk/smoothness (Lipschitz-Constrained Policy) or hard control-limits
  is the field method -- but that is a NEW mechanism, RULED OUT by d10's tuning-by-negation constraint.
- **STRATEGIC TENSION carried from batch_3:** the champion is a DAgger DISTILLATION policy; a PPO
  reward-shaping lever has no meaning inside a BC/DAgger loss. d10-B3 resolved this by grinding the
  PPO lever on its own lineage -- and that lever has now been exhausted.

## Known open questions for batch_4

1. **Why does reward shaping fail to induce high-density avoidance when the low-level controller is
   frozen?** Is this a general reward-expressibility limit of hierarchical RL where the frozen
   low-level policy bounds achievable high-level behavior?
2. **Can teacher-student / privileged-information distillation** be the alternative lever -- and is it
   a *tuning* move (re-targeting a hyperparameter of the existing distillation champion) rather than a
   new mechanism, so it stays inside d10's section 5/12.7 constraint?
3. **Density / clutter-invariant state encodings** for navigation: do they exist as a tunable knob
   rather than an architecture change?
4. **Emergency-braking / decel-budget**: can a frozen loco controller absorb a hard stop at all, or is
   the delta0.16 tail structurally un-closeable on this actuation set (confirming the pivot)?
