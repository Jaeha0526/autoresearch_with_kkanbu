# Summary so far — Stream `pure_rl`, Batch 2

## Current state relevant to this stream

**Anchor / bar.** pure_rl number-to-beat = human-seeded B0 anchor `state/anchors/pure_rl.json`:
`composite_weighted = 83.0` (non-provisional; weighted §2 6-density composite, divisor 9.0). Anchor
per-density success: 0.01:100 | 0.02:100 | 0.04:96 | 0.08:87 | 0.12:69 | 0.16:73. 6.0 of the 9.0 weight
sits at δ≥0.08 → all real headroom is OOD density-generalization; a within-seed-noise result is not a win.

**Batch-1 outcome (FALSIFIED).** B1 tested whether OOD collapse is recoverable perceptual brittleness
via fixed-level (σ=0.05 normalized) training-only LIDAR Gaussian obs-noise. 3-seed mean composite
**81.91 ± 0.97**, CI [80.78, 82.72] — BELOW 83.0. Per-density vs anchor: δ=0.12 +7.7 pp, δ=0.16 −9.7 pp,
δ=0.08 flat, δ≤0.04 held. A sign-stable TRADE, not a coverage gain.

**Dominant mechanism (B1 parts 6-7).** σ=0.05 normalized = ~0.500 m per-beam LIDAR range jitter ≈ the
inter-density mean-range step (δ0.12→0.16 ≈ 0.543 m). The noise trained the policy to discount exactly
the range signal that separates adjacent OOD density bands → a single density-blind, clearance-blind
"commit" law: constant ~0.88 m success margin, forward speed INCREASES into visible obstacles (never
brakes), 0% timeout at every density. Band-limited augmentation REFUTED. Fixed scalar obs-noise only
relocates one commit threshold; it cannot recover OOD collapse.

## Constraints binding batch-2 (§5, §12.1)

- Training distribution FIXED: δ=0.04, room, obstacle-gen params, reward WEIGHTS, goal distribution must
  not VARY across training steps within a run. No curriculum. A *fixed* (constant-across-steps) reward
  reshaping and optimization-side schedules (LR, warmup, batch, entropy coef) ARE permitted.
  `velocity_smoothness=-1` is a named tunable knob.
- Core MLP (512,256,128) immutable; LIDAR-only 64-beam ring; symmetric critic; frozen loco; V5 env.
  Auxiliary-module obs dims free; eval pipeline immutable (no inference-time action filters).

## Known open questions for batch-2

1. What recipe modification yields DENSITY-ADAPTIVE behavior (speed/clearance scaling with local clutter)
   from training at a SINGLE density, without curriculum? (The trait d06/d10/privileged_rl showed.)
2. Does reward shaping with a clearance / time-to-collision / velocity-dependent collision term break the
   single-commit-law failure (induce braking under clutter)?
3. Can a risk-sensitive / distributional objective (CVaR) produce transferable state-dependent caution
   inside PPO (objective-level CVaR-PPO), at acceptable stability cost?
4. Is a thin derived local-clutter feature (no encoder change, no curriculum) viable, or does it inherit
   the powerful-encoder pitfall?
