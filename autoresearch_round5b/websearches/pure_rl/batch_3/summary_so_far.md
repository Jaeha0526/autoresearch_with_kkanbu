# summary_so_far — Stream `pure_rl`, Batch 3

## Current state relevant to this stream

**Anchor (benchmark).** `state/anchors/pure_rl.json`: pure_rl-B0, `composite_weighted = 83.0` (single-seed, CI degenerate). Per-density success: d0.01 100, d0.02 100, d0.04 96, d0.08 87, d0.12 69, d0.16 73. Real headroom is the OOD tail (d>=0.08); the binding cell is **d0.16**. Any claim inside the anchor band is seed-noise; the win criterion is lifting up-weighted d>=0.08 (esp. d0.16) without >2pp in-distribution loss. Core MLP `(512,256,128)` immutable; symmetric critic; train d=0.04; eval immutable (NO inference-time filters); reward knobs + auxiliary perception heads around the core are FREE (sec 5, sec 12.8).

**B1->B2 arc (dominant failure mechanism).** Source: `experiment_cards/pure_rl/batch_2/B2.json` parts 5-7.
- **B1** (training-only LIDAR obs-noise sigma=0.05): FALSIFIED 81.91 — density-blind, relocates one commit threshold; 0% timeout, accelerates into visible obstacles.
- **B2** (velocity-dependent proximity-braking reward, scale -2.0): FALSIFIED-but-INFORMATIVE, **83.26 at-anchor** — the clean NEGATIVE CONTROL. d0.12 +11pp (80%), but **d0.16 FELL -8pp (65%)**, collision-dominated 28.7%. Braking DID induce density-adaptive slowing (fwd-cmd in successes: +0.014@d04 -> -0.340@d16), but the **decisive mechanism** (B2 part 6, Turn 3 `braking_onset_horizon_probe.py`): the proximity term reuses the d_safe-gated `_cost_boundary`, giving a **FIXED, density-invariant REACTIVE HORIZON ~1.1m** (collision-cohort brake-onset clearance flat 1.19/1.17/1.16/1.07m across delta), leaving ~0.5m of stopping room before the ~0.6m contact radius. At d0.16 the dense field outruns the horizon: brake fires at impact in only ~53% of collisions (collision vx_final flips -0.557 braking@d0.12 -> +0.022 not-braking@d0.16); d0.16 successes brake far earlier (onset 1.76-2.74m, OUTSIDE the gate). **The binding constraint at d0.16 is the effective PERCEPTION/REACTION HORIZON, not the braking primitive.** A stronger in-range brake is structurally too late (REJECT).

**Round convergent thesis (cross-stream corroboration).** reactive in-range braking (pure_rl-B2, ~1.1m, too late at d0.16) < privileged_rl-B1 earlier privileged-critic caution (lifted d0.16->75%) < d08-B2 global-attention PERCEPTION anticipation (R=0.821). The densest cell needs EARLIER ANTICIPATION, not stronger reactive braking.

## Batch-3 direction (from B2 part 7) — two candidate levers; brainstormer picks

- **(a) Anticipatory / time-to-collision braking** — brake EARLIER via a TTC criterion (`TTC = clearance/max(v_fwd,eps) < t_horizon`) and/or predicted-future-occupancy over a LONGER/WIDER LIDAR arc, so onset clearance SCALES with speed and extends beyond the fixed ~1.1m gate. Minimal, hypothesis-isolating (holds RL recipe + braking primitive fixed, varies ONLY the horizon).
- **(b) Fold in d08-B2's CONFIRMED global-attention LIDAR perception head into PPO** — `LIDARAttentionFeatureExtractor`: 64 beams -> per-beam token (range + learned positional embedding) -> 4-head self-attention -> per-beam sigmoid attention weight -> attention-weighted aggregation -> fused with goal + action history -> immutable core MLP (`fusion_hidden_sizes=(512,256,128)`). Angular-resolution-preserving, density-equivariant. Confirmed in BC (R=0.821). Tests whether the perception-anticipation win TRANSFERS to RL (strong cross-paradigm test, higher ceiling, more moving parts).
- **REJECT (c):** a stronger or earlier-but-still-distance-gated in-range brake (B2 proved structurally too late; risks over-caution timeout).

## What prior websearch already covered (batch_2 — avoid re-treading)

`websearches/pure_rl/batch_2/report.md`: established the velocity-DEPENDENT collision penalty as the mechanism that induces braking (1702.02302), TTC-force reward shaping exists (Tfresh, AAMAS 2023), risk-sensitive CVaR-PPO is injectable but caution is implicit/not density-responsive, keep entropy CONSTANT (decay underperforms OOD), and obs-feature/encoder routes carry the "powerful-encoder pitfall." Curriculum/domain-randomization (forbidden sec 5) and inference-time CBF filters (eval immutable) are closed routes. Batch_2 found TTC reward shaping exists but did NOT pin (i) how to make braking onset SCALE with speed/horizon vs the fixed distance gate, nor (ii) the transfer-of-perception-head question.

## Known open questions for batch-3

1. **Horizon-extension mechanics (lever a):** Does a TTC-/predicted-occupancy-gated brake whose onset SCALES with speed actually convert the late-trigger d0.16 collisions a fixed distance gate cannot? What lookahead time (s) / arc width is reported for dense clutter? Risk of over-caution (rising timeout) when the horizon is too long.
2. **Perception-head transfer (lever b):** Does a learned attention/global-LIDAR perception head transfer from BC into PPO and improve OOD density generalization? Are auxiliary perception/occupancy-prediction heads (auxiliary tasks) a documented route to anticipation/representation gains in RL nav?
3. **Head-to-head:** Does perception-anticipation beat reactive caution at high obstacle density (which lever has the higher ceiling at the densest cell)?
