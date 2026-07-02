# Summary so far — Stream `d08` (totally-new / paradigm-discovery), Batch 2

## Current state relevant to this stream

d08 is **anchorless** (`card.anchor_reference = null`, program.md §12.6). Its bar is
the card's `expected_falsification` clause, not a paradigm anchor. Sibling anchors are
calibration only (NOT the bar): privileged_rl 85.83, pure_rl 83.00, pil_control 78.72,
pil_trajectory 63.39, offline_rl 62.98 (`state/anchors/*.json` `composite_weighted`;
weighted §2 composite, denom 9.0). Competitive ceiling ≈83–86.

**Batch-1 outcome — H_d08 FALSIFIED** (`experiment_cards/d08/batch_1/B1.json`). A
PointNet/set-encoder LIDAR head (per-beam 2D point → shared φ MLP → symmetric max+mean
pool → 128-d global descriptor → immutable core MLP), proposed as a *structurally
density-invariant* perception bias, scored composite 66.89 (single seed) vs the flat-MLP
pil_control anchor 78.72 (−11.8 pp). High-density retention R =
mean(succ@{0.08,0.12,0.16})/succ@0.04 was 0.611 vs flat-MLP 0.779 — a −16.8 pp deficit
where the hypothesis needed ≥ +5 pp. In-distribution (δ≤0.04) it matched the baseline;
the entire deficit is OOD (δ≥0.08).

**Dominant failure mechanism** (card parts 6–7; `tools/density_behavior_clearance_analysis.py`,
`tools/pointnet_head_density_sensitivity_probe.py`): failure is collision-dominated and
monotone in density (collision 2%→54% as δ 0.01→0.16; ~0 timeouts; 0 falls — the policy
keeps moving and hits obstacles, it does not freeze). Probes proved the set-head output is
invariant to obstacle COUNT and its forward-speed control is nearly LIDAR-blind: max+mean
pooling collapses the 64-beam angular profile into a free-space-dominated descriptor (61.6%
of channels won by free beams), gradient flows only from the few argmax beams, and vx is
bit-invariant to 0→32 added surrounding obstacles. So the policy can neither thread gaps
(needs fine per-beam angular resolution the pool discards) nor add caution as clutter rises
(slow / widen margin) — both forbidden by structural density-invariance.

**The positive lesson (card §7 "gap opened"):** OOD-density navigation wants
density-EQUIVARIANCE — a representation that *changes informatively* with clutter while
preserving per-beam angular structure — NOT density-invariance.

## Relevant prior websearch (batch 1)

From `websearches/d08/batch_1/report.md`: batch-1 recommended exactly the PointNet/PointNet++
density-adaptive route that was then falsified. It also flagged, **untested**, three
fallbacks now worth revisiting given the mechanism: generative obstacle/occupancy completion
aux head; latent-predictive self-supervision (JEPA/next-scan prediction); a world-model
(Dreamer) route — caveated that DreamerNav's generalization comes from CURRICULUM (§5 forbids).
§12.8 names **attention** as the empirically strongest LIDAR head (learned, not structural, bias).

## Known open questions for batch 2

- Which LIDAR encoder preserves angular resolution AND is density-sensitive (the equivariance
  target)? Attention-over-beams, circular/1D CNN on the ring, transformer backbone?
- Can a generative/predictive auxiliary task (occupancy / future-scan / collision-risk
  prediction) force the representation to encode clutter, fixing count-blindness — the
  untested batch-1 fallback?
- Field support for risk-/uncertainty-aware adaptive speed under clutter that maps onto an aux
  module around the immutable core MLP (targets the collision-dominated, no-caution failure)?
