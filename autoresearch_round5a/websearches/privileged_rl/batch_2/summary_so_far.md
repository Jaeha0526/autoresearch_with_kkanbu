# Summary so far — Stream `privileged_rl`, Batch 2

## Current state relevant to this stream

The stream's own batch-0 anchor (`state/anchors/privileged_rl.json`, single-seed
`source_card=privileged_rl-B0`) sets the benchmark at **composite_weighted = 85.83**
(WEIGHTED composite per program.md §2; per-density central tendency = mean, ADR 0003;
the cross-density aggregate is the weighted sum / divisor 9.0, never a plain mean).
The anchor is single-seed (`provisional: false`), so its CI half-width is 0 — comparisons
fall back to the falsification clause where appropriate. Per-density anchor success:
δ0.01=99, δ0.02=100, δ0.04=99, δ0.08=91, δ0.12=89, **δ0.16=64** (weight 2.5). The δ0.16
cell is the only one with real headroom; δ≤0.12 are near-ceiling.

**Batch-1 result to build on** (`experiment_cards/privileged_rl/batch_1/B1.json`, COMPLETE):
the single mutation appended nearest-k=3 signed clearance to the privileged CRITIC
(asymmetric AC, actor stays LIDAR-only 75D, MLP+loco frozen). Result: **composite 86.65
± 2.00 (3-seed) — FLAT-WITHIN-NOISE vs anchor 85.83** (CI spans the anchor), BUT a
**robust, seed-consistent +8.7pp at δ0.16** (64→72.67, tight CI [72,73], all three seeds
72-73%). DECISIVELY: the clearance signal is **r=1.000 recoverable from the deployed
64-beam LIDAR** (Turn-3 raycast reconstruction, ~0 aliasing, 0% miss at sub-meter gaps for
k=1) — so the critic acted as a TRAINING-TIME TEACHER, not a hidden-info channel. The
gain is REACHABLE and DEPLOYABLE.

**Dominant failure mechanism** (card parts 6-7): the δ0.16 tail decomposes into TWO
ADDITIVE components. (a) a value-estimation / **clearance-awareness teaching** component
(the LIDAR-only actor PERCEIVES the binding clearance but under-EXPLOITED it in B0; the
enriched critic taught it to maneuver wider/earlier and slow into impacts — this is what
B1 captured); (b) a **residual forward-speed / charge-through** component — failure CATEGORY
is UNCHANGED across all seeds/densities (committed-but-curving, collision-dominated,
straight_in≈0.037, timeout≈0, fall 0). Critic enrichment widened margins but did NOT remove
the charge-through mode. The +8.7pp tail is partially CANCELLED at composite by 1-4pp
mid-band regressions (δ0.04/0.08/0.12) carrying the SAME global lateral-commitment signature
(elevated pre-impact yaw_std at every density) — a mild **speed-vs-maneuvering Pareto cost**.

## Relevant prior websearch (batch_1, `websearches/privileged_rl/batch_1/report.md`)

- Enriching the privileged critic with informative signals gives unbiased gradients but
  helps ONLY for features that pass an informativeness test (Informed-AAC, arXiv:2509.26000;
  +35.5% zero-shot OOD on DMControl-GB).
- Clearance-aware / collision-penalty shaping (CBF/duality narrow-space work, arXiv:2212.14199)
  targets the tight-gap regime specifically.
- Distillation is the kkanbu-flagged FALLBACK (heavier paradigm switch, risks eroding strong
  mid-densities). Action-history k is a cheap knob with diminishing returns.

## Known open questions (B1 part-7, headline for B2)

1. Do (a) clearance-awareness teaching and (b) forward-speed commitment ADD as orthogonal
   levers, or TRADE OFF through a shared speed-vs-maneuvering Pareto — the very cost that
   cancelled the +8.7pp tail down to +0.82 at composite?
2. Can component (a) be captured by a DEPLOYABLE LIDAR-only student WITHOUT a privileged
   critic (auxiliary clearance-prediction head on the 64 beams, or distilling this critic),
   recovering the full +8.7pp at lower cost? (Turn-3: the info is in the sensor; open
   question = cheapest teacher.)
3. Can the mild mid-band maneuvering cost be made DENSITY-CONDITIONAL (maneuver wider only
   when clutter warrants) to convert the seed-robust tail win into a composite-level win?
4. k=2,3 clearance recoverability under occlusion (Turn-3 measured k=1 only).

## Round thesis context

Current champion is d07-B1 armA at 87.28. The clearance-teaching gain (+8.7pp tail) is the
most promising lever found this round; B2 aims to push it (clearance-aware distillation, or
the (a)+(b) additive combination, or a density-conditional maneuvering schedule).
