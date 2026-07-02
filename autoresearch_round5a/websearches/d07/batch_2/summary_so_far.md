# Summary So Far — Stream `d07`, Batch 2

## Current state relevant to this stream

d07 is the **hybrid** stream (combination/improvement). Batch 1 is COMPLETE (3-seed).
Anchor reference for d07 is the **privileged_rl** B0 anchor (`state/anchors/privileged_rl.json`),
`composite_weighted = 85.83` (single-seed B0, non-provisional; CI degenerate). Per the
d06/d07 max-of-referenced-anchors rule the d07 threshold is 85.83. Any claim within seed
noise of the anchor (and per the ±0.3 pp determinism floor) is not a meaningful improvement.

**Batch-1 result (`experiment_cards/d07/batch_1/B1.json` parts 5-7):** A/B over an
APRL-style invariance head on a privileged-teacher→LIDAR-student DAgger distillation
(all DAgger queries fixed at δ=0.04 per immutable #8; one shared buffer, 8 rounds).
- **NEGATIVE:** the APRL invariance head HURTS. Δ = armB−armA = −11.54 (95% CI
  [−13.50, −9.33]); gap is MONOTONE in density, largest at OOD tail (−21.0 pp @ δ0.16).
- **POSITIVE / headline:** armA **DAgger-only (raw LIDAR, no aux head) = 87.28 ± 0.56**
  (CI [86.89, 88.00]), **CI-cleanly ABOVE the privileged_rl anchor 85.83** (+1.45 pp),
  and recovers the δ0.16 cliff to **74.3% vs anchor 64.0% (+10.3 pp)**. DAgger-only is
  the **current cross-stream champion**.

**Dominant mechanism (B1 parts 6-7):** the head's failure is an **angular-fidelity
bottleneck** — distance-sorted KNN slots + bounded summary discard fine bearing geometry
the raw 64-beam LIDAR resolves; saturation/rank-swap refuted; hit obstacle in armB's
slot-1 ~80%, so info is PRESENT but unusable after encoding. armA's competence looks
**genuinely density-invariant**: both arms enter near-contact (<0.3m) at ~8% of reactive
steps at δ0.16 and armA survives; armA's steering |vyaw| map is nearly density-stable
(Δ=0.025 vs armB 0.068). Caveat: the forward-speed (vx) channel is NOT density-invariant
in the strict single-obstacle sense for either arm, so part of armA's competence could be
coverage of δ=0.04 angular motifs.

## Relevant prior websearch (batch 1)

`websearches/d07/batch_1/report.md`: established the teacher→student + on-policy
correction template (DAgger / RND-DAgger / DART), the asymmetric-AC MSE decomposition
(privileged critic kills the *critic's* aliasing term but leaves the LIDAR *actor* free to
memorize density), and the **coverage ≠ invariance "Chollet worry"** that the slot was
designed to test. The APRL aux-head lever it surfaced was the one B1 falsified.

## Known open questions (B2)

kkanbu's NAMED direction from B1 part 7: make **DAgger-only the PRIMARY recipe** and push
it. The flagged open question: **is armA's competence ALREADY density-invariant, or a
memorized union of δ=0.04 angular motifs?** Two candidate B2 territories:
- **(a) push DAgger-only further** — more DAgger rounds / better teacher-query strategy /
  on-policy schedule (still all queries at δ=0.04, no curriculum) to widen the δ0.16 lead.
- **(b) angular-motif holdout probe** — train armA-style DAgger on δ=0.04 with angular
  geometry systematically ablated/held-out, test whether δ0.16 competence survives on
  unseen motifs (invariant circuit → survives; memorized union → collapses).
What we don't yet know: best on-policy DAgger query/aggregation schedule to widen an
already-winning margin; how to construct a fair angular-motif holdout in this V5 forest.
