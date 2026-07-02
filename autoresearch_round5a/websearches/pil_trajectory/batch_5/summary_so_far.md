# Summary So Far — Stream `pil_trajectory`, Batch 5

## Current state relevant to this stream

**Stream anchor** (`state/anchors/pil_trajectory.json`): pil_trajectory-B0
`composite_weighted = 63.39` (single-seed 2024, no CI — provisional; any claim
within seed noise of this is not meaningful). Per-density success: d0.01 98,
d0.02 94, d0.04 77, d0.08 62, d0.12 48, d0.16 45.

**Current stream best**: the B3 nudge-head recipe, reproduced as the `gamma_0`
control in B4 = `78.11 ± 1.14` (3-seed weighted composite; +14.72pp over anchor,
NOT cratered). This lift is the B3 gated-corrective-δ nudge machinery, not any
B4 lever.

**Dominant failure mechanism** (from `experiment_cards/pil_trajectory/batch_4/B4.json`
parts 6 & 7, verbatim reads): B4's Focal-R loss-reweighting was **strictly
monotone-DOWN** in γ (composite 78.11→73.43; d0.16 60.3→54.3, 3-seed) — the
best arm was the no-reweight control. Mechanism probes (pure forward-pass, no
retrain) proved the defect is the supervision **LABEL**, not the input or the
loss: (a) the expert corrective `delta_target` is zero-dominated (42% near-zero
even inside the gate-open conflict subset) and its emitted correction HALVES as
γ rises; (b) the expert offset is only ~19% recoverable from the head input
(kNN R²=0.189); (c) the SMOKING GUN — a ring-clearance-optimal target is **88%
recoverable from the IDENTICAL input** (kNN R²=0.875), yet the expert's lateral
correction points toward the open side only **50.8% of the time (chance)**. So
the input is NOT blind; the expert-lateral label is arbitrary w.r.t. clearance.
This explains the `frac_sensed_but_committed = 1.0` invariant (head senses the
obstacle at every γ but commits anyway). **Loss-reweighting is a DEAD lever.**

## kkanbu's committed d5 direction (B4 part 7)

Relabel the head to the **min-clearance-margin waypoint target** (the
88%-learnable ring-clearance-optimal offset) and stage an **inference-time
geometric reroute as a diagnostic closed-loop CEILING**. This decouples two
failure modes: if the correct-target relabel + reroute recovers dense-tier
collisions and `frac_sensed_but_committed` drops, the LABEL was the whole
defect and lateral nudging suffices. If it stays pinned near 1.0 even with the
learnable target in the loop, the **frozen forward-committed core/pure-pursuit
is the structural ceiling** and the lever must move UP-PLAN (unfreeze/brake the
core, not correct it sideways).

## Relevant prior websearch (batch_4)

`websearches/pil_trajectory/batch_4/report.md`: found the Deep Imbalanced
Regression toolkit (LDS/FDS/Focal-R, arXiv 2102.09554) — now PROVEN dead here
(target defect, not loss). Also HG-DAgger gated corrective supervision
(arXiv 1810.02890) and multi-step waypoint prediction / neighbor-grouping
(arXiv 2505.00237, the myopia fallback). None addressed **target/label
correction** vs loss reweighting — that is the batch-5 gap.

## Known open questions (batch-5 topic)

- Is **clearance/safety-aware waypoint RELABELING** a recognized fix for BC
  targets that are arbitrary w.r.t. local geometry? (vs loss reweighting)
- How is a **min-clearance / reachability-optimal trajectory target** derived
  from a LIDAR ring (the head has no privileged obstacle map)?
- **Inference-time trajectory reroute / pure-pursuit-with-obstacle-avoidance**
  as a diagnostic ceiling — precedent and how it is composed with a learned
  waypoint head.
- Legality (§5): `v5_clean_trajectory.hdf5` is itself DERIVED from the
  canonical `v5_clean.hdf5` via the horizon-10 convert script, so a further
  DERIVED relabel from the same inputs plausibly does not "change the dataset"
  (scale unchanged); but the inference-time reroute touches the frozen
  eval/pure-pursuit path and must be surfaced as a DIAGNOSTIC, not a shippable
  policy. This nuance must be put to kkanbu.
