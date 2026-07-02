# Brainstormer Report — Stream `pil_trajectory`, Batch 5

**Stream**: pil_trajectory
**Batch**: 5
**Total iterations**: 2
**Slot filled**: yes
**Reopen candidates resolved**: n/a (none for this stream)

## Slot
- **Category**: supervision-target relabel (clearance-derived), with a decoupled velocity-stage diagnostic ceiling. (kkanbu, iteration_1)

- **Motivation** (kkanbu, verbatim, iteration_1): "B4 was decisive in exactly the way I like — it didn't just fail, it told me *why*: the defect is the label, not the loss weighting. Expert-lateral δ is only 19% recoverable from the head's own input and agrees with the open side at chance (50.8%), while a ring-clearance target is 88% recoverable from the identical input. That's a learnability gap I can't explain away within my framework, so it's the trigger to act. But I refuse to conflate learnability with competence — an 88%-learnable target being fit cleanly is not the same as the closed loop acquiring the missing brake/reroute. And RPP/DWPP raise a sharper worry I have to take seriously: the brake may structurally live in the velocity stage, so a lateral-only nudge could be geometrically incapable of expressing it regardless of how good the label is. The whole point of this slot is to *decouple* those two failure modes rather than file them together."

- **Concrete config** (kkanbu, verbatim, iteration_1):
  - **(a) TARGET — Naive-Valley-Path on the canonical 64-beam ring**: "Per horizon step, take the 64-beam LIDAR, identify candidate gaps (contiguous beams above a clearance threshold), select the widest gap = the valley, and take the max-min-clearance heading as the valley direction. Project that heading against the frozen core-MLP committed near-field waypoint to get the signed lateral margin, then define δ_target as the bounded lateral offset (clipped to the existing δmax) that moves the waypoint toward the valley centerline — i.e. the offset that maximizes the minimum clearance margin along that segment. It's a deterministic geometric function of existing LIDAR + horizon-10 waypoints; scale and objective untouched."
  - **(b) ARMS**: "{A0 = expert-label control = exact B3 nudge recipe; A1 = clearance-relabel target (identical head, gate, δmax, only the supervision target swapped); A2 (diagnostic, non-shipped) = inference-time clearance-regulated velocity/lookahead reroute in the pure-pursuit stage on the frozen relabeled student, in the class of B2}." A1 is the shippable deliverable (evaluated on the immutable eval path); A2 is the diagnostic-ceiling upper bound only.
  - **(c) FROZEN**: "core MLP (512,256,128), the sensed-conflict gate, δmax, lookahead_index, trajectory_scale=5.0, and the B0/B3 recipe otherwise. The ONLY thing that varies between A0 and A1 is the target definition — that's my clean control."
  - **(d) DECOUPLER**: "reuse tools/supervision_target_diagnostics.py, read frac_sensed_but_committed at d0.12 and d0.16, pre-registered as the discriminator. If A1 fits the target but frac_sensed_but_committed stays pinned at 1.0, that's the structural-ceiling signature; if A2 (velocity-stage) is the only arm that unpins it, the ceiling lives in the velocity stage exactly as RPP/DWPP predict."

- **Expected outcome** (kkanbu, verbatim, iteration_2): "the metric I care about is out-of-distribution composite on the dense tier — d0.12 and d0.16 ... Against this stream's own anchor of 63.39, I expect A1 (relabel) to move the dense-tier composite meaningfully upward — my working target is to close a good fraction of the gap toward the B3 nudge baseline of 78.48, call it a several-point nudge over own-stream anchor, concentrated in d0.16 where the sensed-but-not-committed failures bite hardest. A0 (control) is the no-relabel single-density baseline and should stay flat at anchor — it exists precisely to strip the 'it just saw enough variety' explanation ... A2 (diagnostic reroute) is the inference-time velocity-aware upper bound ... if A1 gets close to A2 on the dense tier I know the relabel is doing the mechanistic work; a large A2–A1 gap tells me the competence isn't in the policy yet. What matters to me isn't just that the number moves — it's that I can explain the movement in terms of frac_sensed_but_committed, otherwise it isn't a real result."

- **Expected falsification** (kkanbu, verbatim, iteration_2): "Hypothesis H — that the clearance-relabel target induces the sensed-then-committed invariant on stream pil_trajectory — is FALSIFIED if frac_sensed_but_committed on the dense tier (d0.12/d0.16) does not move by at least Δ above A0 in the A1 arm (and symmetrically, is falsified as a genuine training-side effect if it moves in A1 without A2 confirming an accessible ceiling), pre-registered two-sided."

- **Immutables self-check**: pass — all 8 §5 immutables respected on the shippable A1 arm (positive evidence in iteration_2). 1 LIDAR-only: target derived from the 64-beam ring, input unchanged, no camera/depth. 2 Locomotion frozen: head-only training. 3 Env fundamentals fixed: δ=0.04 / 30×30 / obstacle-gen unchanged. 4 Eval pipeline fixed: A1 scored on the immutable six-density sweep; A2 reroute held OUT of the deliverable composite as a diagnostic. 5 Training-data scale fixed: relabel is a deterministic geometric function of the existing v5_clean_trajectory demos — no new collection, no 10×. 6 Core MLP (512,256,128) immutable: only the auxiliary nudge head's TARGET changes. 7 Env=V5. 8 No curriculum: single fixed δ=0.04, no density schedule; A2 is inference-time only. kkanbu confirmed the three slot-framing constraints verbatim: (i) DERIVED target from canonical data — legal under immutable #5; (ii) changes the TARGET only, keeps BC/MSE — no new loss term; (iii) A2 velocity-aware reroute is a DIAGNOSTIC-CEILING upper bound, strictly separated from the shippable A1 deliverable.

- **Anchor reference**: null — confirmed by kkanbu (iteration_2: "null — confirmed, per paradigm stream policy"). Matches ADR 0009 policy for a paradigm stream (`pil_trajectory` evaluated against its own baseline; de-facto bar = the B3 nudge 3-seed 78.48, own-stream anchor 63.39).

- **Source iteration**: [iteration_1.md](iteration_1.md) (category + motivation + concrete config), [iteration_2.md](iteration_2.md) (expected outcome + expected_falsification + anchor confirmation + framing-constraint confirmations + immutables self-check).

## Reopen candidates (this stream, prior batches)
| Candidate | Verdict (retry / drop) | Eased conditions if retry | Source iteration |
|---|---|---|---|
| (none) | — | — | — |

## Skipped slot (if applicable)
Not applicable — the slot was filled.

## Summary table
| Slot | Category | Proposal one-liner | Status (filled/skipped) |
|---|---|---|---|
| 1 | supervision-target relabel (clearance-derived) + velocity-stage diagnostic ceiling | Swap the B3 nudge-head's arbitrary expert-lateral target for a Naive-Valley-Path clearance-optimal relabel (derived map-free from the 64-beam ring, 88%-learnable), keeping BC/MSE + frozen core/gate/δmax; arms {A0 expert-label control, A1 clearance-relabel (shippable), A2 inference-time velocity-aware reroute (diagnostic-ceiling only)}; decouple label-vs-structural-ceiling via frac_sensed_but_committed @ d0.12/d0.16. | filled |
