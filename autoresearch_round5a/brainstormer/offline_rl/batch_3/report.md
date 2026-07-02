# Brainstormer Report — Stream `offline_rl`, Batch 3

**Stream**: offline_rl
**Batch**: 3
**Total iterations**: 2
**Slot filled**: yes
**Reopen candidates resolved**: n/a (none in this stream)

## Slot
- **Category**: critic-side commitment-sharpness sweep (AWR-β, matched-step, step-confound-clean).
- **Motivation** (kkanbu, verbatim): "B2's real lesson is that its headline gain was non-causally co-traveling with +117k steps — the step-clean c1→c10 contrast was only ~+1pp tail, below the ~+5pp bar. So before I believe anything about commitment, I have to kill the checkpoint-timing confound at the protocol level... β is the right single axis here because B2 already moved commitment magnitude via reward-scale; β probes selectivity-of-commitment instead, holding c10 fixed (lowest arm-wide bearing-error, which is where the cleanest behavior lived). And I'm honest that the field prior says this slides rather than decouples — but that's exactly the kind of informatively-wrong result I want. If β turns out to be a blunt global gain that just walks the same open-rescue/clutter-ruin balance, that's a clean, publishable negative that tells me a scalar can't reach geometry-conditioned conservatism."
- **Concrete config** (kkanbu, verbatim): "IQL, fixed expectile 0.7, fixed reward-scale c10, (512,256,128) core (B1 port), v5_clean.hdf5 at δ=0.04 — reuse, no regeneration. Single swept axis: AWR inverse-temperature β (IQL temperature) ∈ {1.0, 3.0 (default), 6.0, 10.0} — sharper commitment as β rises. Everything else frozen at the B1/B2 recipe. Critically: MATCHED-STEP eval — pin the COMMON 200k checkpoint present in every arm's logs, NOT the auto-pin-best-step Q-stat filter, so the silent step-confound that poisoned B2's protocol cannot recur. This is what differs from B2: B2 varied magnitude under a step-confounded best-step pin; B3 varies selectivity under a step-clean common pin."
  - Builder note (non-§5, flagged by brainstormer): kkanbu's stated intent is "sharper commitment as β rises"; the builder must verify the direction of the codebase's `temperature` parameter (IQL AWR weight ∝ exp(advantage/temperature) would make HIGHER temperature = SOFTER, opposite to the grid's labeling) and order/relabel the grid so the swept axis actually monotonically increases commitment sharpness. This is an implementation-direction detail, not a design change.
- **Expected outcome** (kkanbu, verbatim): "weighted composite and the d0.12/d0.16 tail are what should move. My honest expectation, given the slide-not-decouple prior and IDQL's unimodal AWR argument, is that some β will lift d0.16 a few points by sharpening open-corridor commitment, but it will pay for it in cluttered-scene collisions and/or falls as it slides along the same balance — net composite landing near or just below the anchor CI-upper 65.94, with the step-confound removed. If β genuinely decoupled, I'd want d0.16 up ≥+5pp over the 35.00 baseline with collision and fall ceilings held. I'd be mildly surprised if it cleanly clears 65.94 step-clean; I'd be unsurprised by an informative flat."
- **Expected falsification** (kkanbu, verbatim): "Hypothesis H about stream `offline_rl` is FALSIFIED if the δ=0.16 success rate does not rise by Δ ≥ +5pp over the 35.00 anchor baseline (i.e. fails to reach ≥40.0% at δ=0.16) WITHOUT the two-sided giveback guard holding — namely the cluttered-scene δ=0.16 collision rate must NOT climb past a 30% ceiling AND the δ=0.16 fall rate must NOT exceed the prior-batch B2 c100 level of 4.7%; any breach of either guard leg counts as falsified even if the headline δ=0.16 number moves, because that means the rescue was bought by trading collisions or by tipping the rescue into falls rather than by a genuine density-invariant lift. Under the slide-not-decouple prior, the SLID outcome is a near-density window-shift — δ=0.16 fails the +5pp bar OR clears it only by giving back at an adjacent band (δ=0.12) with collisions/falls staying inside guard, signalling the competence window merely translated up one step; the DECOUPLED outcome is δ=0.16 ≥ +5pp with collision ≤30% AND fall ≤4.7% AND no adjacent-band giveback, which is the only signature that distinguishes a real circuit-level decoupling from another slide."
  - kkanbu self-flag (verbatim, recorded per discipline): the EXACT numeric thresholds (Δ=+5pp, collision ≤30%, fall ≤4.7%) are extrapolated from analogous pure_rl/d10 two-sided-falsifier patterns + the supplied B2 c100 fall figure (a passive observation node at conf=0.30), not from a directly-retained answer (graph conf 0.59, llm 0.42, flagged TRUE). The methodological commitments (two-sided falsifier, fall-rate guard, single-axis attribution) are graph-grounded; only the numeric calibration is extrapolated.
- **Immutables self-check**: pass — all 8 §5 immutables respected (positive evidence per item in [iteration_2.md](iteration_2.md)). Two points worth flagging for downstream agents, both compliant: (4) "matched-step" is a checkpoint-SELECTION rule (which step to evaluate), NOT a change to the fixed six-density/weighting eval pipeline; (8) β is a fixed per-run loss-temperature scalar, not a training-distribution schedule, so it is not curriculum.
- **Anchor reference**: null (paradigm stream — per ADR 0009; offline_rl-B0 anchor at composite 62.98 / CI [60.44, 65.94] is the comparison bar, not an anchor_reference field value).
- **Source iteration**: [iteration_1.md](iteration_1.md) (proposal body) + [iteration_2.md](iteration_2.md) (completed falsification clause + immutables self-check).

## Reopen candidates (this stream, prior batches)
| Candidate | Verdict (retry / drop) | Eased conditions if retry | Source iteration |
|---|---|---|---|
| (none — B1 and B2 both `reopen_candidate: false`) | n/a | n/a | n/a |

## Skipped slot (if applicable)
Not applicable — the slot was filled.

## Summary table
| Slot | Category | Proposal one-liner | Status (filled/skipped) |
|---|---|---|---|
| 1 | critic-side commitment-sharpness sweep (AWR-β) | IQL AWR-temperature β ∈ {1,3,6,10} at fixed c10 + expectile 0.7 on the B1 (512,256,128) core, evaluated at a step-clean common 200k checkpoint; two-sided falsifier (d0.16 ≥+5pp with collision ≤30% AND fall ≤4.7%) to separate a genuine geometry-decouple from a slide along the same rescue/ruin balance | filled |
