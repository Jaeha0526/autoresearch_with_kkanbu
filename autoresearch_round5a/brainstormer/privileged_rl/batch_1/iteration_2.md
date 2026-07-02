# Iteration 2 — Stream `privileged_rl`, Batch 1 (falsification-clause completion)

The turn-1 `expected_falsification` was truncated mid-sentence by max_tokens, so two
neutral follow-up turns on the SAME kkanbu session (session_id 91e4d65f-...) were used to
recover a complete clause. Turn-2a drifted into a different experiment's framing (it
referenced "stream d07" and an "invariance/aux head" — not this critic-only enrichment
proposal — and gave a +5 composite bar inconsistent with turn-1's +1.5). A neutral
re-anchoring follow-up (turn-2b) pinned the clause back to the turn-1 proposal with
turn-1-consistent thresholds. No leading content was injected.

## Prompt to kkanbu (turn-2a, verbatim)
> Your previous answer was cut off mid-sentence at the expected_falsification clause. Please give me ONLY the complete expected_falsification sentence for this experiment, in the exact form: "Hypothesis H about stream privileged_rl is FALSIFIED if metric M does not move by Δ." Be specific about the metric (δ=0.16 success and/or weighted composite vs 85.83) and the threshold Δ.

## kkanbu response (turn-2a, verbatim) — DRIFTED, NOT USED
> Hypothesis that on-policy correction plus a density-invariant aux head induces a genuinely density-invariant LIDAR circuit (not mere query coverage) about stream d07 is FALSIFIED if, with query-density coverage held fixed, toggling the invariance head ON does not lift δ=0.16 success by at least Δ≥+0.10 absolute over the head-OFF coverage-matched control (i.e., it fails to recover the privileged_rl OOD cliff from ~64% toward the ~80%+ regime), AND the six-density weighted composite does not move by at least Δ≥+5 points toward the privileged_rl anchor of 85.83 — because if coverage alone, without invariance, already buys the OOD tail, then the head is decorative and the invariance claim is false.

(Brainstormer note: this clause references a DIFFERENT experiment — "d07", "invariance/aux
head", "on-policy correction" — none of which are in the turn-1 critic-only proposal. The
+5 composite bar also contradicts turn-1's stated +1.5. Discarded; re-anchored below.)

## Prompt to kkanbu (turn-2b, verbatim — neutral re-anchor)
> To clarify: I need the expected_falsification sentence for THE experiment you proposed in turn 1 — the one where the SINGLE mutation is appending nearest-k (k=3) signed clearance distances to privileged_state (critic-only enrichment; actor stays LIDAR-only; no reward change, no invariance/aux head, no DAgger). Please restate the falsification clause specifically for that critic-enrichment experiment, in the form "Hypothesis H about stream privileged_rl is FALSIFIED if metric M does not move by Δ", with thresholds consistent with your turn-1 expected outcome (you said δ=0.16: 64→≥72, i.e. +8 pts; composite +~1.5 vs 85.83). State the metric(s) and the Δ you'd hold yourself to.

## kkanbu response (turn-2b, verbatim — USED)
> Hypothesis — that enriching the privileged critic with nearest-k (k=3) signed clearance distances sharpens its value estimates at the hardest densities and thereby tightens the LIDAR-only actor's policy gradient where the cliff bites — about stream privileged_rl is FALSIFIED if the δ=0.16 OOD success rate does not rise from the ~64% baseline to ≥72% (i.e. a +8-point move at the worst density), AND the composite_weighted does not improve by at least +1.5 over the 85.83 anchor. I'd hold the worst-density success as the primary metric and the composite as the secondary guard — and I want both, because a composite bump with no movement at δ=0.16 would mean I bought in-distribution polish, not the density-invariance I actually care about. Below those thresholds the single-mutation hypothesis is dead and I revise rather than rationalize. One honest caveat I'd attach: with a single seed I won't let a noisy +8 fool me — the falsification holds against the 1+2 staging, so the move has to survive the confirmation seeds, not just the first run.

## Status
- Slot covered: yes (falsification clause now complete and consistent with turn-1 proposal)
- Skipped this turn (with reason): no
- Reopen candidates resolved: n/a (none existed)
- Extra context kkanbu requested: none
