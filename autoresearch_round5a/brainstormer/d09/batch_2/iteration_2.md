# Iteration 2 — Stream `d09`, Batch 2

## Prompt to kkanbu
(verbatim; session b0459b02-cf8e-4e32-b571-cfd1c11a14b6, learn=False, profile scientist, max_tokens=400 — neutral clarifying follow-up to recover the truncated falsification clause; no new framing or hints added)

> Your previous answer's expected_falsification sentence was cut off at the token limit. It ended at: "...is FALSIFIED if delta=0.16 OOD-tail success does not improve over the d09-B1 OFF arm's 69% by >=5 points with the gain".
>
> Please restate the COMPLETE expected_falsification clause as one self-contained sentence (the format is: "Hypothesis H about stream d09 is FALSIFIED if metric M does not move by Delta ..."), including the OOD-tail-locus / coverage-vs-commitment control condition you described. Nothing else needs to change about the proposal.

## kkanbu response
(verbatim; turn 2, confidence 0.783)

> Hypothesis H about stream d09 is FALSIFIED if δ=0.16 OOD-tail success does not improve over the d09-B1 OFF arm's 69% by ≥5 points with the gain surviving the coverage-vs-commitment control — that is, the gain must persist under matched query-density coverage (the ON and OFF arms see the identical fixed-δ=0.04 on-policy query budget) so that the improvement is attributable to the invariance/commitment mechanism toggled ON rather than to the OOD-tail densities having been incidentally covered; if the ON arm beats 69% by ≥5 points but a coverage-matched OFF arm closes that same gap, the density-invariance claim is equally falsified because the movement traces to coverage, not to a genuinely density-invariant circuit.

## Status
- Slot covered: yes (proposal fully specified across iterations 1+2; falsification clause now complete and self-contained)
- Skipped this turn (with reason): no
- Reopen candidates resolved: n/a (none)
- Extra context kkanbu requested: none
- Immutables self-check: PASS — all 8 §5 immutables clear (see report). The coverage-matched control is structurally satisfied: the commitment module is a zero-gradient test-time layer on the EXACT frozen d09-B1 OFF checkpoint, so OFF is the coverage-matched control by construction (identical training coverage; hysteresis is the only toggle).
