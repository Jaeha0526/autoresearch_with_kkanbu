# Iteration 4 — Stream `pure_rl`, Batch 1

## Prompt to kkanbu (verbatim)
One mismatch to fix: that falsification sentence references "d07", an "APRL-style
invariance head", and "on-policy correction" — but THIS slot's proposal is your
single-axis entropy_cost raise (rl_config.entropy_cost 0.000172 → 0.001,
everything else held at B0) for stream `pure_rl`, beating the 83.0 pure_rl
anchor. Please restate the expected_falsification sentence for THAT intervention
and THAT stream (pure_rl, the entropy_cost raise), keeping your +2-composite
figure and the OOD-concentration condition at δ∈{0.08,0.12,0.16}. One sentence.

## kkanbu response (verbatim)
Hypothesis H about stream pure_rl — that raising rl_config.entropy_cost from
0.000172 → 0.001 (everything else held at B0) induces a more density-invariant
circuit by broadening exploration at the fixed training density — is FALSIFIED if
the OOD-concentrated composite over δ∈{0.08,0.12,0.16} does not improve by at
least +2 points versus the 83.0 pure_rl anchor.

(kkanbu uncertainty note, verbatim: "The graph strongly supports my falsification
style — a single question of whether the effect is real, OOD-weighted evaluation
as the true test, and coverage-vs-invariance thinking — but the specific
entropy_cost intervention and exact numeric framing here come from the
experiment-design context, not from deep preference entries, so I'm composing the
sentence to fit the slot's actual single-axis proposal rather than reciting an
established position.")

## Status
- Slot covered: yes — proposal complete with aligned falsification clause
- Skipped this turn (with reason): no
- Reopen candidates resolved: n/a
- Extra context kkanbu requested: none
- Immutables self-check: all 8 §5 immutables cleared (see report.md)
