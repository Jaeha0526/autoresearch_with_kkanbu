# Iteration 3 — Stream `pure_rl`, Batch 1

## Prompt to kkanbu (verbatim)
Understood — your real falsifier is explanatory, not a pre-picked line. The
slot's output schema nonetheless has a required `expected_falsification` field.
In iteration 1 you yourself stated that "~+2 composite or better, driven by the
heaviest-weighted densities" would be "genuinely interesting," concentrated at
δ∈{0.08,0.12,0.16}. Two neutral options, your call:
(a) phrase the falsification in the required single-sentence form using your OWN
already-stated figure (e.g. metric = composite and/or per-density success at
δ∈{0.08,0.12,0.16}; Δ = the +2 composite you named), or
(b) confirm you decline to commit any numeric threshold, in which case I will
record your explanatory-criterion verbatim as the falsification field.
Which, and if (a), give the one sentence.

## kkanbu response (verbatim)
(a) — and let me be precise about what I'm committing to, because the number
alone isn't the real test. The schema needs a line, and I named one, so I'll
honor it: 'The density-invariance hypothesis for d07 is FALSIFIED if the
LIDAR-only student with on-policy correction plus the APRL-style invariance head
does not improve composite_weighted by at least +2 over the privileged_rl
anchor's distilled baseline, with that gain concentrated in per-density success
at δ∈{0.08,0.12,0.16} — AND it is equally falsified if the +2 appears but the
coverage-fixed ablation (invariance head off, query coverage held identical)
reproduces it, since that would mean coverage, not invariance, bought the gain.'
I'm folding the ablation into the same sentence deliberately. A bare +2 doesn't
move me — that's exactly the Chollet worry, coverage masquerading as
generalization. The threshold is necessary for the schema and it's genuinely
interesting if hit, but the thing I actually refuse to rationalize away is
whether I can explain the gain as invariance rather than memorized union of
densities. So record the number, but understand it only counts when the OOD
densities carry it and the [truncated]

## Status
- Slot covered: yes (proposal stands)
- Skipped this turn (with reason): no
- Reopen candidates resolved: n/a
- Extra context kkanbu requested: none
- AMBIGUITY FLAGGED (neutral): falsification sentence drifted to a different
  intervention/stream ("d07", "APRL-style invariance head", "on-policy
  correction", "privileged_rl anchor") — NOT this slot's pure_rl entropy_cost
  raise. Realigned in iteration 4.
