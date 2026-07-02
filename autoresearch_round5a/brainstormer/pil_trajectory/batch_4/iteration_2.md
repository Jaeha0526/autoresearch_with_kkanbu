# Iteration 2 — Stream `pil_trajectory`, Batch 4

kkanbu session: fb73f4ad-a96a-4283-a4b1-af375f9d4bb6 (REUSED; learn=False; profile=scientist)
Note: turn 2 is a NEUTRAL continuation of the token-truncated turn-1 answer (asking only for the remaining fields), NOT a correction or a leading hint.

## Prompt to kkanbu
Your turn-1 answer was cut off mid-sentence at "expected" (the expected_falsification field). Please continue and complete ONLY the remaining fields — do not restate category/motivation/concrete config/expected outcome, which you already gave. Provide:

- expected_falsification: the TWO-SIDED clause in the form 'Hypothesis H about stream pil_trajectory is FALSIFIED if ...', reusing B3's gate-reconstruction harness (collision_split.py): FALSIFIED unless the gated-conflict clearance delta rises measurably above ~0 AND dense-tier (esp. d0.16) success lifts further than B3's +4.09-over-baseline, WITHOUT regressing the δ≈0 mass / low-density bands / the existing d0.12 gain. Write it numerically where you can.
- anchor_reference: confirm null (paradigm stream).
- Focal-R vs LDS reaffirmation: restate the exact Focal-R form for regression you committed to and why error-driven self-targeting is preferred over LDS static inverse-density here, for attribution.

## kkanbu response (verbatim; turn 2)
**expected_falsification**: Hypothesis H about stream `pil_trajectory` is FALSIFIED — reusing B3's collision_split.py gate-reconstruction harness — UNLESS, in the 3-seed mean, BOTH legs hold simultaneously: (1) the gated-conflict clearance delta rises measurably above ~0 (i.e. the closing-velocity-into-cone events that B3 left flat now show a clearance improvement whose CI excludes 0, not a wash), AND (2) dense-tier success — especially d0.16 — lifts by MORE than B3's +4.09-over-baseline (so a genuine further gain, not a re-derivation of B3's window). It is ALSO falsified — the giveback leg — if that dense-tier lift is bought back by ANY of: a regression in the δ≈0 mass, a regression in the low-density bands (d0.01–0.08), OR erasure of the existing d0.12 gain (each guarded at no worse than ~−1pp, CI-respecting). Critically, since this whole round taught me the giveback hides in FALLS not collisions, the harness must split d0.16 failures by mode: a clearance 'win' that converts conflicts into braking tip-over falls counts as FALSIFIED, not a partial pass.

**anchor_reference**: confirmed null — `pil_trajectory` is a paradigm stream, evaluated against its own baseline, no cross-stream champion re-target here.

**Focal-R vs LDS reaffirmation**: I commit to the Focal-R regression form — the per-sample regression loss reweighted by a focal-style factor on the model's OWN error, L = |sigma(beta·|e|) - gamma|^something... concretely the Focal-R loss = (1/n) Σ |2σ(β·e_i) − 1|^γ · ℓ(e_i), where e_i is the per-sample prediction error, ℓ the base regression loss (L1), and (β, γ) the focusing scalars — error-driven, so the loss self-targets the hard, high-error trajectory regions. I prefer this over LDS's static inverse-density reweighting for one reason that is decisive for ATTRIBUTION: LDS reweights by a label-density estimate fixed before training, which bakes in a prior about WHERE the hard cases live and confounds the result — if it works, I can't tell whether I fixed the conflict mechanism or just happened to up-weight the right density band by construction. Focal-R lets the model's own residual say which samples are hard, so a dense-tier lift is cleanly attributable to the closing-conflict cases actually being learned rather than to a hand-set inverse-density prior. That's the same control logic I use everywhere — strip the 'it just saw/weighted enough of the right thing' explanation so any surviving gain has to be a genuinely learned competence.

(graph confidence 0.615; llm_confidence 0.7 [self-assessed in-payload 0.42]; flagged=false; turn-2 uncertainty_reasoning was itself token-truncated: "The graph has rich entries on my falsification philosophy (two-sided guards, attribution via deliberate controls, give...")

## Status
- Slot covered: yes (all fields now complete across turns 1+2)
- Skipped this turn (with reason): no
- Reopen candidates resolved: n/a (none exist in this stream)
- Extra context kkanbu requested: none
- Immutables self-check (§4.5, run by brainstormer on the completed config): all 8 §5 immutables PASS with positive evidence (see report.md). No §5 conflict to surface back to kkanbu.
