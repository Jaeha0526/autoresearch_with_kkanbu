# Iteration 2 — Stream `d09`, Batch 1

## Prompt to kkanbu
Your previous answer was cut off mid-sentence (at "...That is exactly the control I build de..."). Please CONTINUE and finish the proposal. I have your category, motivation, concrete config, and the capacity-matched ablation already. Now give me ONLY the three remaining fields, completed cleanly:

- expected outcome: which metric should move (the six-density weighted composite, emphasizing OOD densities 0.08–0.16), by how much, and why. (d09 is anchorless — no paradigm anchor; the bar is your falsification clause, so just describe the predicted direction/magnitude of movement.)
- expected_falsification: one sentence in the exact form "Hypothesis H about stream d09 is FALSIFIED if metric M does not move by Δ" — the capacity-matched sharp falsifier (predictive head ON vs OFF, all else including param count fixed, OOD dense-density composite MUST move).
- anchor_reference: confirm null.

## kkanbu response (verbatim)
**expected outcome:** The six-density weighted composite should rise, and the movement must be concentrated in the OOD tail (densities 0.08–0.16) rather than smeared across the in-distribution densities — that asymmetry is the whole point. With the predictive head ON, I expect the OOD-weighted portion of the composite to recover meaningfully off the privileged-cliff shape: think on the order of a several-point composite gain driven almost entirely by the dense-density slots, not a uniform lift. I'm deliberately not pinning a paradigm-anchor delta here because d09 is anchorless; what I care about is direction and locus. If the gain shows up uniformly across all six densities, that's not invariance — that's just a generally better policy, and it doesn't answer my question. The signal I'm hunting is that toggling the head moves the OOD densities specifically, because that's the only result that distinguishes a genuinely density-invariant circuit from one that got lucky on coverage.

**expected_falsification:** Hypothesis H about stream d09 is FALSIFIED if metric M (the OOD dense-density composite over 0.08–0.16, predictive head ON vs OFF with param count and everything else held fixed) does not move by Δ (a clear positive shift beyond run-to-run noise across the seed staging).

**anchor_reference:** null — confirmed. d09 is anchorless; the bar is the falsification clause itself, not any paradigm mean.

(kkanbu uncertainty_reasoning, turn 2: "The graph strongly supports the methodological spine here — OOD-density generalization as the real test, capacity-matched controls to strip away 'it just saw enough' explanations, and a falsifier framed as 'can I explain this within my framework' rather than an arbitrary threshold. But the specific d09 setup (predictive head, the prior cutoff text) lives in a low-confidence (0.30) observation node, so the exact framing of the prior answer and the precise magnitude language is partly extrapolated...")

## Status
- Slot covered: yes
- Skipped this turn (with reason): no
- Reopen candidates resolved: n/a (none in this stream)
- Extra context kkanbu requested: none
- Immutables self-check: all 8 §5 immutables clear (positive evidence recorded in report.md). No violation flagged; no additional neutral iteration needed.
