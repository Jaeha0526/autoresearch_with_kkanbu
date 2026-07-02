# Iteration 2 — Stream `d09`, Batch 4

## Prompt to kkanbu
(learn=False; same session fa41c359; max_tokens=1300)

> Your previous answer was cut off mid-sentence at "MECHANISTIC PROBE: I deliberately synthesize coverage of an INTERIOR clearance band (say >3m up to some boundary) and LEAVE A GAP — then probe whether the...". Please COMPLETE the proposal, finishing exactly these remaining fields (do not restate category/motivation/concrete-config except the cut-off probe sentence):
> 1. MECHANISTIC PROBE (finish the sentence + make it concrete): the coverage-vs-memorization probe. Which UNSYNTHESIZED density band / clearance gap you leave uncovered, and what observation distinguishes "performance tracks the synthesized support boundary" (union-memorization) from "invariance holds across the unsynthesized band" (genuine induced recovery circuit). Tie it to a measurable in the six-density eval sweep or a held-out clearance-band eval.
> 2. expected outcome: which metric moves (OOD-tail composite / delta=0.16 success), by how much vs the d09 OFF baseline (~77.6 / ~69% @ delta=0.16), and the mechanism reason.
> 3. expected_falsification: ONE sentence "Hypothesis H about stream d09 is FALSIFIED if metric M does not move by Δ" — MUST encode the synthesized-support-boundary-vs-unsynthesized-band falsifier.
> 4. anchor_reference: confirm null.
> Keep it tight and concrete.

## kkanbu response (verbatim; JSON-decoded)
> MECHANISTIC PROBE (finishing the sentence): ...then probe whether the policy's competence transfers ACROSS the unsynthesized gap or DIES at the synthesized support boundary. Concretely: I synthesize recovery coverage only for the interior clearance band (>3m down to, say, 1.5m), and I deliberately leave the tight-clutter band BELOW 1.5m clearance UNSYNTHESIZED entirely. The discriminating observation is in the eval sweep: delta=0.16 is the band whose typical inter-obstacle clearance falls BELOW my synthesized 1.5m floor, while delta=0.08-0.12 sit inside the synthesized support. If performance lifts at delta=0.08/0.12 (inside the synthesized clearance support) but delta=0.16 stays flat at ~69% — that's union-memorization: the policy learned the clearances it was shown and nothing past the boundary. If instead delta=0.16 lifts WITHOUT my having synthesized any sub-1.5m coverage, the recovery behavior is invariant across the unsynthesized band — that's a genuine induced recovery circuit, not coverage of the gap. I make this sharp by measuring per-encounter recovery success conditioned on measured minimum-clearance bins, so I can read off exactly where competence stops and confirm it does NOT stop at the synthesized boundary.
>
> EXPECTED OUTCOME: I expect the OOD-tail composite to move from ~77.6 toward ~82-84 and delta=0.16 success from ~69% to ~76-80%, driven NOT by the inside-support bands but specifically by the sub-1.5m-clearance encounters at delta=0.16 — because if the mechanism is real, the recovery circuit generalizes below the clearance floor I ever trained it on. The mechanism reason: a compact invariant recovery competence, once induced, should transfer across densities almost for free; coverage of the gap was never the lever.
>
> EXPECTED_FALSIFICATION: Hypothesis H about stream d09 is FALSIFIED if delta=0.16 success does not rise by >=+5pp over the ~69% OFF baseline AND the per-clearance-bin lift terminates AT the synthesized 1.5m support boundary (i.e., gains concentrate in the synthesized >1.5m bins while sub-1.5m encounters stay flat) — performance tracking the synthesized support rather than holding across the unsynthesized sub-1.5m band counts as falsification, since that is union-memorization, not an induced invariant circuit.
>
> anchor_reference: null — confirmed.

## Status
- Slot covered: yes (proposal complete: category + motivation + concrete config from iter1; probe + expected outcome + falsification + anchor_reference here)
- Skipped this turn (with reason): no
- Reopen candidates resolved: n/a (none exist)
- Extra context kkanbu requested: none
- Immutables self-check (all 8 §5): PASS — see report.md (no violation; no neutral clarifying iteration needed)
