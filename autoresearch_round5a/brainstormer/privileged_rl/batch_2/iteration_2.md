# Iteration 2 — Stream `privileged_rl`, Batch 2

## Prompt to kkanbu (verbatim)
> Your previous answer was cut off mid-sentence at the end of the "Expected outcome" paragraph, and before you stated the explicit expected_falsification clause. Please complete the proposal by returning, in full:
>
> 1. The rest of the "Expected outcome" sentence/paragraph you were writing (it ended at "...composite stays flat-within-no...").
>
> 2. The explicit `expected_falsification` clause as ONE sentence in the form: 'Hypothesis H about stream privileged_rl is FALSIFIED if <metric M does not move by Delta>' — and per the trade-off finding it must guard BOTH bands (a genuine d0.16 lift AND no d0.01-0.08 over-braking regression). State the concrete numeric thresholds you want on each band.
>
> Do not change any of the design you already gave (category, motivation, config, coefficient pilot range); only complete these two pieces.

(session_id 84087d89-4bc1-45ed-9563-df274ba330ec reused; learn=False)

## kkanbu response (verbatim)
> Completing where it cut off — "...composite stays flat-within-noise": the headline composite should move at most marginally, because by construction the cone-gated inverse-TTC term fires only on genuine into-the-cone closing-velocity conflicts and gives zero intervention everywhere the margin holds. So I expect the lift to concentrate entirely in the d0.16 band — the collision-dominated tail where the policy carries positive vx into point-blank contact — with a targeted rise of roughly +4 to +6pp, while d0.12 holds (no window-slide giveback) and the low-density bands d0.01-0.08 stay put because the gate simply doesn't fire in open field. The composite stays flat-within-noise except for the weighted contribution of that d0.16 gain, and crucially the fall-rate at d0.16 must NOT climb, since d10-B2 taught me that a blunt penalty hides its giveback in braking tip-over falls rather than collisions — that is exactly the failure mode the decel-budget cap and explicit fall guard exist to catch.
>
> expected_falsification: Hypothesis H — that a cone-gated, decel-capped inverse-TTC reward term induces a genuine reactive-braking-commitment fix on privileged_rl — is FALSIFIED if d0.16 success does not rise by >=~+4pp over the champion card WITHOUT giving back d0.12 (d0.12 must not fall by more than ~2pp), OR if it rises only by converting collisions into falls (d0.16 fall-rate must not increase by more than ~+1pp), OR if it buys that lift through global over-braking (any of the low-density bands d0.01-0.08 regressing by more than ~-2pp falsifies the genuine-fix verdict).

(graph confidence 0.615; llm_confidence 0.7; flagged false)

## Status
- Slot covered: yes (full proposal now complete — category, motivation, config, expected outcome, two-sided expected_falsification)
- Skipped this turn (with reason): no
- Reopen candidates resolved: n/a (none)
- Extra context kkanbu requested: none
- Immutables self-check (run by brainstormer on the completed config): all 8 §5 immutables clear (see report.md). No VIOLATION → no neutral immutables iteration needed.
