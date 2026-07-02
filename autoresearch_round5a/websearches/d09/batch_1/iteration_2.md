# Iteration 2 — Stream `d09`, Batch 1

> Same reused session `03cd04e0-b908-4dd8-bb49-6e50702a3c0b`, `learn=False`,
> profile `scientist` (turn 2; graph confidence 0.785 / llm_confidence 0.78,
> not flagged). No new searches this turn — the findings from iteration 1 were
> fed back and kkanbu closed the loop.

## ENOUGH (kkanbu closing statement, verbatim)

> ENOUGH. The three findings line up exactly with what I actually care about, so
> I'm comfortable greenlighting the d09 design. The decisive one is Fang 2023
> (2310.06089): a predictive auxiliary that still carries generalization at
> *smaller* representational capacity is precisely the disentangling control I
> keep insisting on — it separates the predictive mechanism from sheer slack,
> which is my version of the Chollet worry that coverage or capacity can 'buy'
> apparent skill in a way that masks real generalization. That's the difference
> between a memorized union and a genuinely learned invariant circuit. Ni 2024
> (2406.17718) gives a formal account of *when* self-prediction helps versus
> reconstruction, which matters to me because I don't want to bolt on a
> predictive head and hope — I want to know the mechanistic conditions under
> which it should help, since a gain I can't explain isn't a real result. And
> GBlobs plus ATPPNet give the LIDAR-specific structural prior: local-geometry
> prediction that transfers across domains, distinct from density-reweighting,
> with a concrete temporal-prediction head template. So d09's
> predictive/generative obstacle-geometry auxiliary around the frozen core is
> well-grounded — but I'll only count it as a result if the design carries a
> capacity-matched ablation that toggles the predictive objective while holding
> representational slack fixed, and a falsifier on the OOD-density sweep.
> Without that control I can't distinguish predictive-gain from coverage, and I
> won't file that away neatly.

## Decision recorded
Loop closes on ENOUGH (per §3.2 step 3). Territory CONFIRMED: (c)
generative/predictive obstacle-GEOMETRY auxiliary around the frozen
(512,256,128) core. kkanbu adds a NON-NEGOTIABLE design constraint for the
brainstormer: the A/B must be a **CAPACITY-MATCHED ablation** — toggle the
predictive objective while holding representational slack (parameter count /
latent width) fixed — so a dense-density gain attributes to the predictive
mechanism and not to extra capacity. Falsifier lives on the OOD-density sweep
(0.08–0.16). No new search terms requested.

## Search terms used
None this turn (kkanbu replied ENOUGH).
