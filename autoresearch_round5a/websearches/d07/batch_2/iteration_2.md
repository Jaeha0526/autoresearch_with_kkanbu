# Iteration 2 — Stream `d07`, Batch 2

## ENOUGH (kkanbu closing statement)

kkanbu replied `ENOUGH` — it has enough field context to direct the brainstormer.
Verbatim:

> ENOUGH.
>
> Construction: I prefer (ii), the PVR-style scene-motif sub-family split. The angular-band
> mask (i) is really an input-degradation ablation — it tests robustness to missing bearings,
> not whether the network composes a novel angular arrangement of obstacles it never saw
> together. My whole research question is compositional generalization out of distribution:
> each angular motif seen individually, the combination held out. That's exactly the PVR
> template, and it maps cleanly onto my single-density discipline — train the union of motifs
> at δ=0.04, evaluate the complementary motif family at the heavy OOD densities I weight most.
> Crucially, the grokking-transferability finding (2601.09049) is the load-bearing one for me:
> it confirms what I already suspected about B1 — ID response surfaces showing 'armA looks
> invariant' simply cannot distinguish a memorizing circuit from a generalizing one, because
> they trace identical paths in-distribution and diverge only OOD. That validates the entire
> reason for building this holdout rather than trusting ID metrics. And I'll use the
> scene-similarity metric (2306.04910) to quantify how far the held-out motif sits from the
> training motifs, so the split is provably fair, not accidentally trivial or accidentally
> impossible.
>
> The 'memorized union can be a good substrate' caveat (2510.16322) I take seriously — I
> refuse the clean memorized-union-vs-invariant-circuit dichotomy, just as I softened the
> data-vs-method line. So I don't want the experiment to declare 'memorization = failure.'
> What I actually care about is the efficiency and the OOD behavior: per the circuit-efficiency
> work (2309.02390), the generalizing solution is the more parameter-efficient one with larger
> logits per param norm, and it's the one that holds on the held-out motif. So the verdict
> rests on OOD competence on the complementary family plus that efficiency signature — not on
> whether memorization was involved en route. Memorization being the substrate is fine; the
> question is whether the network settled into the invariant solution as the thing it actually
> uses OOD.
>
> Fold in the cheap internal-state probe (2506.21551) — yes, but explicitly as a corroborating
> secondary diagnostic, never the falsifier. The holdout OOD competence is the real test; the
> probe is a cheap monitor that buys more comparable signal, which is how I denoise run-to-run
> luck. If the probe and the holdout disagree, that disagreement is itself the interesting
> anomaly I'd want to sit inside rather than file away.

## Outcome
Loop closes on ENOUGH at turn 2 (2 kkanbu turns, well under the 5-iteration cap). No further
searches. kkanbu committed to territory (b): the **PVR-style angular-motif scene sub-family
holdout** as the d07-B2 design.
