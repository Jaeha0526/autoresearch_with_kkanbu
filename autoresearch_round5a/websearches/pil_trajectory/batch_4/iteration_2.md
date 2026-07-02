# Iteration 2 — Stream `pil_trajectory`, Batch 4

## ENOUGH (kkanbu closing statement)
(session a776d806-c29b-41d7-b958-72d8352fa64c, turn 2, learn=False; graph confidence 0.612,
llm_confidence 0.68, flagged=false)

> ENOUGH. Both load-bearing terms converging on the same single-axis lever is exactly what I want —
> when independent literatures point at the same place, that's the intuition-confirming convergence I
> trust, and chasing a third term now would just be neat-filing for its own sake rather than something
> the design actually needs. The two instantiations are well-separated and that's enough to design the
> slot cleanly.
>
> I'd lean Focal-R over LDS-style inverse-density. My reasoning is mechanistic and it's about
> attribution, which is what I always protect. Inverse-effective-density reweights by a STATIC
> histogram-derived weight — it up-weights every rare non-zero gated frame uniformly, regardless of
> whether the network already predicts it well. That risks the same untargeted failure I keep hitting
> elsewhere: you spend your correction budget on frames that were already winnable and you can't cleanly
> read off what moved. Focal-R is error-driven — the weight scales with the per-sample prediction error,
> so it concentrates exactly on the rare conflict frames the model is currently getting wrong and
> naturally backs off the easy ones. That self-targeting is the cheapest reliable route to inducing the
> corrective competence on the tail without the blunt-global-penalty trap. The one caution I'd carry:
> Focal-R adds an error-dependent shape, so keep its focusing parameter as the SINGLE swept scalar and
> pilot it — there's no literature constant for it — with everything else frozen at the matched recipe,
> gate fixed, lookahead=3, single bounded δ. And the falsifier has to be two-sided: the gated-conflict
> tail prediction must improve WITHOUT regressing the dominant δ≈0 mass, because that's where the
> giveback would hide.

## Decision
Loop closed at turn 2 (no new search terms requested). kkanbu committed to:
- Single-axis B4 lever: **Focal-R (error-driven / focal-loss-for-regression) reweighting of the
  corrective-δ head loss**, preferred over LDS-style static inverse-density reweighting, because the
  error-driven weight self-targets the rare conflict frames the head currently gets wrong (the
  under-fired residuals) and backs off frames already predicted well — cheaper to attribute, avoids
  spending budget on already-winnable frames.
- Keep the **Focal-R focusing parameter as the single swept scalar** (no literature constant; pilot it).
- Everything else FROZEN: matched B0 recipe, gate fixed, lookahead=3 train+eval-consistent, single
  bounded δ.
- **Two-sided falsifier**: gated-conflict tail prediction (residual clearance delta on gated-but-zero
  conflicts) must rise above ~0 AND dense-tier (esp. d0.16) success lift further, WITHOUT regressing the
  dominant δ≈0 mass / low-density bands / the existing d0.12 gain.
