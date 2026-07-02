# Iteration 3 — Stream `d08`, Batch 1 (closing turn)

## kkanbu's request
This turn fed kkanbu the iteration-2 resolutions of all three load-bearing checks and asked
whether it had enough field context to help the brainstormer propose the d08 batch-1 slot. No
new search terms were issued; kkanbu returned ENOUGH.

## ENOUGH (kkanbu closing statement)
> ENOUGH
>
> (i) I commit to A only for batch 1 — the contrastive density-invariance auxiliary loss wrapping
> the frozen (512,256,128) core, nothing else touched. I know that's a retreat from the fusion I
> was leaning toward, but here's my reasoning: my whole research is about finding the cheapest
> reliable route to the invariant competence, and A is the purest expression of that — it
> intervenes on the training objective, which is exactly the lever I've committed my effort to,
> while holding architecture fixed. B changes the backbone; A+B confounds two interventions at
> once. If I run the fusion first and it generalizes OOD, I will not be able to say WHY — was it
> the reweighted encoder, the invariance loss, or their interaction? A score I can't explain
> mechanistically isn't a real result to me. And Term 2 just told me the positive pairs are cheap
> to manufacture from the fixed delta=0.04 set with no curriculum, so A is fully buildable right
> now. The forest-density caveat — that the analog is decimating/duplicating obstacles or LIDAR
> returns rather than raw 3D points — is the one design detail I'd nail down before building, but
> it doesn't change the commit.
>
> (ii) The cleanest single-variable comparison: the frozen core + A (contrastive density-invariance
> auxiliary, positives = the delta=0.04 scene vs a stochastically decimated/duplicated obstacle
> view of the SAME scene) versus the learned-bias LIDAR-Attention baseline — identical everything
> else, single obstacle density at train time, evaluated across the density range with the OOD
> densities weighted most heavily. One variable: presence vs absence of the invariance auxiliary.
> That isolates whether contrastive invariance, and not incidental exposure or architectural
> capacity, is what induces the surviving generalization. Term 3's open question — KDE-reweighting
> vs purely-learned density features OOD — is genuinely the most interesting falsifiable test in
> the whole stack, but it deserves its own clean slot where B is the only thing varied. Stacking
> it into batch 1 would burn that clean test. So: A this batch, B isolated next.

## Outcome
Loop terminates at iteration 3 (ENOUGH); 2 search iterations were run (iterations 1-2), well under
the 5-iteration cap. No new searches this turn.
