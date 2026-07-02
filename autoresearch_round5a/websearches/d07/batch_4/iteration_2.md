# Iteration 2 — Stream `d07`, Batch 4

## ENOUGH (kkanbu closing statement)
(verbatim, graph conf 0.612 / llm_conf 0.70, session 254c75a1, turn 2)

"ENOUGH. The three terms cover exactly what I needed, and the one thing that would make me hesitate —
whether the literature already maps my 2D surface — is answered decisively: it doesn't. That's actually the
point I care about most. DPCBF independently naming the same constant-deceleration vs large-detour pair
validates my two-failure-mode bracket, and the fact that no one has swept the decel-bound x gating-threshold
ridge tells me the (tau x DELTA_MAX) grid is genuinely novel rather than me re-deriving a known result. I
don't want more field context — I want to design the grid.

But ENOUGH comes with one sharp caveat that the planner has to build in, because it's the same trap I keep
hitting in the pure_rl work: the mirror-image / artifact problem. d10-B2 taught me the giveback hides in
falls, not collisions, and here the analogue is that the induced-collision give-back could be a decel-cap
ARTIFACT rather than a genuine ridge in the interaction between the two constants. So the grid can't just be
a blind sweep — it needs the control that separates a real ridge from a cap artifact: hold one constant
while probing whether the give-back moves with the gate or only with the cap, at the OOD densities I weight
most heavily. That's the honest test. I'd defer touching the least-restrictive regulation form for now —
keep the two swept constants clean for attribution, since introducing the minimally-invasive QP form at the
same time confounds whether the improvement came from the ridge or the regulation smoothing. One lever's
worth of change per slot. The transfer-across-frozen-policies evidence from 'One Filter to Deploy Them All'
is genuinely interesting, but that's my deferred thread, not this batch."

**kkanbu's uncertainty note** (self-reported): the graph strongly supports the METHODOLOGICAL stance
(single-axis attribution, artifact-vs-genuine-signal controls, OOD-weighted evaluation, the falls-hiding-
giveback lesson, deferring confounding axes), but the concrete d07 batch-4 (tau x DELTA_MAX) grid design is
extrapolated from those established values rather than a high-confidence direct entry on this exact slot.

## Why the loop closed
kkanbu committed at turn 1 to the (tau x DELTA_MAX) frozen-policy grid and, after turn-1 search results
resolved its single open question ("does the literature already map this 2D surface?" — answered NO), it
declared ENOUGH at turn 2 with a design caveat rather than a request for more field context. No further
search terms were requested. Loop closed at 2 iterations (well under the 5-iteration cap).
