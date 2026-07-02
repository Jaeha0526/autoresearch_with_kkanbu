# Iteration 2 — Stream `pil_trajectory`, Batch 3

## kkanbu's request
This turn fed Iteration-1 findings back to kkanbu and asked for ENOUGH or up to 3 more terms.
No new search terms were issued (kkanbu returned ENOUGH). No WebSearch/WebFetch this turn.

## ENOUGH (kkanbu closing statement)
(verbatim, session b7e7cd59-5bcc-43f2-acb0-2371972c7b8e, learn=False, turn 2)

> ENOUGH. Here's my reasoning. The three arms converge on something I already half-suspected: Term 3 confirms the sensing-coverage story is real but immutable — I can't widen the ring, so it can only be a diagnostic, not a lever. And it's a diagnostic I want to run FIRST, because it disambiguates the two runnable levers. The 2/3-collisions-never-engaged split is the crux: if the committed plan is threading through obstacles the frontal cone literally never sampled, then no amount of shorter horizon or collision-aware re-selection helps — the module is blind by construction, and that's a coverage failure, not a commitment failure. I refuse to file that away neatly; that diagnostic is exactly the orphan result that tells me which mechanism I'm actually attacking. So batch 3 should be a SINGLE decisive experiment built as lever (b) — a collision-aware auxiliary re-selection/nudge module around the fixed core-MLP, FDM/ITS-style — but instrumented from the start with the frontal-cone-sampling diagnostic, so the falsifier separates 'the plan committed through unsensed obstacles' (coverage-blind, immutable, dead end) from 'the plan saw the obstacle and committed anyway' (genuine commitment failure the module can fix). I lean to (b) over the shorter-horizon student (a) because Term 2's own note cuts against us — waypoint abstraction is supposed to reduce closed-loop error, yet our empirical state has trajectory < velocity, and the over/under-commit tradeoff B2 measured is OUR result with no published guidance. That contradiction is unresolved, and I'd rather attack the commitment failure reactively at fixed sensing than re-train a horizon knob whose theory predicts the opposite of what we see. The point is mechanistic: I want to know WHY the collisions happen, not just push a number — and the diagnostic-instrumented re-selection module is the cheapest route to that distinction.

## Interpretation
kkanbu committed batch 3 to lever (b): a collision-aware auxiliary re-selection/nudge module
around the FIXED core-MLP (FDM/ITS-style or lateral-offset-style), trained at fixed sensing,
INSTRUMENTED from the start with a frontal-cone-sampling diagnostic whose falsifier separates
coverage-blind collisions (immutable dead end) from genuine commitment collisions (fixable).
Lever (a) — a trained shorter-horizon / lo3-centered student — is explicitly deprioritized
because the published horizon theory predicts the opposite of our trajectory<velocity state.
