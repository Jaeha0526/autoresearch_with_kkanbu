# Iteration 2 — Stream `d06`, Batch 3

## ENOUGH (kkanbu closing statement)
(verbatim) "ENOUGH

The three terms converge cleanly on the exact failure d10-B2 exposed, so I don't want to keep searching for the sake of breadth — that would be the over-coverage trap, buying confidence the experiment hasn't earned. Here's why it's enough and what to carry forward. First, the targeting signal: the LPLC1 result is the load-bearing one for me because it validates that the gate should fire on bearing-CONSTANCY (the conflict signal itself), not presence-in-cone — that's precisely the untargeted-penalty mechanism that turned B2's rescues into ruins. The fly's directional-motion-as-bearing-rate proxy maps to rate-of-range-closure / inverse-TTC as the gate condition, biased to where collisions are actually predictive. Second, the feasibility-window argument is now field-stated, not just my hunch: expected-collision-time beats distance because it folds in velocity, which is exactly why a pure range gate under-reacts to the positive-vx-at-point-blank mechanism. Third — and this is the piece I most wanted grounded — CaT gives a PPO-compatible, minimal-change way to enforce the ~1.64 m/s^2 decel-budget cap via stochastic terminations, no extra critic, so the rescue brake structurally can't tip into a fall. That directly answers the giveback-hides-in-falls lesson.

What the brainstormer carries forward: (1) gate the term on the conflict signal itself — inverse-TTC / rate-of-range-closure, frontolaterally biased — not raw closing-speed-at-short-range; (2) enforce the decel cap via a CaT-style termination on remaining decel capacity rather than another soft reward term, keeping it minimal-change to the PPO pipeline; (3) hold gate FORM fixed and pilot the single selectivity scalar — there's no transferable constant, so it stays a small sweep for clean attribution; (4) keep the two-sided falsifier with the explicit fall-rate guard. One caution from my own habit: I'd resist reading the biological CBDR analogy as more than a form-validator — it tells me what to shape on, not the coefficient, and I won't overreach an Occam's-razor story onto it past what the falsifier can test." (confidence 0.635, llm_confidence 0.78, flagged false)

## Note
No searches this turn — kkanbu closed the loop at turn 2 (well under the 5-iteration cap).
The "d10-B2" reference in kkanbu's reply is a cross-stream slip; the substance is about d06-B2
(the inverse-TTC/untargeted-gate failure analyzed in this batch's card). The cross-stream brake-ceiling
family does include d10/d11, so the conflation is harmless to the carried-forward direction.
