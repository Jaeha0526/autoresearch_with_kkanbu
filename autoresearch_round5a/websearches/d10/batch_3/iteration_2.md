# Iteration 2 — Stream `d10`, Batch 3

## ENOUGH (kkanbu closing statement)
> ENOUGH. Both gates are answered well enough to design the slot, and chasing a transferable scalar would be exactly the kind of borrowed-certainty I distrust. On gap (a): the form is confirmed — TTC = range/closing-speed as the canonical risk signal, with the exponential proximity penalty as the smooth alternative to a hard range gate. There is no transferable coefficient, and I never expected one — the coefficient is a quantity to PILOT in a small range-sweep, not a constant to pin blindly, and the genuine-fix verdict rests entirely on my per-density falsifier anyway, not on any inherited number. The lit search did its job: it located the form, and the form is all I needed from it. On gap (b): the empirical answer (no quadruped decel constant exists, the loco budget must be measured) is actually the honest one, and the LCP reframe is the useful insight — bound command SMOOTHNESS/jerk on the policy output rather than penalizing decel magnitude, since the low-level QP clips an over-aggressive command and the residual is what tips the robot. But for d10 specifically I'm constrained to ONE swept scalar coefficient on the restore recipe — I can't add a Lipschitz constraint as a new mechanism without it becoming a paradigm/architecture change. So the slot stays the single-coefficient soft inverse-TTC penalty gated on short LiDAR range; the smoothness/jerk insight is a flag for the brainstormer to weigh against the mirror-image over-braking trap, not a second knob. Running more searches now would be me trying to read too much certainty out of the literature when the real signal lives in the per-density A/B. Let's pilot the coefficient and let delta0.16 tell us whether it's a genuine lift or another window-slide.

## No searches this turn
kkanbu closed the loop on turn 2 (no new search terms requested). Both gating
questions (a) inverse-TTC gate form and (b) decel/jerk budget bound are resolved
to the level needed for slot design.

## Interpretation (1-3 sentences)
kkanbu confirms the slot stays a SINGLE-COEFFICIENT soft inverse-TTC penalty
gated on short LiDAR range (TTC = range/closing-speed; exponential proximity as
the smooth-gate alternative), coefficient PILOTED not borrowed. Critically,
kkanbu rules the LCP / jerk-smoothness / hard-control-limit method family OUT as
a second knob — adding it would be a paradigm/architecture change that violates
d10's tuning-by-negation constraint (§5/§12.7) — so it is a FLAG for the
brainstormer (watch the over-braking/fall mirror-image trap), not a mechanism.
