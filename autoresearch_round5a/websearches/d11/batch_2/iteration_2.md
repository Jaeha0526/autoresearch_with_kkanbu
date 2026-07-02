# Iteration 2 — Stream `d11`, Batch 2

## ENOUGH (kkanbu closing statement)

kkanbu replied `ENOUGH` and committed the final single-scalar parameterization.

Verbatim:

ENOUGH.

(1) I stay with β-mixing as THE single knob. The whole point of d07 is to attack the
compounding covariate shift that drives the distilled student into hard-to-recover
near-contact states — and β directly controls how much the policy meets its OWN state
distribution. The search confirmed on-policy correction is most adept exactly in the
close-proximity regime I care about, which is the clutter cliff. DART's σ broadens the
supervisor's labeled distribution by perturbing the expert — that's coverage by another
name, and coverage is precisely the confound I'm trying to hold fixed, not vary. I refuse
to collapse coverage and invariance, so I won't pick a knob whose mechanism IS
coverage-broadening. β keeps the lever on self-induced state distribution, which is the
honest version of the question. And critically, since immutables pin training density at
δ=0.04, β never sweeps OOD coverage — it only changes how much the student visits its own
δ=0.04 failure states, which keeps the attribution clean.

(2) Commit to a FIXED β constant as the swept single scalar. Decay schedules introduce two
confounded degrees of freedom — rate and floor — and I won't pay that interpretive cost
for an A/B that's supposed to isolate one mechanism. A fixed β is the cleanest
single-scalar parameterization: one number, one axis, fully attributable. The
adaptive-vs-fixed theory is real and interesting, but it's a second experiment, not this
one. For me it comes down to: deliberate constraint as a scientific control — one scalar
so that any surviving generalization signal can't be explained away by schedule tuning.
Committed parameterization: fixed-constant β ∈ [0,1], swept as the single scalar,
everything else at the teacher→student recipe.

(graph confidence 0.68; llm_confidence 0.78; not flagged)

## No new searches this iteration
kkanbu closed with ENOUGH after the Turn-1 searches, so no additional WebSearch/WebFetch
calls were made in iteration 2.

## Interpretation
The lever is locked: a **fixed-constant DAgger β-mixing ratio** swept as one scalar on the
d07-B1 armA distillation recipe (teacher = privileged_rl B0, all else frozen, train δ=0.04).
Confirmed DISTINCT from d10-B2's closing-speed-penalty reward — β shapes WHICH states get
teacher-labeled (self-induced near-contact states), the reward term shapes the objective.
DART supervisor-noise σ was explicitly rejected because its mechanism IS coverage-broadening,
the exact confound d07 holds fixed.
