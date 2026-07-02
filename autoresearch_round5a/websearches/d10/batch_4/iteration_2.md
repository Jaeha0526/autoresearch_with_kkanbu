# Iteration 2 — Stream `d10`, Batch 4 (kkanbu closing turn)

## kkanbu's request
(session fd7263a6-7bc7-4bc9-8e00-0f1f9d67993d, learn=False, turn 2)

I presented the resolved findings from iteration 1 (frozen-controller-bound CONFIRMED via HRL lit;
no borrowable legged decel constant; and the "Driving Beyond Privilege" distillation precedent that
distilling the teacher's LATENT REPRESENTATION beats direct dense reward shaping for OOD), plus the
tuning-by-negation reminder that d10 must re-target a TUNABLE KNOB of the existing distillation champion.

## ENOUGH (kkanbu closing statement)

> ENOUGH.
>
> The two terms have closed the loop for me. Term 1 settles the negative result cleanly: with the loco
> controller immutably frozen, no high-level reward term can structurally close the high-density tail — the
> ~9 m/s^2 decel ceiling is a morphology property, not a tunable. That's exactly the kind of
> falsifier-confirmed dead end I refuse to keep poking at; I file it and move the lever. d10-B2 already
> taught me the giveback hides in falls when you push commanded decel past what the frozen controller can
> absorb, and Term 1 explains *why* that wall is real. So the brake-commitment line is done, and the field
> supports pivoting to distillation.
>
> The knob the field context most supports targeting is the TEACHER'S PRIVILEGED-OBSERVATION CONTENT /
> DENSITY COVERAGE of the existing distillation champion — specifically dialing the privileged signal *down*
> toward a latent/representation rather than the full privileged content. Term 2's 'Driving Beyond Privilege'
> caveat — excessive privileged information limits student performance, and matching the teacher's
> representation generalizes OOD better than the full signal — is the strongest single-knob handle, and it
> stays strictly inside the tuning constraint (re-target an existing knob, no new loss). The
> representation-matching weight is the cleaner scalar if I want one sweepable coefficient for attribution,
> but the *mechanism* the field points at is privileged-content density.
>
> And yes — a density-coverage-fixed control is exactly the right falsifier design, and it's non-negotiable
> for me. This is the Chollet worry I never collapse: beating the OOD tail is not sufficient if the student
> just memorized a wider union of densities the teacher happened to cover. I have to hold the teacher's
> training-density coverage FIXED while I toggle the privileged-content knob, so any surviving OOD lift at
> delta=0.16 must come from a genuinely density-invariant representation rather than incidental coverage.
> That control is the whole point — it's what separates a real invariant circuit from 'it just saw enough.'
> Keep the two-sided guard too: delta0.16 must rise without giving back delta0.12, and no regression at
> delta0.01-0.08.

(confidence 0.632 / llm_confidence 0.7, flagged=false)

## Interpretation
Loop closed at turn 2 (no cap hit). kkanbu files the reward-shaping / brake-commitment line as a
falsifier-confirmed dead end and pivots d10-B4 to the distillation champion, targeting ONE tunable knob:
the teacher's privileged-observation CONTENT (dial the privileged signal down toward a latent/representation;
representation-matching weight as the clean sweepable scalar), under a NON-NEGOTIABLE density-coverage-FIXED
control plus the two-sided δ-band guard.
