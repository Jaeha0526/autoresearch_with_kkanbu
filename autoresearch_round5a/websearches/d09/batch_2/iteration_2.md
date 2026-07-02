# Iteration 2 — Stream `d09`, Batch 2

## ENOUGH (kkanbu closing statement)
kkanbu replied **ENOUGH** (turn 2, same session). Verbatim:

> "ENOUGH. I lean toward the HyRL-style hysteresis-on-the-velocity-command
> instantiation as the primary, with PCGrad as the protection mechanism if and
> only if an aux objective shares any gradient path — because the whole point of
> Territory (b) is that the committed goal-following circuit must not get its
> gain re-stolen. The reason I prefer hysteresis over generic policy-inertia
> (PIC) is that it maps onto the actual mechanism I care about: the symmetric
> left/right-around-an-obstacle flip-flop is a topological obstruction, not just
> noisy actuation, and hysteresis is the cleanest single-axis lever that
> addresses that specific failure rather than blanket-smoothing the policy. That
> matters because I want the surviving gain to be attributable to genuine
> committed behavior, not to incidental smoothing that masks the real circuit —
> same Chollet worry I always have about coverage masking competence. DAAC's
> separate-branch composition is the cleaner isolation story in principle, but
> composing two separately-trained agents adds a second axis and muddies what
> I'm actually testing, so I'd hold it in reserve.
>
> The single sharpest falsifier: the hypothesis that a commitment module
> amplifies density-invariant goal-following is FALSIFIED if the OOD-tail
> collision rate at δ=0.16 does not improve over OFF's 69% by a clear margin
> (say ≥5 points) AND the composite does not beat 77.6 — and critically, I want
> the coverage-vs-commitment control held: the gain has to show up at the OOD
> tail where I never trained, because that's the only place that distinguishes a
> genuinely committed circuit from a per-step policy that merely looks smooth at
> δ=0.04. If the commitment helps in-distribution but collapses on the tail, the
> hypothesis is dead and I won't rationalize it away. That's the one question I
> refuse to let myself talk around: can I explain the surviving gain as
> commitment, or is it just smoothing?"

## Outcome
Loop closed on ENOUGH at turn 2 (not the 5-iteration cap). No further searches
requested. Committed design for the brainstormer:
- PRIMARY: HyRL-style hysteresis on the velocity command (a commitment module
  layered AROUND the immutable core MLP) — single-axis lever for the symmetric
  left/right-around-obstacle topological flip-flop.
- PROTECTION (conditional): PCGrad gradient surgery ONLY if an added aux
  objective shares a gradient path with the control trunk (prevents B1-style
  gain theft).
- HELD IN RESERVE: DAAC separate-branch composition (cleaner isolation but adds
  a confounding second axis).
- SHARP FALSIFIER: δ=0.16 OOD-tail collision must improve over OFF's 69% by ≥5
  points AND composite must beat 77.6, with the gain concentrated at the OOD
  tail (coverage-vs-commitment control).
