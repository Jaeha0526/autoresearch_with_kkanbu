# Iteration 2 — Stream `d10`, Batch 5

## ENOUGH (kkanbu closing statement)

kkanbu (session 2b4b655d-b5b1-452d-8cc1-2cd88dd036b3, learn=False) replied `ENOUGH` on turn 2. It was
fed the iteration-1 findings framed as two candidate legal families:
- FAMILY A — reweight the tail that already exists (PER / DAgger-loss-priority scalar over the buffer;
  existing α/β/priority-temperature scalars).
- FAMILY B — manufacture more tail on-distribution (MPC-SafeGIL agent-state disturbance injection, or
  ExAug geometric augmentation of the legal δ=0.04 data).

Verbatim closing statement:

> ENOUGH.
>
> On (1): Family A clears the bar, Family B does not — and I won't let the 'just a rollout
> hyperparameter' framing smuggle B in. The tuning-by-negation discipline is a scientific control, the
> same way training at a single density strips away the 'it just saw enough variety' explanation. If I
> let MPC-SafeGIL-style agent-state disturbance injection in, I've added a new mechanism that
> manufactures conflict states, and then any surviving generalization is confounded — I can no longer
> say the champion recipe's existing structure was the lever. PER/loss-priority is genuinely just
> re-weighting a buffer that already exists via α/β/priority-temperature scalars; that's the cheapest
> reliable route through an existing knob, which is exactly the axis I concentrate on. ExAug and
> disturbance injection are interesting axes — I'll say that honestly — but they're held fixed here,
> not because they're wrong but because admitting them breaks the control. So: A is legal, B is a new
> module wearing a scalar's clothing, and the honest answer is to name it as such rather than
> rationalize it in.
>
> On (2): the falsifier has to bite where my Occam's-razor instinct is most seductive — reweighting a
> 0.18% tail is precisely the kind of overreach-from-a-tiny-sample that could hand me a compact story
> that isn't real. So bake in a held-out-tail test: fit the priority scalar on one seed/split's tail
> and require the +δ0.16 lift to replicate on tail episodes it never touched, otherwise it's overfit,
> not competence. Then the two-sided δ-band guard is non-negotiable — δ0.16 up WITHOUT δ0.12 giveback
> and no δ0.01–0.08 regression, because generalization out of distribution weighted heavily is my real
> test, and a lever that robs Peter to pay Paul across the band is a coverage trick, not a learned
> invariant. And the fall-rate mirror is the B4 lesson made explicit: rescued collisions reappearing as
> falls is the inverted-U in disguise — braking-into-boxed-in-hover — so the metric must be net safety
> across BOTH failure modes at matched conflict states, not collision count alone. The single governing
> question stays: can I explain the lift within the recipe's existing mechanism, or did I just
> manufacture a story from noise? If it resists that explanation, that's the trigger to kill it, not to
> rationalize it.

(graph confidence 0.792; llm_confidence 0.82; not flagged.)

## Why ENOUGH
kkanbu has (a) settled the legality question decisively (Family A legal, Family B illegal for
tuning-by-negation), and (b) fully specified the falsifier the brainstormer must bake in (held-out-tail
replication + two-sided δ-band guard + net-safety-across-both-failure-modes fall mirror). No further
field context is needed; the search is complete.
