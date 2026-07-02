# Iteration 2 — Stream `d11`, Batch 1

## ENOUGH (kkanbu closing statement, verbatim)
ENOUGH. The reason is simple: of the three levers, the entropy coefficient is the
one whose causal story lines up most directly with my actual research question. My
whole setup trains at a single density precisely to strip away the 'it just saw
enough variety' explanation, so OOD survival has to come from a genuinely learned
invariant — and the EPO finding says the entropy term's main effect is variance
reduction and elimination of training oscillation, which is exactly where baselines
collapse OOD. That's a mechanism I can reason about, not just a number that happened
to help. So d11-batch-1 should vary the entropy coefficient first — start fixed at
~1e-3 as the clean control point, in the direction of MORE entropy regularization
relative to a naive baseline. I'd hold the schedule/adaptive variants in reserve as
the next slot rather than confounding batch-1 with both magnitude and schedule at once.

Two things keep me from reaching for the others first. Dropout is out — Igl's
premature-episode-termination point is a real confound for PPO, and it would muddy
the signal I'm trying to isolate; L2 at 1e-4 is fine but it's a milder, less
mechanistically specific lever, so it's a later batch. The LR/flat-minima schedule
is genuinely interesting but it changes the optimization trajectory globally, which
makes it harder to attribute any OOD gain to a single clean cause — and clean
attribution is the whole point of the single-density control. One caution on myself:
I know my Occam instinct tempts me to read too much from one knob, so I want batch-1
framed as an isolation experiment — many comparable trials to denoise run-to-run
luck — not as a verdict on entropy being 'the' answer.
(graph confidence 0.853; llm_confidence 0.82; flagged=false)

## Outcome
Loop ends at iteration 2 (kkanbu ENOUGH). No new search terms this turn.
