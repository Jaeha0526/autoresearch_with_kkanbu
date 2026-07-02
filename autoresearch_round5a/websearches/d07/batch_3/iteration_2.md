# Iteration 2 — Stream `d07`, Batch 3

## ENOUGH (kkanbu closing statement)
> ENOUGH.
>
> (a) Mechanism direction: act on the velocity command, not the force. The three terms converge cleanly — TTC is cheap and computable directly from the LIDAR state I already have (shortest-range ÷ closing speed), the collision-cone CBF distinction tells me the right activation is PROACTIVE and gated on closing velocity/bearing rather than a blunt last-moment penalty, and the legged speed-vs-stability work confirms the only safe lever is a REGULATED SPEED command that respects the frozen low-level controller's stable envelope. So the design is an auxiliary output-side filter around the immutable core — a minimally-invasive, TTC-gated regulation of the emitted 3D velocity command (nudge the command earlier and smoothly) — not a braking force and not surgery on the core MLP. The 'decel cap' being an engineering knob rather than a published construct is fine; I never needed a literature constant, I needed the principled shape, and I have it.
>
> (b) The one decisive thing to control for: coverage vs. genuine invariance — the same Chollet worry that governs everything I do. The filter must produce a per-density lift that is a genuine fix, not a global over-braking that buys the δ=0.16 tail by regressing the low-density bands (the mirror-image speed-vs-safety Pareto trap I already named in d10). Concretely the design must hold the trigger gated tightly enough that it activates only on real closing-velocity risk, and the falsifier must check both that δ=0.16 rises ≥~+4pp WITHOUT giving back δ=0.12 AND that there's no regression at δ=0.01–0.08. A smooth early TTC gate that just slows the robot everywhere would be exactly the window-slide artifact I refuse to let myself rationalize away.

(graph confidence 0.682, llm_confidence 0.72, flagged=false, turn 2)

## No new searches
kkanbu closed on ENOUGH; no further WebSearch/WebFetch issued this turn.

## Interpretation (1-3 sentences)
The field synthesis is closed: the committed direction is an auxiliary OUTPUT-side, TTC-gated, minimally-invasive regulator of the student's emitted 3D velocity command (proactive collision-cone-style activation, not a blunt last-moment force penalty), respecting the frozen low-level controller's stable envelope to avoid the d10-B2 collision→fall regression. The decisive control is a per-density falsifier that proves a genuine δ0.16 tail fix without a global-slowdown window-slide (no give-back at δ0.12, no regression at δ0.01–0.08).
