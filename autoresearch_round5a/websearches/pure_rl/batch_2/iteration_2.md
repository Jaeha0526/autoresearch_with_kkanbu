# Iteration 2 — Stream `pure_rl`, Batch 2

## ENOUGH (kkanbu closing statement)
(verbatim, session 77e8273d-922e-4db9-b60b-fdb6948fb65f, learn=False; no searches this turn)

> ENOUGH. The reason it's enough is that the field now hands us exactly the structural shape I
> care about: a risk signal that captures urgency rather than mere distance (TTC/closing-speed),
> and — the piece I flagged as the genuine gap — a gate that is closing-velocity-direction-dependent
> and minimal-intervention. C3BF's collision-cone is the load-bearing find: u*=0 when the margin
> is satisfied means NO penalty fires when closing speed isn't pointed into the cone, which is
> precisely what keeps a closing-speed term from collapsing into the global-slowdown trap that
> falsified B1 by another route. That directly addresses my deepest worry here — that we'd 'buy'
> delta0.16 by over-braking everywhere and regress delta0.01-0.08, which is coverage-window-sliding
> dressed up as a fix, not a genuine density-invariant lift. The takeaways for the brainstormer:
> (1) shape the single coefficient on a closing-velocity-direction-gated inverse-TTC term, not a
> distance gate — distance alone under-reacts to carried closing speed, which is exactly the
> delta0.16 collision mechanism we measured; (2) the cone-gate IS the mirror-image guard built
> into the form, so it's not just a falsifier afterthought; (3) the actuation-limited CBF gives a
> principled story for capping commanded decel to an absorbable budget via the gamma knob — but
> treat the coefficient magnitude as something to PILOT with a small sweep, since there's no
> literature constant. And keep the two-sided falsifier strict: delta0.16 must rise >=~+4pp
> WITHOUT giving back delta0.12, AND no regression across delta0.01-0.08. That two-sidedness is
> non-negotiable — it's the same falsifier discipline that caught B1's window-slide, and it's the
> only thing that separates a real learned competence from incidental over-braking coverage.

## kkanbu uncertainty note (from the response payload)
graph-confidence 0.678 / llm-confidence 0.70, not flagged. kkanbu noted the batch-2
experiment-design specifics are extrapolated from his general research values (single-density
training, OOD as the real test, distrust of coverage-masquerading-as-generalization) rather than
a directly stored stance on this exact iteration — i.e. the ENOUGH is a values-consistent
extrapolation, not a memorized decision.

## Search terms used
None — loop closed by kkanbu ENOUGH at iteration 2 (well under the 5-iteration cap).
