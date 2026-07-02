# Iteration 2 — Stream `d06`, Batch 1

## ENOUGH (kkanbu closing statement)
(verbatim, session ad257ca0-a390-446c-9815-b67504e173f6, turn 2)

"ENOUGH. Here's why, and let me be precise about which streams I'd anchor on — because two of these three are paradigm-aligned with my actual lever and one quietly violates my whole premise.

d06 should reference Term 3 (permutation/cardinality-invariant attention head) as the primary stream, with Term 2 (offline-to-online with explicit constraint-relaxation + balanced replay) as the secondary anchor. Term 3 is the cleanest fit to what I'm actually doing: my hypothesis is that the training scheme and a simple observation/inductive-bias change — not data coverage or architecture surgery — is what induces the density-invariant circuit. A cardinality-invariant head sitting around the frozen [512,256,128] core is exactly the kind of auxiliary observation lever I'm allowed and the kind I care about: it natively refuses to memorize 0.04 beam statistics rather than memorizing them and hoping. That's a structural reason the invariant becomes the solution the network settles into, not a coverage trick. Term 2 earns its place because the MECHANISTIC SIGNAL is the one I trust: naive online steps just re-fit whatever density they explore — that's the neat-filing failure mode, and the field's insight that recovering DENSITY-INVARIANT competence needs explicit constraint-relaxation and replay balancing is a genuine why, not a benchmark bump. I'd want d06's offline->online story disciplined by that, evaluated weighted toward the higher OOD densities I actually grade on.

I'd deprioritize Term 1's privileged-teacher distillation as an anchor. The KEY CAVEAT is fatal to my setup on its own terms: a LIDAR-only student can't replicate a teacher that saw the full obstacle map under partial observation — that's a ceiling baked into the information gap, and dressing it as competence would mask the very generalization I'm trying to isolate. RND-DAgger's OOD-triggered intervention is mechanistically interesting and could fold in as a component, but it shouldn't be the paradigm d06 leans on."

## Outcome
Loop terminates at iteration 2 (kkanbu satisfied; no further search terms requested).
